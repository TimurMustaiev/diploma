"""Повне навчання базового класифікатора та пояснювальної моделі AwA2."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import loadmat
from sklearn.feature_selection import mutual_info_classif

from scripts.attribute_selector import AttributeSelector
from scripts.classifier import (
    DATASETS,
    DATASETS_DIR,
    MODEL_CONFIGS_DIR,
    MODELS,
    Classifier,
)
from scripts.discretizer import Discretizer
from scripts.explanation import calculate_rule_metrics
from scripts.rule_compressor import RuleCompressor
from scripts.rule_inducer import Rule, RuleInducer
from scripts.semantic_mapper import SemanticMapper

TRANSITION_BOOTSTRAP_RUNS = 5
RULE_COMPRESSION_VALIDATION_MARGIN = 0.025


def _read_attribute_names(dataset: str, dataset_dir: Path) -> list[str]:
    """Read attribute names in the same order as the dataset semantic vectors."""
    if dataset == "AwA2":
        names = []
        for line in (dataset_dir / "predicates.txt").read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split(maxsplit=1)
            names.append(parts[1] if len(parts) == 2 and parts[0].isdigit() else line)
        return names

    if dataset == "CUB_200_2011":
        names = []
        for line in (dataset_dir / "attributes.txt").read_text(
            encoding="utf-8"
        ).splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not parts[0].isdigit():
                raise ValueError(f"Некоректний запис атрибута CUB: {line}")
            names.append(parts[1])
        return names

    if dataset == "SUN_Attribute":
        entries = loadmat(dataset_dir / "attributes.mat")["attributes"].reshape(-1)
        names = []
        for entry in entries:
            while isinstance(entry, np.ndarray):
                entry = entry.item()
            names.append(str(entry).strip())
        return names

    raise ValueError(f"Непідтримуваний набір даних: {dataset}.")


def fit_explainer(
    *,
    dataset: str,
    model_name: str,
    k: int = 20,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
) -> Path:
    """Навчити класифікатор і повний пайплайн правил для вибраного набору.

    AwA2 розбиває зображення всіх 50 класів на train, validation і test.
    CUB використовує офіційне розбиття зображень, а SUN — випадкове розбиття
    зі стратифікацією за класами. Списки розбиттів зберігаються в корені
    проєкту, а постійні артефакти моделі — в теці конфігурації класифікатора.
    Повертається шлях до ``rules.json``.
    """
    if dataset not in DATASETS:
        raise ValueError(f"dataset має бути одним із: {', '.join(DATASETS)}.")
    if model_name not in MODELS:
        raise ValueError(f"model_name має бути одним із: {', '.join(MODELS)}.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k має бути додатним цілим числом.")

    classifier_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = classifier_dir / "model_config.json"
    checkpoint_path = classifier_dir / "best_model.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {classifier_dir}."
        )

    if classifier_files_exist:
        missing_latents = [
            classifier_dir / f"latent_{split}.npz"
            for split in ("train", "val", "test")
            if not (classifier_dir / f"latent_{split}.npz").is_file()
        ]
        if missing_latents:
            missing_files = ", ".join(path.name for path in missing_latents)
            raise FileNotFoundError(
                f"Знайдено файли класифікатора, але відсутні latent-файли: "
                f"{missing_files} у {classifier_dir}."
            )
        classifier = Classifier.load_configuration(config_path)
        print("Модель завантажено")
    else:
        classifier = Classifier(dataset, model_name)
        config_path = classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )
    output_dir = config_path.parent
    config = classifier.config
    class_names = np.asarray(config["classifier_classes"], dtype=str)
    print("Модель збережено")

    def load_split(split: str) -> dict[str, np.ndarray]:
        with np.load(output_dir / f"latent_{split}.npz") as archive:
            return {
                "features": archive["latent_vectors"],
                "labels": archive["class_labels"],
                "semantics": archive["semantic_targets"],
            }

    train_data = load_split("train")
    validation_data = load_split("val")
    A_train = train_data["features"]
    B_train = train_data["semantics"]
    labels_train = train_data["labels"]
    A_validation = validation_data["features"]
    B_validation = validation_data["semantics"]
    labels_validation = validation_data["labels"]
    alpha_candidates = np.logspace(
        np.log10(0.001),
        np.log10(1000),
        num=50,
    )
    if B_train.shape[1] < k:
        raise ValueError(
            f"k={k} перевищує кількість атрибутів {dataset} ({B_train.shape[1]})."
        )

    if classifier.model is None:
        raise RuntimeError("Після навчання не ініціалізовано базовий класифікатор.")
    model = classifier.model

    def predict_classes(latents: np.ndarray) -> np.ndarray:
        predictions = []
        output_layer = model.get_submodule("fc")
        with torch.inference_mode():
            for start in range(0, latents.shape[0], batch_size):
                features = torch.as_tensor(
                    latents[start : start + batch_size],
                    dtype=torch.float32,
                    device=classifier.device,
                )
                logits = output_layer(features)
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(predictions)

    transition_path = output_dir / "transition.npz"
    if transition_path.is_file():
        mapper = SemanticMapper.load(transition_path)
        expected_shape = (A_train.shape[1], B_train.shape[1])
        transition_matrix = mapper.transition_matrix_
        if transition_matrix is None or transition_matrix.shape != expected_shape:
            found_shape = (
                transition_matrix.shape if transition_matrix is not None else None
            )
            raise ValueError(
                f"Розмір матриці переходу має бути {expected_shape}, "
                f"отримано {found_shape}."
            )
    mapper = SemanticMapper().fit(
        A_train,
        B_train,
        A_validation,
        B_validation,
        alpha_candidates,
        output_dir=output_dir,
    )
    print("Матрицю переходу навчено")
    else:
        mapper = SemanticMapper().fit(
            A_train,
            B_train,
            A_validation,
            B_validation,
            alpha_candidates,
            output_dir=output_dir,
        )
    B_hat_train = mapper.transform(A_train)
    B_hat_validation = mapper.transform(A_validation)

    #Повторні навчання T для обрахунку стабільності при відборі атрибутів
    rng = np.random.default_rng(seed)
    reconstructed_runs = []
    validation_runs = []
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary_dir:
        for _ in range(TRANSITION_BOOTSTRAP_RUNS):
            bootstrap_indices = np.concatenate(
                [
                    rng.choice(indices, size=indices.size, replace=True)
                    for label in np.unique(labels_train)
                    if (indices := np.flatnonzero(labels_train == label)).size
                ]
            )
            bootstrap_mapper = SemanticMapper().fit(
                A_train[bootstrap_indices],
                B_train[bootstrap_indices],
                A_validation,
                B_validation,
                alpha_candidates,
                output_dir=Path(temporary_dir),
            )
            reconstructed_runs.append(bootstrap_mapper.transform(A_train))
            validation_runs.append(bootstrap_mapper.transform(A_validation))
            print(f"Навчено матрицю переходу bootstrap-вибірки #{_+1}")
    reconstructed_runs = np.stack(reconstructed_runs)
    validation_runs = np.stack(validation_runs)

    selection = AttributeSelector(random_state=seed).fit(
        B_train,
        labels_train,
        reconstructed_runs,
        k=k,
        validation_data=(B_validation, labels_validation, validation_runs),
        output_dir=output_dir,
    )
    selected_indices = [
        entry.attribute_index
        for entry in selection.rating
        if entry.attribute_index in selection.S_K
    ]
    B_hat_train_selected = B_hat_train[:, selected_indices]
    B_hat_validation_selected = B_hat_validation[:, selected_indices]
    print("Семантичні атрибути відібрано")

    discretizer = Discretizer(method="quantile", n_bins=3).fit(
        B_hat_train_selected,
        output_dir=output_dir,
    )
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати навчальні семантичні ознаки.")
    validation_bins = discretizer.transform(B_hat_validation_selected)
    Z_validation = np.asarray(("low", "mid", "high"))[validation_bins]
    print("Дискредитовано відібрані атрибути")
    y_model_train = class_names[predict_classes(A_train)]
    y_model_validation = class_names[predict_classes(A_validation)]
    inducer = RuleInducer().fit(Z_train, y_model_train)
    if inducer.rules_ is None:
        raise RuntimeError("Індукція не повернула набір правил.")
    print("Сформовано правила")
    compressor = RuleCompressor(
        validation_margin=RULE_COMPRESSION_VALIDATION_MARGIN
    )
    compressor.compress(
        inducer.rules_,
        (Z_validation, y_model_validation),
        output_dir=output_dir,
    )
    if compressor.rules_ is None:
        raise RuntimeError("Стиснення не повернуло фінальний набір правил.")
    print("Стиснуто правила")

    serialized_rules = [
        {"conditions": rule.conditions, "decision": rule.decision}
        for rule in compressor.rules_
    ]
    rule_metrics = calculate_rule_metrics(
        serialized_rules,
        Z_validation,
        y_model_validation,
    )

    predicate_names = _read_attribute_names(dataset, DATASETS_DIR / dataset)
    if len(predicate_names) != B_train.shape[1]:
        raise ValueError(
            f"Кількість назв атрибутів {dataset} не відповідає семантичним векторам."
        )
    registry: list[dict[str, Any]] = [
        {
            "selected_position": position,
            "attribute_index": attribute_index,
            "name": predicate_names[attribute_index],
        }
        for position, attribute_index in enumerate(selected_indices)
    ]
    (output_dir / "attribute_registry.json").write_text(
        json.dumps(registry, indent=2),
        encoding="utf-8",
    )
    ranked_rule_indices = sorted(
        range(len(compressor.rules_)),
        key=lambda index: (
            -rule_metrics[index]["consistency"],
            -rule_metrics[index]["coverage"],
            index,
        ),
    )
    (output_dir / "rule_metrics.json").write_text(
        json.dumps(
            {
                "evaluation_split": "validation",
                "ranking": [
                    "consistency_desc",
                    "coverage_desc",
                    "rule_index_asc",
                ],
                "rules": [
                    {
                        "rank": rank,
                        "rule_index": rule_index,
                        "decision": serialized_rules[rule_index]["decision"],
                        "conditions": [
                            {
                                "attribute_index": attribute_index,
                                "attribute": predicate_names[
                                    selected_indices[attribute_index]
                                ],
                                "category": category,
                            }
                            for attribute_index, category in serialized_rules[
                                rule_index
                            ]["conditions"]
                        ],
                        **rule_metrics[rule_index],
                    }
                    for rank, rule_index in enumerate(ranked_rule_indices, start=1)
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "explainer_config.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "model": model_name,
                "seed": seed,
                "selected_attribute_count": k,
                "selected_attribute_indices": selected_indices,
                "discretization_method": discretizer.method,
                "discretization_bins": discretizer.n_bins,
                "rule_count_before_compression": len(inducer.rules_),
                "rule_count_after_compression": len(compressor.rules_ or ()),
                "validation_fidelity_before_compression": (
                    compressor.fidelity_before_compression_
                ),
                "validation_coverage_before_compression": (
                    compressor.coverage_before_compression_
                ),
                "fidelity_min": compressor.f_min,
                "coverage_min": compressor.c_min,
                "validation_fidelity": compressor.fidelity_,
                "validation_coverage": compressor.coverage_,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    rules_path = output_dir / "rules.json"
    if not rules_path.is_file():
        raise RuntimeError("Стиснення не створило фінальний файл rules.json.")
    return rules_path


def fit_explainer_without_selection_and_compression(
    *,
    dataset: str,
    model_name: str,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
) -> None:
    """Оцінити правила на test без відбору атрибутів і компресії."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset має бути одним із: {', '.join(DATASETS)}.")
    if model_name not in MODELS:
        raise ValueError(f"model_name має бути одним із: {', '.join(MODELS)}.")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size має бути додатним цілим числом.")

    classifier_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = classifier_dir / "model_config.json"
    checkpoint_path = classifier_dir / "best_model.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {classifier_dir}."
        )

    if classifier_files_exist:
        missing_latents = [
            classifier_dir / f"latent_{split}.npz"
            for split in ("train", "val", "test")
            if not (classifier_dir / f"latent_{split}.npz").is_file()
        ]
        if missing_latents:
            missing_files = ", ".join(path.name for path in missing_latents)
            raise FileNotFoundError(
                f"Знайдено файли класифікатора, але відсутні latent-файли: "
                f"{missing_files} у {classifier_dir}."
            )
        classifier = Classifier.load_configuration(config_path)
    else:
        classifier = Classifier(dataset, model_name)
        config_path = classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )

    output_dir = config_path.parent
    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    def load_split(split: str) -> dict[str, np.ndarray]:
        with np.load(output_dir / f"latent_{split}.npz") as archive:
            return {
                "features": archive["latent_vectors"],
                "labels": archive["class_labels"],
                "semantics": archive["semantic_targets"],
            }

    train_data = load_split("train")
    validation_data = load_split("val")
    test_data = load_split("test")
    A_train = train_data["features"]
    B_train = train_data["semantics"]
    A_validation = validation_data["features"]
    B_validation = validation_data["semantics"]
    A_test = test_data["features"]
    B_test = test_data["semantics"]
    labels_test = test_data["labels"]
    if (
        labels_test.ndim != 1
        or labels_test.size != A_test.shape[0]
        or not np.issubdtype(labels_test.dtype, np.integer)
        or np.any(labels_test < 0)
        or np.any(labels_test >= len(class_names))
    ):
        raise ValueError("Мітки test-вибірки не відповідають класам класифікатора.")

    if classifier.model is None:
        raise RuntimeError("Після навчання не ініціалізовано базовий класифікатор.")
    model = classifier.model

    def predict_classes(latents: np.ndarray) -> np.ndarray:
        predictions = []
        output_layer = model.get_submodule("fc")
        with torch.inference_mode():
            for start in range(0, latents.shape[0], batch_size):
                features = torch.as_tensor(
                    latents[start : start + batch_size],
                    dtype=torch.float32,
                    device=classifier.device,
                )
                logits = output_layer(features)
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(predictions)

    alpha_candidates = np.logspace(np.log10(0.001), np.log10(1000), num=50)
    transition_path = output_dir / "transition.npz"
    if transition_path.is_file():
        mapper = SemanticMapper.load(transition_path)
        expected_shape = (A_train.shape[1], B_train.shape[1])
        transition_matrix = mapper.transition_matrix_
        if transition_matrix is None or transition_matrix.shape != expected_shape:
            found_shape = (
                transition_matrix.shape if transition_matrix is not None else None
            )
            raise ValueError(
                f"Розмір матриці переходу має бути {expected_shape}, "
                f"отримано {found_shape}."
            )
    else:
        mapper = SemanticMapper()
        with tempfile.TemporaryDirectory() as temporary_dir:
            mapper.fit(
                A_train,
                B_train,
                A_validation,
                B_validation,
                alpha_candidates,
                output_dir=Path(temporary_dir),
            )

    B_hat_train = mapper.transform(A_train)
    B_hat_test = mapper.transform(A_test)
    discretizer = Discretizer(method="quantile", n_bins=3).fit(B_hat_train)
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати навчальні семантичні ознаки.")
    test_bins = discretizer.transform(B_hat_test)
    Z_test = np.asarray(("low", "mid", "high"))[test_bins]

    y_model_train = class_names[predict_classes(A_train)]
    predicted_classes_test = predict_classes(A_test)
    y_model_test = class_names[predicted_classes_test]
    inducer = RuleInducer().fit(Z_train, y_model_train)
    if inducer.rules_ is None:
        raise RuntimeError("Індукція не повернула набір правил.")

    fidelity, coverage, _ = RuleCompressor._metrics(
        list(inducer.rules_),
        tuple(tuple(row) for row in Z_test),
        tuple(y_model_test),
    )
    average_rule_length = (
        float(np.mean([len(rule.conditions) for rule in inducer.rules_]))
        if inducer.rules_
        else 0.0
    )
    print(f"Кількість правил: {len(inducer.rules_)}")
    print(f"Середня кількість умов у правилі: {average_rule_length:.4f}")
    print(f"Покриття на test: {coverage:.4f}")
    print(f"Fidelity правил до прогнозів моделі ŷ на test: {fidelity:.4f}")


def fit_explainer_with_mutual_information_without_compression(
    *,
    dataset: str,
    model_name: str,
    k: int = 20,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
) -> None:
    """Відібрати top-k атрибутів за MI й оцінити правила без компресії."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset має бути одним із: {', '.join(DATASETS)}.")
    if model_name not in MODELS:
        raise ValueError(f"model_name має бути одним із: {', '.join(MODELS)}.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k має бути додатним цілим числом.")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size має бути додатним цілим числом.")

    classifier_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = classifier_dir / "model_config.json"
    checkpoint_path = classifier_dir / "best_model.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {classifier_dir}."
        )

    if classifier_files_exist:
        missing_latents = [
            classifier_dir / f"latent_{split}.npz"
            for split in ("train", "val", "test")
            if not (classifier_dir / f"latent_{split}.npz").is_file()
        ]
        if missing_latents:
            missing_files = ", ".join(path.name for path in missing_latents)
            raise FileNotFoundError(
                f"Знайдено файли класифікатора, але відсутні latent-файли: "
                f"{missing_files} у {classifier_dir}."
            )
        classifier = Classifier.load_configuration(config_path)
    else:
        classifier = Classifier(dataset, model_name)
        config_path = classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )

    output_dir = config_path.parent
    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    def load_split(split: str) -> dict[str, np.ndarray]:
        with np.load(output_dir / f"latent_{split}.npz") as archive:
            return {
                "features": archive["latent_vectors"],
                "labels": archive["class_labels"],
                "semantics": archive["semantic_targets"],
            }

    train_data = load_split("train")
    validation_data = load_split("val")
    test_data = load_split("test")
    A_train = train_data["features"]
    B_train = train_data["semantics"]
    labels_train = train_data["labels"]
    A_validation = validation_data["features"]
    B_validation = validation_data["semantics"]
    A_test = test_data["features"]
    B_test = test_data["semantics"]
    labels_test = test_data["labels"]
    if (
        labels_test.ndim != 1
        or labels_test.size != A_test.shape[0]
        or not np.issubdtype(labels_test.dtype, np.integer)
        or np.any(labels_test < 0)
        or np.any(labels_test >= len(class_names))
    ):
        raise ValueError("Мітки test-вибірки не відповідають класам класифікатора.")
    if (
        labels_train.ndim != 1
        or labels_train.size != B_train.shape[0]
        or not np.issubdtype(labels_train.dtype, np.integer)
        or np.any(labels_train < 0)
        or np.any(labels_train >= len(class_names))
    ):
        raise ValueError(
            "Мітки train-вибірки не відповідають семантичним атрибутам "
            "і класам класифікатора."
        )
    if np.unique(labels_train).size < 2:
        raise ValueError(
            "Для відбору атрибутів за взаємною інформацією потрібні "
            "щонайменше два класи у train-вибірці."
        )
    if k > B_train.shape[1]:
        raise ValueError(
            f"k={k} перевищує кількість атрибутів {dataset} ({B_train.shape[1]})."
        )

    if classifier.model is None:
        raise RuntimeError("Після навчання не ініціалізовано базовий класифікатор.")
    model = classifier.model

    def predict_classes(latents: np.ndarray) -> np.ndarray:
        predictions = []
        output_layer = model.get_submodule("fc")
        with torch.inference_mode():
            for start in range(0, latents.shape[0], batch_size):
                features = torch.as_tensor(
                    latents[start : start + batch_size],
                    dtype=torch.float32,
                    device=classifier.device,
                )
                logits = output_layer(features)
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(predictions)

    discrete_features = np.asarray(
        [np.unique(B_train[:, index]).size <= 2 for index in range(B_train.shape[1])],
        dtype=bool,
    )
    mutual_information = mutual_info_classif(
        B_train,
        labels_train,
        discrete_features=discrete_features,
        n_neighbors=min(3, B_train.shape[0] - 1),
        random_state=seed,
    )
    selected_indices = np.argsort(-mutual_information, kind="stable")[:k]

    alpha_candidates = np.logspace(np.log10(0.001), np.log10(1000), num=50)
    transition_path = output_dir / "transition.npz"
    if transition_path.is_file():
        mapper = SemanticMapper.load(transition_path)
        expected_shape = (A_train.shape[1], B_train.shape[1])
        transition_matrix = mapper.transition_matrix_
        if transition_matrix is None or transition_matrix.shape != expected_shape:
            found_shape = (
                transition_matrix.shape if transition_matrix is not None else None
            )
            raise ValueError(
                f"Розмір матриці переходу має бути {expected_shape}, "
                f"отримано {found_shape}."
            )

    B_hat_train = mapper.transform(A_train)[:, selected_indices]
    B_hat_test = mapper.transform(A_test)
    B_hat_test = B_hat_test[:, selected_indices]
    discretizer = Discretizer(method="quantile", n_bins=3).fit(B_hat_train)
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати відібрані семантичні ознаки.")
    test_bins = discretizer.transform(B_hat_test)
    Z_test = np.asarray(("low", "mid", "high"))[test_bins]

    y_model_train = class_names[predict_classes(A_train)]
    predicted_classes_test = predict_classes(A_test)
    y_model_test = class_names[predicted_classes_test]
    inducer = RuleInducer().fit(Z_train, y_model_train)
    if inducer.rules_ is None:
        raise RuntimeError("Індукція не повернула набір правил.")

    fidelity, coverage, _ = RuleCompressor._metrics(
        list(inducer.rules_),
        tuple(tuple(row) for row in Z_test),
        tuple(y_model_test),
    )
    average_rule_length = (
        float(np.mean([len(rule.conditions) for rule in inducer.rules_]))
        if inducer.rules_
        else 0.0
    )
    print(f"Кількість відібраних атрибутів: {len(selected_indices)}")
    print(f"Кількість правил: {len(inducer.rules_)}")
    print(f"Середня кількість умов у правилі: {average_rule_length:.4f}")
    print(f"Покриття на test: {coverage:.4f}")
    print(f"Fidelity правил до прогнозів моделі ŷ на test: {fidelity:.4f}")


def fit_explainer_with_integrated_selection_without_compression(
    *,
    dataset: str,
    model_name: str,
    k: int = 20,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
) -> None:
    """Відібрати top-k атрибутів інтегральною оцінкою без компресії правил."""
    if dataset not in DATASETS:
        raise ValueError(f"dataset має бути одним із: {', '.join(DATASETS)}.")
    if model_name not in MODELS:
        raise ValueError(f"model_name має бути одним із: {', '.join(MODELS)}.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k має бути додатним цілим числом.")
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
    ):
        raise ValueError("batch_size має бути додатним цілим числом.")

    classifier_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = classifier_dir / "model_config.json"
    checkpoint_path = classifier_dir / "best_model.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {classifier_dir}."
        )

    if classifier_files_exist:
        missing_latents = [
            classifier_dir / f"latent_{split}.npz"
            for split in ("train", "val", "test")
            if not (classifier_dir / f"latent_{split}.npz").is_file()
        ]
        if missing_latents:
            missing_files = ", ".join(path.name for path in missing_latents)
            raise FileNotFoundError(
                f"Знайдено файли класифікатора, але відсутні latent-файли: "
                f"{missing_files} у {classifier_dir}."
            )
        classifier = Classifier.load_configuration(config_path)
    else:
        classifier = Classifier(dataset, model_name)
        config_path = classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )

    output_dir = config_path.parent
    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    def load_split(split: str) -> dict[str, np.ndarray]:
        with np.load(output_dir / f"latent_{split}.npz") as archive:
            return {
                "features": archive["latent_vectors"],
                "labels": archive["class_labels"],
                "semantics": archive["semantic_targets"],
            }

    train_data = load_split("train")
    validation_data = load_split("val")
    test_data = load_split("test")
    A_train = train_data["features"]
    B_train = train_data["semantics"]
    labels_train = train_data["labels"]
    A_validation = validation_data["features"]
    B_validation = validation_data["semantics"]
    labels_validation = validation_data["labels"]
    A_test = test_data["features"]
    B_test = test_data["semantics"]
    labels_test = test_data["labels"]
    if B_train.shape[1] < k:
        raise ValueError(
            f"k={k} перевищує кількість атрибутів {dataset} ({B_train.shape[1]})."
        )
    if (
        labels_test.ndim != 1
        or labels_test.size != A_test.shape[0]
        or not np.issubdtype(labels_test.dtype, np.integer)
        or np.any(labels_test < 0)
        or np.any(labels_test >= len(class_names))
    ):
        raise ValueError("Мітки test-вибірки не відповідають класам класифікатора.")

    if classifier.model is None:
        raise RuntimeError("Після навчання не ініціалізовано базовий класифікатор.")
    model = classifier.model

    def predict_classes(latents: np.ndarray) -> np.ndarray:
        predictions = []
        output_layer = model.get_submodule("fc")
        with torch.inference_mode():
            for start in range(0, latents.shape[0], batch_size):
                features = torch.as_tensor(
                    latents[start : start + batch_size],
                    dtype=torch.float32,
                    device=classifier.device,
                )
                logits = output_layer(features)
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        return np.concatenate(predictions)

    alpha_candidates = np.logspace(np.log10(0.001), np.log10(1000), num=50)
    transition_path = output_dir / "transition.npz"
    if transition_path.is_file():
        mapper = SemanticMapper.load(transition_path)
        expected_shape = (A_train.shape[1], B_train.shape[1])
        transition_matrix = mapper.transition_matrix_
        if transition_matrix is None or transition_matrix.shape != expected_shape:
            found_shape = (
                transition_matrix.shape if transition_matrix is not None else None
            )
            raise ValueError(
                f"Розмір матриці переходу має бути {expected_shape}, "
                f"отримано {found_shape}."
            )
    else:
        mapper = SemanticMapper().fit(
            A_train,
            B_train,
            A_validation,
            B_validation,
            alpha_candidates,
            output_dir=output_dir,
        )

    B_hat_train = mapper.transform(A_train)
    rng = np.random.default_rng(seed)
    reconstructed_runs = []
    validation_runs = []
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary_dir:
        for run_index in range(TRANSITION_BOOTSTRAP_RUNS):
            bootstrap_indices = np.concatenate(
                [
                    rng.choice(indices, size=indices.size, replace=True)
                    for label in np.unique(labels_train)
                    if (indices := np.flatnonzero(labels_train == label)).size
                ]
            )
            bootstrap_mapper = SemanticMapper().fit(
                A_train[bootstrap_indices],
                B_train[bootstrap_indices],
                A_validation,
                B_validation,
                alpha_candidates,
                output_dir=Path(temporary_dir),
            )
            reconstructed_runs.append(bootstrap_mapper.transform(A_train))
            validation_runs.append(bootstrap_mapper.transform(A_validation))
    reconstructed_runs_array = np.stack(reconstructed_runs)
    validation_runs_array = np.stack(validation_runs)

    selection = AttributeSelector(random_state=seed).fit(
        B_train,
        labels_train,
        reconstructed_runs_array,
        k=k,
        validation_data=(B_validation, labels_validation, validation_runs_array),
        output_dir=output_dir,
    )
    selected_indices = [
        entry.attribute_index
        for entry in selection.rating
        if entry.attribute_index in selection.S_K
    ]

    B_hat_train_selected = B_hat_train[:, selected_indices]
    B_hat_test = mapper.transform(A_test)
    reconstruction_mae = float(np.mean(np.abs(B_test - B_hat_test)))
    B_hat_test_selected = B_hat_test[:, selected_indices]
    discretizer = Discretizer(method="quantile", n_bins=3).fit(
        B_hat_train_selected,
        output_dir=output_dir,
    )
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати відібрані семантичні ознаки.")
    test_bins = discretizer.transform(B_hat_test_selected)
    Z_test = np.asarray(("low", "mid", "high"))[test_bins]

    y_model_train = class_names[predict_classes(A_train)]
    predicted_classes_test = predict_classes(A_test)
    y_model_test = class_names[predicted_classes_test]
    inducer = RuleInducer().fit(Z_train, y_model_train)
    if inducer.rules_ is None:
        raise RuntimeError("Індукція не повернула набір правил.")

    fidelity, coverage, _ = RuleCompressor._metrics(
        list(inducer.rules_),
        tuple(tuple(row) for row in Z_test),
        tuple(y_model_test),
    )
    average_rule_length = (
        float(np.mean([len(rule.conditions) for rule in inducer.rules_]))
        if inducer.rules_
        else 0.0
    )
    print(f"Кількість відібраних атрибутів: {len(selected_indices)}")
    print(f"Кількість правил: {len(inducer.rules_)}")
    print(f"Середня кількість умов у правилі: {average_rule_length:.4f}")
    print(f"Покриття на test: {coverage:.4f}")
    print(f"Fidelity правил до прогнозів моделі ŷ на test: {fidelity:.4f}")

if __name__ == "__main__":
    fit_explainer(dataset="AwA2", model_name="resnet50", k=10)
