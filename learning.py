from __future__ import annotations

import torch
import asyncio
import numpy as np
import json
import tempfile
from datetime import datetime
from pathlib import Path
from sklearn.feature_selection import mutual_info_classif
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from database.connection import db_session
from database.models import Experiment, ClassifierModel, Dataset
from scripts.attribute_selector import AttributeSelector, selection_to_payload
from scripts.classifier import (
    DATASETS,
    DATASETS_DIR,
    MODEL_CONFIGS_DIR,
    MODELS,
    Classifier,
)
from scripts.dataset import read_attribute_names, missing_split_files, load_split
from scripts.discretizer import Discretizer
from scripts.rule_compressor import RuleCompressor
from scripts.rule_inducer import RuleInducer
from scripts.semantic_mapper import SemanticMapper


PROJECT_ROOT = Path(__file__).resolve().parent
TRANSITION_BOOTSTRAP_RUNS = 5


def _create_missing_split_files(
    classifier: Classifier,
    output_dir: Path,
    batch_size: int,
    num_workers: int,
) -> None:
    missing_files = missing_split_files(output_dir)
    if not missing_files:
        return

    split_names = {path.stem.rsplit("_", 1)[-1] for path in missing_files}
    classifier.save_latents(
        output_dir,
        split_names,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    remaining_files = missing_split_files(output_dir)
    if remaining_files:
        missing_names = ", ".join(path.name for path in remaining_files)
        raise FileNotFoundError(
            f"Не вдалося створити split-файли: {missing_names} у {output_dir}."
        )


async def fit_explainer(
    *,
    dataset_name: str,
    model_name: str,
    f_min: float,
    c_min: float,
    k: int = 20,
    epochs: int = 5,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    validation_fraction: float = 0.15,
    seed: int = 42,
    num_workers: int = 0,
    pretrained: bool = True,
) -> None:
    """Навчити класифікатор і повний пайплайн правил для вибраного набору.

    AwA2 розбиває зображення всіх 50 класів на train, validation і test.
    CUB використовує офіційне розбиття зображень, а SUN — випадкове розбиття
    зі стратифікацією за класами. Списки розбиттів зберігаються в корені
    проєкту, а постійні артефакти моделі — в теці конфігурації класифікатора.
    ``f_min`` і ``c_min`` задають користувацькі пороги стиснення правил.
    Повертається шлях до ``rules.json``.
    """
    print(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    try:
        async with db_session() as db:
            dataset = await db.scalar(
                select(Dataset).where(Dataset.name == dataset_name)
            )
            if not dataset:
                dataset = Dataset(name=dataset_name)
                db.add(dataset)
            db_classifier_model = await db.scalar(
                select(ClassifierModel).where(ClassifierModel.name == model_name)
            )
            if not db_classifier_model:
                db_classifier_model = ClassifierModel(name=model_name)
                db.add(db_classifier_model)
            await db.commit()
            await db.refresh(dataset)
            await db.refresh(db_classifier_model)
    except OperationalError as exc:
        raise RuntimeError(
            "Помилка підключення до бази даних"
        ) from exc
    
    started_at = datetime.now()

    if dataset_name not in DATASETS:
        raise ValueError(f"dataset має бути одним із: {', '.join(DATASETS)}.")
    if model_name not in MODELS:
        raise ValueError(f"model_name має бути одним із: {', '.join(MODELS)}.")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k має бути додатним цілим числом.")

    base_dir = MODEL_CONFIGS_DIR / model_name / dataset_name
    experiment_id = started_at.strftime("%Y-%m-%d_%H-%M-%S")
    experiment_path = base_dir / experiment_id
    config_path = base_dir / "model_config.json"
    checkpoint_path = base_dir / "model_checkpoint.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {base_dir}."
        )

    if classifier_files_exist:
        classifier = Classifier.load_configuration(config_path)
        _create_missing_split_files(classifier, base_dir, batch_size, num_workers)
        print("Модель завантажено")
    else:
        classifier = Classifier(dataset_name, model_name)
        classifier.train_model(
            output_dir=base_dir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )
        print("Модель збережено")
    config = classifier.config
    class_names = np.asarray(config["classifier_classes"], dtype=str)

    train_data = load_split(base_dir, "train")
    validation_data = load_split(base_dir, "val")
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
            f"k={k} перевищує кількість атрибутів {dataset_name} ({B_train.shape[1]})."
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

    transition_path = base_dir / "transition.npz"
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
        print("Матрицю переходу завантажено")
    else:
        mapper = SemanticMapper().fit(
            A_train,
            B_train,
            A_validation,
            B_validation,
            alpha_candidates,
            output_dir=base_dir,
        )
        print("Матрицю переходу навчено")
    B_hat_train = mapper.transform(A_train)
    B_hat_validation = mapper.transform(A_validation)

    #Повторні навчання T для обрахунку стабільності при відборі атрибутів
    rng = np.random.default_rng(seed)
    reconstructed_runs = []
    validation_runs = []
    with tempfile.TemporaryDirectory(dir=base_dir) as temporary_dir:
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

    attribute_names = read_attribute_names(dataset_name, DATASETS_DIR / dataset_name)
    if len(attribute_names) != B_train.shape[1]:
        raise ValueError(
            f"Кількість назв атрибутів {dataset_name} не відповідає семантичним векторам."
        )
    selection = AttributeSelector(random_state=seed).select(
        B_train,
        labels_train,
        reconstructed_runs,
        k=k,
        validation_data=(B_validation, labels_validation, validation_runs),
        output_dir=experiment_path,
        attribute_names=attribute_names,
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
        output_dir=experiment_path,
    )
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати навчальні семантичні ознаки.")
    validation_bins = discretizer.transform(B_hat_validation_selected)
    Z_validation = np.asarray(("low", "mid", "high"))[validation_bins]
    print("Дискредитовано відібрані атрибути")
    y_model_train = class_names[predict_classes(A_train)]
    y_model_validation = class_names[predict_classes(A_validation)]
    inducer = RuleInducer().induce(Z_train, y_model_train)
    if inducer.rules_ is None:
        raise RuntimeError("Індукція не повернула набір правил.")
    print("Сформовано правила")
    rules_before_compression = tuple(inducer.rules_)
    rules_before_compression_path = experiment_path / "rules_before_compression.json"
    rules_before_compression_path.write_text(
        json.dumps(
            {
                "rules": [
                    {
                        "conditions": [
                            {
                                "feature_index": feature_index,
                                "attribute_index": int(selected_indices[feature_index]),
                                "attribute_name": attribute_names[
                                    int(selected_indices[feature_index])
                                ],
                                "category": (
                                    value.item()
                                    if isinstance(value, np.generic)
                                    else value
                                ),
                            }
                            for feature_index, value in rule.conditions
                        ],
                        "decision": (
                            rule.decision.item()
                            if isinstance(rule.decision, np.generic)
                            else rule.decision
                        ),
                    }
                    for rule in rules_before_compression
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    compressor = RuleCompressor(f_min=f_min, c_min=c_min)
    compressor.compress(
        rules_before_compression,
        (Z_validation, y_model_validation),
        train_data=(Z_train, y_model_train),
        output_dir=experiment_path,
        selected_indices=selected_indices,
        attribute_names=attribute_names,
    )
    if compressor.rules_ is None:
        raise RuntimeError("Стиснення не повернуло фінальний набір правил.")
    if compressor.rule_priorities_ is None:
        raise RuntimeError("Стиснення не повернуло пріоритети фінальних правил.")
    print("Стиснуто правила")

    serialized_rules = [
        {"conditions": rule.conditions, "decision": rule.decision}
        for rule in compressor.rules_
    ]
    
    rules_path = experiment_path / "rules.json"
    if not rules_path.is_file():
        raise RuntimeError("Стиснення не створило фінальний файл rules.json.")
    with rules_path.open(encoding="utf-8") as file:
        rules_payload = json.load(file)

    test_data = load_split(base_dir, "test")
    A_test = test_data["features"]
    B_test = test_data["semantics"]

    mapper.record_test_metrics(A_test, B_test, output_dir=base_dir)
    B_hat_test = mapper.transform(A_test)
    B_hat_test_selected = B_hat_test[:, selected_indices]
    test_bins = discretizer.transform(B_hat_test_selected)
    Z_test = np.asarray(("low", "mid", "high"))[test_bins]
    predicted_classes_test = predict_classes(A_test)
    y_model_test = class_names[predicted_classes_test]
    test_fidelity, test_coverage, _ = compressor._metrics(
        list(compressor.rules_),
        tuple(tuple(row) for row in Z_test),
        tuple(y_model_test),
        rule_priorities=compressor.rule_priorities_,
    )
    final_metrics = {
        "classifier_accuracy": config["test_accuracy"],
        "transition_reconstruction_mae": float(
            np.mean(np.abs(B_test - B_hat_test))
        ),
        "rule_before_compression_count": len(rules_before_compression),
        "rule_count": len(serialized_rules),
        "average_rule_length": (
            float(
                np.mean(
                    [
                        len(rule["conditions"])
                        for rule in serialized_rules
                    ]
                )
            )
            if serialized_rules
            else 0.0
        ),
        "test_coverage": test_coverage,
        "test_fidelity": test_fidelity,
        "val_coverage": compressor.coverage_,
        "val_fidelity": compressor.fidelity_,
    }
    (experiment_path / "experiment_results.json").write_text(
        json.dumps(
            final_metrics,
            indent=2,
        ),
        encoding="utf-8",
    )

    finished_at = datetime.now()
    parameters = {
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "batch_size": batch_size,
        "f_min": f_min,
        "c_min": c_min,
        "K": k
    }
    try:
        async with db_session() as db:
            db.add(
                Experiment(
                    dataset=dataset,
                    classifier_model=db_classifier_model,
                    parameters=parameters,
                    final_metrics=final_metrics,
                    artifact_path=experiment_path.relative_to(PROJECT_ROOT).as_posix(),
                    selected_attributes=selection_to_payload(
                        selection,
                        attribute_names,
                    ),
                    rules=rules_payload,
                    started_at=started_at,
                    finished_at=finished_at
                )
            )
            await db.commit()
    except OperationalError:
        print("Не вдалося зберегти запис про експеримент у базу даних")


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

    base_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = base_dir / "model_config.json"
    checkpoint_path = base_dir / "model_checkpoint.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {base_dir}."
        )

    if classifier_files_exist:
        classifier = Classifier.load_configuration(config_path)
        _create_missing_split_files(classifier, base_dir, batch_size, num_workers)
        print("Модель завантажено")
    else:
        classifier = Classifier(dataset, model_name)
        classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )
        print("Модель збережено")

    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    train_data = load_split(base_dir, "train")
    validation_data = load_split(base_dir, "val")
    test_data = load_split(base_dir, "test")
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
    transition_path = base_dir / "transition.npz"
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
        print("Матрицю переходу завантажено")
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
        print("Матрицю переходу навчено")

    mapper.record_test_metrics(A_test, B_test, output_dir=base_dir)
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
    inducer = RuleInducer().induce(Z_train, y_model_train)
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

    base_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = base_dir / "model_config.json"
    checkpoint_path = base_dir / "model_checkpoint.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {base_dir}."
        )

    if classifier_files_exist:
        classifier = Classifier.load_configuration(config_path)
        _create_missing_split_files(classifier, base_dir, batch_size, num_workers)
        print("Модель завантажено")
    else:
        classifier = Classifier(dataset, model_name)
        classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )
        print("Модель збережено")

    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    train_data = load_split(base_dir, "train")
    validation_data = load_split(base_dir, "val")
    test_data = load_split(base_dir, "test")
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
    transition_path = base_dir / "transition.npz"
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
        print("Матрицю переходу завантажено")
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
        print("Матрицю переходу навчено")

    mapper.record_test_metrics(A_test, B_test, output_dir=base_dir)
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
    inducer = RuleInducer().induce(Z_train, y_model_train)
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

    base_dir = MODEL_CONFIGS_DIR / model_name / dataset
    config_path = base_dir / "model_config.json"
    checkpoint_path = base_dir / "model_checkpoint.pt"
    classifier_files_exist = config_path.is_file() and checkpoint_path.is_file()
    if config_path.is_file() != checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Для завантаження класифікатора потрібні і {config_path.name}, "
            f"і {checkpoint_path.name} у {base_dir}."
        )

    if classifier_files_exist:
        classifier = Classifier.load_configuration(config_path)
        _create_missing_split_files(classifier, base_dir, batch_size, num_workers)
        print("Модель завантажено")
    else:
        classifier = Classifier(dataset, model_name)
        classifier.train_model(
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            validation_fraction=validation_fraction,
            seed=seed,
            num_workers=num_workers,
            pretrained=pretrained,
        )
        print("Модель збережено")

    class_names = np.asarray(classifier.config["classifier_classes"], dtype=str)

    train_data = load_split(base_dir, "train")
    validation_data = load_split(base_dir, "val")
    test_data = load_split(base_dir, "test")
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
    transition_path = base_dir / "transition.npz"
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
        print("Матрицю переходу завантажено")
    else:
        mapper = SemanticMapper().fit(
            A_train,
            B_train,
            A_validation,
            B_validation,
            alpha_candidates,
            output_dir=base_dir,
        )
        print("Матрицю переходу навчено")

    B_hat_train = mapper.transform(A_train)
    rng = np.random.default_rng(seed)
    reconstructed_runs = []
    validation_runs = []
    with tempfile.TemporaryDirectory(dir=base_dir) as temporary_dir:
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
            print(f"Навчено матрицю переходу bootstrap-вибірки #{run_index + 1}")
    reconstructed_runs_array = np.stack(reconstructed_runs)
    validation_runs_array = np.stack(validation_runs)

    mapper.record_test_metrics(A_test, B_test, output_dir=base_dir)
    attribute_names = read_attribute_names(dataset, DATASETS_DIR / dataset)
    if len(attribute_names) != B_train.shape[1]:
        raise ValueError(
            f"Кількість назв атрибутів {dataset} не відповідає семантичним векторам."
        )
    selection = AttributeSelector(random_state=seed).select(
        B_train,
        labels_train,
        reconstructed_runs_array,
        k=k,
        validation_data=(B_validation, labels_validation, validation_runs_array),
        output_dir=base_dir,
        attribute_names=attribute_names,
    )
    selected_indices = [
        entry.attribute_index
        for entry in selection.rating
        if entry.attribute_index in selection.S_K
    ]

    B_hat_train_selected = B_hat_train[:, selected_indices]
    B_hat_test = mapper.transform(A_test)
    B_hat_test_selected = B_hat_test[:, selected_indices]
    discretizer = Discretizer(method="quantile", n_bins=3).fit(
        B_hat_train_selected,
        output_dir=base_dir,
    )
    Z_train = discretizer.Z_train_
    if Z_train is None:
        raise RuntimeError("Не вдалося дискретизувати відібрані семантичні ознаки.")
    test_bins = discretizer.transform(B_hat_test_selected)
    Z_test = np.asarray(("low", "mid", "high"))[test_bins]

    y_model_train = class_names[predict_classes(A_train)]
    predicted_classes_test = predict_classes(A_test)
    y_model_test = class_names[predicted_classes_test]
    inducer = RuleInducer().induce(Z_train, y_model_train)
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
    asyncio.run(
        fit_explainer(
            dataset_name="AwA2",
            model_name="resnet50",
            f_min=0.7,
            c_min=0.7,
            k=5,
        )
    )
