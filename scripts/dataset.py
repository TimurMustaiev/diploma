from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from scipy.io import loadmat


@dataclass
class Sample:
    """Зображення з міткою класу, семантичним вектором та ідентифікатором."""

    path: Path
    sample_id: str
    class_id: int
    semantics: np.ndarray


def _split_class_samples(
    class_samples: list[Sample],
    dataset: str,
    validation_fraction: float,
    rng: np.random.Generator,
    validation_count: int | None = None,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Розбити зразки одного класу на train, validation і test."""
    if len(class_samples) < 2:
        raise ValueError("Кожному класу потрібно щонайменше два навчальні зображення.")
    order = rng.permutation(len(class_samples))
    if validation_count is None:
        validation_count = max(1, round(len(class_samples) * validation_fraction))
    train, validation, test = [], [], []
    if dataset == "AwA2":
        train_count, validation_count, test_count = _awa2_split_counts(
            len(class_samples)
        )
        validation.extend(class_samples[i] for i in order[:validation_count])
        test.extend(
            class_samples[i]
            for i in order[validation_count : validation_count + test_count]
        )
        train.extend(class_samples[i] for i in order[-train_count:])
    elif dataset == "SUN_Attribute":
        if len(class_samples) < 3:
            raise ValueError("Кожному класу SUN потрібно щонайменше три зображення.")
        validation_count = min(validation_count, len(class_samples) - 2)
        test_count = min(
            max(1, round(len(class_samples) * 0.2)),
            len(class_samples) - validation_count - 1,
        )
        test.extend(
            class_samples[i]
            for i in order[validation_count : validation_count + test_count]
        )
        validation.extend(class_samples[i] for i in order[:validation_count])
        train.extend(class_samples[i] for i in order[validation_count + test_count :])
    else:
        validation.extend(class_samples[i] for i in order[:validation_count])
        train.extend(class_samples[i] for i in order[validation_count:])
    return train, validation, test


def _awa2_split_counts(sample_count: int) -> tuple[int, int, int]:
    """Розподілити кількість зображень класу у пропорції 70/15/15."""
    if sample_count < 3:
        raise ValueError(
            "Кожному класу AwA2 потрібно щонайменше три зображення "
            "для train, validation і test."
        )

    weighted_counts = (14 * sample_count, 3 * sample_count, 3 * sample_count)
    counts = [value // 20 for value in weighted_counts]
    remainders = [value % 20 for value in weighted_counts]
    remaining = sample_count - sum(counts)
    for split_index in sorted(range(3), key=lambda index: (-remainders[index], index))[
        :remaining
    ]:
        counts[split_index] += 1

    for split_index, count in enumerate(counts):
        if count == 0:
            donor_index = max(
                (index for index, donor_count in enumerate(counts) if donor_count > 1),
                key=lambda index: counts[index] * 20 - weighted_counts[index],
            )
            counts[donor_index] -= 1
            counts[split_index] = 1

    return counts[0], counts[1], counts[2]


def _stratified_validation_counts(
    class_samples: dict[int, list[Sample]],
    validation_fraction: float,
    rng: np.random.Generator,
) -> dict[int, int]:
    """Розподілити округлення валідаційної частки між класами."""
    sizes = {class_id: len(samples) for class_id, samples in class_samples.items()}
    if any(size < 2 for size in sizes.values()):
        raise ValueError("Кожному класу CUB потрібно щонайменше два train-зображення.")

    counts = {
        class_id: min(size - 1, max(1, int(size * validation_fraction)))
        for class_id, size in sizes.items()
    }
    target_count = min(
        sum(size - 1 for size in sizes.values()),
        max(len(sizes), round(sum(sizes.values()) * validation_fraction)),
    )
    remaining = target_count - sum(counts.values())

    # Largest remainders keep each class proportional while matching the global target.
    tie_order = rng.permutation(sorted(sizes))
    tie_rank = {class_id: rank for rank, class_id in enumerate(tie_order)}
    class_order = sorted(
        sizes,
        key=lambda class_id: (
            -(sizes[class_id] * validation_fraction % 1),
            tie_rank[class_id],
        ),
    )
    for class_id in class_order:
        if remaining == 0:
            break
        if counts[class_id] < sizes[class_id] - 1:
            counts[class_id] += 1
            remaining -= 1
    if remaining:
        raise ValueError("Не вдалося розподілити валідаційні зображення CUB.")
    return counts


def _load_saved_splits(
    split_file: Path,
    dataset: str,
    samples: list[Sample],
    classes: list[str],
    metadata: dict[str, Any],
    validation_fraction: float,
    seed: int,
) -> dict[str, list[Sample]] | None:
    """Завантажити та перевірити збережений список ідентифікаторів зображень."""
    data = json.loads(split_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Файл розбиття має некоректний формат: {split_file}.")
    if (
        data.get("dataset") != dataset
        or data.get("seed") != seed
        or data.get("validation_fraction") != validation_fraction
    ):
        raise ValueError(
            f"Параметри збереженого розбиття {split_file.name} не збігаються "
            "з поточним запуском. Видаліть цей файл, щоб створити розбиття заново."
        )

    sample_by_id = {sample.sample_id: sample for sample in samples}
    if len(sample_by_id) != len(samples):
        raise ValueError("Ідентифікатори зображень датасету мають бути унікальними.")
    try:
        split_ids = data["splits"]
        splits = {
            name: [sample_by_id[sample_id] for sample_id in split_ids[name]]
            for name in ("train", "val", "test")
        }
    except (KeyError, TypeError) as error:
        raise ValueError(f"Файл розбиття має некоректний формат: {split_file}.") from error

    flattened_ids = [
        sample.sample_id
        for split in splits.values()
        for sample in split
    ]
    if len(flattened_ids) != len(set(flattened_ids)) or set(flattened_ids) != set(
        sample_by_id
    ):
        raise ValueError(
            f"Файл розбиття {split_file} повинен містити кожне зображення рівно один раз."
        )
    if any(not split for split in splits.values()):
        raise ValueError(f"Файл розбиття {split_file} містить порожню частину.")

    if dataset == "AwA2":
        expected_classes = set(range(len(classes)))
        if any(
            {sample.class_id for sample in split} != expected_classes
            for split in splits.values()
        ):
            raise ValueError(
                f"Кожен клас AwA2 має бути представлений у всіх частинах: {split_file}."
            )
        class_sizes = {
            class_id: sum(sample.class_id == class_id for sample in samples)
            for class_id in expected_classes
        }
        for class_id, class_size in class_sizes.items():
            train_count, validation_count, test_count = _awa2_split_counts(
                class_size
            )
            expected_counts = {
                "train": train_count,
                "val": validation_count,
                "test": test_count,
            }
            if any(
                sum(sample.class_id == class_id for sample in splits[name]) != count
                for name, count in expected_counts.items()
            ):
                raise ValueError(
                    "Розбиття AwA2 має відповідати пропорції 70/15/15: "
                    f"{split_file}."
                )
    elif dataset == "CUB_200_2011":
        official_train = set(metadata["train_ids"])
        if {sample.sample_id for sample in splits["test"]} != (
            set(sample_by_id) - official_train
        ):
            raise ValueError(
                f"Тестова частина CUB має збігатися з офіційним поділом: {split_file}."
            )
        class_train: dict[int, list[Sample]] = defaultdict(list)
        for sample in samples:
            if sample.sample_id in official_train:
                class_train[sample.class_id].append(sample)
        expected_validation_counts = _stratified_validation_counts(
            class_train,
            validation_fraction,
            np.random.default_rng(seed),
        )
        actual_validation_counts = {
            class_id: sum(sample.class_id == class_id for sample in splits["val"])
            for class_id in class_train
        }
        if actual_validation_counts != expected_validation_counts:
            raise ValueError(
                "Валідаційна частина CUB має бути стратифікована за класами: "
                f"{split_file}."
            )
    return splits


def make_splits(
    dataset: str,
    samples: list[Sample],
    classes: list[str],
    metadata: dict[str, Any],
    validation_fraction: float,
    seed: int,
    split_file: Path | None = None,
) -> tuple[dict[str, list[Sample]], list[str]]:
    """Сформувати розбиття датасету з урахуванням офіційних розбиттів."""
    if dataset == "AwA2" and validation_fraction != 0.15:
        raise ValueError("Для AwA2 частка validation має дорівнювати 0.15.")
    if split_file is not None and split_file.is_file():
        saved_splits = _load_saved_splits(
            split_file,
            dataset,
            samples,
            classes,
            metadata,
            validation_fraction,
            seed,
        )
        if saved_splits is not None:
            return saved_splits, classes

    rng = np.random.default_rng(seed)
    train_candidates, test = [], []
    if dataset == "AwA2":
        train_candidates = samples
        classifier_classes = classes
    else:
        official_train = set(metadata.get("train_ids", []))
        train_candidates = [
            sample
            for sample in samples
            if dataset == "SUN_Attribute" or sample.sample_id in official_train
        ]
        test = [
            sample
            for sample in samples
            if dataset == "CUB_200_2011" and sample.sample_id not in official_train
        ]
        classifier_classes = classes

    by_class: dict[int, list[Sample]] = defaultdict(list)
    for sample in train_candidates:
        by_class[sample.class_id].append(sample)
    train, validation = [], []
    cub_validation_counts = (
        _stratified_validation_counts(by_class, validation_fraction, rng)
        if dataset == "CUB_200_2011"
        else {}
    )
    for class_samples in by_class.values():
        class_train, class_validation, class_test = _split_class_samples(
            class_samples,
            dataset,
            validation_fraction,
            rng,
            cub_validation_counts.get(class_samples[0].class_id),
        )
        train.extend(class_train)
        validation.extend(class_validation)
        test.extend(class_test)
    if not train or not validation or not test:
        raise ValueError("Розбиття повинне містити train, validation і test.")
    splits = {"train": train, "val": validation, "test": test}
    if split_file is not None:
        split_data = {
            "dataset": dataset,
            "seed": seed,
            "validation_fraction": validation_fraction,
            # Save image IDs instead of derived features so all model runs share the same samples.
            "splits": {
                name: [sample.sample_id for sample in split]
                for name, split in splits.items()
            },
        }
        split_file.write_text(
            json.dumps(split_data, indent=2),
            encoding="utf-8",
        )
    return splits, classifier_classes


def read_classes(path: Path) -> list[str]:
    return [line.split(maxsplit=1)[1] for line in path.read_text(encoding="utf-8").splitlines()]


def read_awa2(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати AwA2 та приєднати класовий бінарний вектор атрибутів."""
    classes = read_classes(root / "classes.txt")
    attributes = np.loadtxt(root / "predicate-matrix-binary.txt", dtype=np.float32)
    samples = [
        Sample(image, image.relative_to(root).as_posix(), class_id, attributes[class_id])
        for class_id, name in enumerate(classes)
        for image in sorted((root / "JPEGImages" / name).glob("*"))
        if image.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    train = (root / "trainclasses.txt").read_text(encoding="utf-8").splitlines()
    test = (root / "testclasses.txt").read_text(encoding="utf-8").splitlines()
    if (
        attributes.shape[0] != len(classes)
        or set(train) & set(test)
        or set(train + test) != set(classes)
    ):
        raise ValueError("Файли класів або матриця атрибутів AwA2 не узгоджені.")
    if not samples:
        raise FileNotFoundError(f"Не знайдено зображень AwA2 у {root / 'JPEGImages'}.")
    return samples, classes, {"train_classes": train, "test_classes": test}


def read_cub(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати офіційне розбиття CUB і бінарні атрибути окремих зображень."""
    classes = read_classes(root / "classes.txt")
    image_paths = {
        int(key): value
        for key, value in (
            line.split(maxsplit=1)
            for line in (root / "images.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    labels = {
        int(key): int(value) - 1
        for key, value in (
            line.split()
            for line in (root / "image_class_labels.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    official_train = {
        int(key): value == "1"
        for key, value in (
            line.split()
            for line in (root / "train_test_split.txt").read_text(encoding="utf-8").splitlines()
        )
    }
    attribute_count = len((root / "attributes.txt").read_text(encoding="utf-8").splitlines())
    attribute_ids = {image_id: row for row, image_id in enumerate(image_paths)}
    semantics = np.zeros((len(image_paths), attribute_count), dtype=np.float32)
    seen = np.zeros_like(semantics, dtype=bool)
    annotation_path = root / "attributes" / "image_attribute_labels.txt"
    for line in annotation_path.read_text(encoding="utf-8").splitlines():
        image_id, attribute_id, present, *_ = line.split()
        row, column = attribute_ids[int(image_id)], int(attribute_id) - 1
        if not 0 <= column < attribute_count or present not in {"0", "1"} or seen[row, column]:
            raise ValueError(f"Некоректна або повторна анотація CUB: {line}")
        semantics[row, column] = float(present)
        seen[row, column] = True
    if (
        not seen.all()
        or set(labels) != set(image_paths)
        or set(official_train) != set(image_paths)
    ):
        raise ValueError("Файли зображень, розбиття та атрибутів CUB не узгоджені.")

    samples = [
        Sample(
            root / "images" / image_paths[image_id],
            image_paths[image_id],
            labels[image_id],
            semantics[attribute_ids[image_id]],
        )
        for image_id in sorted(image_paths)
    ]
    return samples, classes, {
        "train_ids": [image_paths[i] for i in image_paths if official_train[i]],
        "cub_attribute_encoding": "binary_presence_only",
    }


def read_sun(root: Path) -> tuple[list[Sample], list[str], dict[str, Any]]:
    """Зчитати SUN із готовими агрегованими неперервними оцінками атрибутів."""
    image_entries = loadmat(root / "images.mat")["images"].reshape(-1)
    semantics = loadmat(root / "attributeLabels_continuous.mat")["labels_cv"]
    paths = []
    for entry in image_entries:
        while isinstance(entry, np.ndarray):
            entry = entry.item()
        paths.append(str(entry))
    if len(paths) != len(semantics):
        raise ValueError("Кількість зображень і векторів атрибутів SUN не збігається.")
    classes = sorted({PurePosixPath(path).parent.name for path in paths})
    class_ids = {name: index for index, name in enumerate(classes)}
    samples = [
        Sample(
            root / "images" / Path(*PurePosixPath(path).parts),
            path,
            class_ids[PurePosixPath(path).parent.name],
            semantics[index].astype(np.float32),
        )
        for index, path in enumerate(paths)
    ]
    missing = next((sample.path for sample in samples if not sample.path.is_file()), None)
    if missing:
        raise FileNotFoundError(f"Зображення SUN не знайдено: {missing}")
    return samples, classes, {"sun_attribute_encoding": "official_aggregated_continuous_values"}


def read_attribute_names(dataset: str, dataset_dir: Path) -> list[str]:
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


def missing_split_files(base_dir: Path) -> list[Path]:
    required_files = []
    for split in ("train", "val", "test"):
        required_files.extend(
            (
                base_dir / f"latent_{split}.npz",
                base_dir / f"class_labels_{split}.npy",
                base_dir / f"semantic_targets_{split}.npy",
                base_dir / f"sample_ids_{split}.npy",
            )
        )
    return [path for path in required_files if not path.is_file()]


def load_split(base_dir: Path, split: str) -> dict[str, np.ndarray]:
    with np.load(base_dir / f"latent_{split}.npz") as archive:
        features = archive["latent_vectors"]
    return {
        "features": features,
        "labels": np.load(base_dir / f"class_labels_{split}.npy"),
        "semantics": np.load(base_dir / f"semantic_targets_{split}.npy"),
        "sample_ids": np.load(base_dir / f"sample_ids_{split}.npy"),
    }