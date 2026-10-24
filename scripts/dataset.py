from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any
from scipy.io import loadmat

import numpy as np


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
    awa2_closed_set: bool,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Розбити зразки одного класу на train, validation і test."""
    if len(class_samples) < 2:
        raise ValueError("Кожному класу потрібно щонайменше два навчальні зображення.")
    order = rng.permutation(len(class_samples))
    validation_count = max(1, round(len(class_samples) * validation_fraction))
    train, validation, test = [], [], []
    if dataset == "AwA2" and awa2_closed_set:
        if len(class_samples) < 3:
            raise ValueError(
                "Кожному класу AwA2 потрібно щонайменше три зображення "
                "для train, validation і test."
            )
        test_count = max(1, round(len(class_samples) * 0.2))
        if validation_count + test_count >= len(class_samples):
            raise ValueError(
                "Недостатньо зображень AwA2 для непорожніх train, validation і test."
            )
        validation.extend(class_samples[i] for i in order[:validation_count])
        test.extend(
            class_samples[i]
            for i in order[validation_count : validation_count + test_count]
        )
        train.extend(class_samples[i] for i in order[validation_count + test_count :])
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


def make_splits(
    dataset: str,
    samples: list[Sample],
    classes: list[str],
    metadata: dict[str, Any],
    validation_fraction: float,
    seed: int,
    awa2_closed_set: bool = False,
) -> tuple[dict[str, list[Sample]], list[str]]:
    """Сформувати розбиття датасету з урахуванням офіційних розбиттів."""
    if awa2_closed_set and dataset != "AwA2":
        raise ValueError("awa2_closed_set можна використовувати лише з набором AwA2.")
    rng = np.random.default_rng(seed)
    train_candidates, test = [], []
    if dataset == "AwA2":
        train_ids = {classes.index(name) for name in metadata["train_classes"]}
        train_candidates = [sample for sample in samples if sample.class_id in train_ids]
        if not awa2_closed_set:
            test_ids = {classes.index(name) for name in metadata["test_classes"]}
            test = [sample for sample in samples if sample.class_id in test_ids]
        classifier_classes = metadata["train_classes"]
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
    for class_samples in by_class.values():
        class_train, class_validation, class_test = _split_class_samples(
            class_samples,
            dataset,
            validation_fraction,
            rng,
            awa2_closed_set,
        )
        train.extend(class_train)
        validation.extend(class_validation)
        test.extend(class_test)
    if not train or not validation or not test:
        raise ValueError("Розбиття повинне містити train, validation і test.")
    return {"train": train, "val": validation, "test": test}, classifier_classes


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