from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from scripts.classifier import DATASETS_DIR, Classifier
from scripts.dataset import make_splits, read_awa2, read_cub, read_sun


DEFAULT_TOP_CONFUSED_CLASSES = 15


def select_most_confused_classes(
    matrix: np.ndarray,
    class_names: list[str],
    top_classes: int = DEFAULT_TOP_CONFUSED_CLASSES,
) -> tuple[list[int], list[str]]:
    """Вибрати класи з найбільшою сумою позадіагональних помилок."""
    if isinstance(top_classes, bool) or not isinstance(top_classes, int) or top_classes < 1:
        raise ValueError("top_classes має бути додатним цілим числом.")
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Розміри матриці помилок і списку класів не збігаються.")

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0)
    confusion_scores = off_diagonal.sum(axis=0) + off_diagonal.sum(axis=1)
    selected_indices = sorted(
        range(len(class_names)),
        key=lambda index: (-float(confusion_scores[index]), class_names[index]),
    )[:top_classes]
    selected_indices.sort()
    return selected_indices, [class_names[index] for index in selected_indices]


def normalize_subset(matrix: np.ndarray) -> np.ndarray:
    """Рядково нормувати підматрицю помилок для декількох класів."""
    normalized = matrix.astype(np.float64, copy=True)
    row_totals = normalized.sum(axis=1, keepdims=True)
    np.divide(
        normalized,
        row_totals,
        out=normalized,
        where=row_totals != 0,
    )
    return normalized


def build_confusion_matrix(
    config_path: Path,
    output_path: Path | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
    top_classes: int = DEFAULT_TOP_CONFUSED_CLASSES,
) -> Path:
    """Побудувати матрицю помилок моделі на тестовій вибірці."""
    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size < 1
        or isinstance(num_workers, bool)
        or not isinstance(num_workers, int)
        or num_workers < 0
        or isinstance(top_classes, bool)
        or not isinstance(top_classes, int)
        or top_classes < 1
    ):
        raise ValueError(
            "batch_size має бути додатнім цілим числом, "
            "num_workers — невід'ємним, а top_classes — додатним "
            "цілим числом."
        )

    config_path = Path(config_path)
    classifier = Classifier.load_configuration(config_path)
    readers = {"AwA2": read_awa2, "CUB_200_2011": read_cub, "SUN_Attribute": read_sun}
    samples, classes, metadata = readers[classifier.dataset](
        DATASETS_DIR / classifier.dataset
    )
    splits, classifier_classes = make_splits(
        classifier.dataset,
        samples,
        classes,
        metadata,
        classifier.config.get("validation_fraction", 0.15),
        classifier.config.get("seed", 42),
        split_file=DATASETS_DIR / "splits" / f"{classifier.dataset}.json",
    )
    if classifier_classes != classifier.config["classifier_classes"]:
        raise ValueError("Класи датасету не збігаються з конфігурацією класифікатора.")

    class_to_target = {
        classes.index(name): index for index, name in enumerate(classifier_classes)
    }
    test_loader = classifier._loader(
        splits["test"],
        classifier.transform,
        class_to_target,
        batch_size,
        False,
        num_workers,
    )
    if classifier.model is None:
        raise RuntimeError("Не вдалося завантажити модель класифікатора.")

    true_labels: list[int] = []
    predicted_labels: list[int] = []
    classifier.model.eval()
    with torch.inference_mode():
        for batch in test_loader:
            images = batch["image"].to(classifier.device)
            labels = batch["target"].to(classifier.device)
            predictions = classifier.model(images).argmax(dim=1)
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predictions.cpu().tolist())
    if not true_labels:
        raise ValueError("Тестова вибірка порожня; матрицю помилок не побудовано.")

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=list(range(len(classifier_classes))),
    )
    display_labels = classifier_classes
    normalized = classifier.dataset in {"CUB_200_2011", "SUN_Attribute"}
    if normalized:
        selected_indices, display_labels = select_most_confused_classes(
            matrix,
            classifier_classes,
            top_classes,
        )
        matrix = normalize_subset(matrix[np.ix_(selected_indices, selected_indices)])

    output_path = Path(output_path) if output_path else (
        config_path.parent / "confusion_matrix.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    class_count = len(display_labels)
    figure_size = min(24.0, max(10.0, class_count * 0.28))
    figure, axis = plt.subplots(figsize=(figure_size, figure_size))
    try:
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=display_labels,
        )
        display.plot(
            ax=axis,
            cmap="Blues",
            xticks_rotation="vertical",
            include_values=class_count <= 35,
            values_format=".2f" if normalized else "d",
        )
        axis.tick_params(axis="both", labelsize=max(4, 10 - class_count // 35))
        title = f"Матриця помилок: {classifier.dataset} / {classifier.model_name}"
        if normalized:
            title = f"Нормована матриця помилок: {classifier.dataset} / {classifier.model_name}"
        axis.set_title(title)
        figure.tight_layout()
        figure.savefig(output_path, dpi=200)
    finally:
        plt.close(figure)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Побудувати матрицю помилок моделі на тестовій вибірці."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Шлях до model_config.json обраної моделі.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Шлях до PNG-файлу (за замовчуванням — поруч із конфігурацією).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--top-classes",
        type=int,
        default=DEFAULT_TOP_CONFUSED_CLASSES,
        help="Кількість найбільш плутаних класів для CUB/SUN (за замовчуванням: 15).",
    )
    args = parser.parse_args()

    output_path = build_confusion_matrix(
        args.config,
        args.output,
        args.batch_size,
        args.num_workers,
        args.top_classes,
    )
    print(f"Матрицю помилок збережено: {output_path}")


if __name__ == "__main__":
    main()