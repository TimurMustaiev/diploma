import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from sklearn.metrics import ConfusionMatrixDisplay

from err_matrix import (
    build_confusion_matrix,
    normalize_subset,
    select_most_confused_classes,
)


class LogitsModel(nn.Module):
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images


class ConfusionMatrixTests(unittest.TestCase):
    def test_select_most_confused_classes_uses_off_diagonal_errors(self) -> None:
        matrix = torch.tensor(
            [
                [8, 2, 0, 0],
                [3, 7, 1, 0],
                [0, 4, 6, 1],
                [0, 0, 2, 8],
            ]
        ).numpy()

        indices, names = select_most_confused_classes(
            matrix,
            ["bird", "cat", "dog", "fox"],
            top_classes=2,
        )

        self.assertEqual(indices, [1, 2])
        self.assertEqual(names, ["cat", "dog"])

    def test_normalize_subset_normalizes_each_true_class_row(self) -> None:
        normalized = normalize_subset(
            torch.tensor([[2, 1], [0, 3]]).numpy()
        )

        self.assertEqual(normalized.tolist(), [[2 / 3, 1 / 3], [0.0, 1.0]])

    def test_build_confusion_matrix_saves_plot_for_test_predictions(self) -> None:
        classes = ["cat", "dog"]
        test_loader = [
            {
                "image": torch.tensor([[0.0, 1.0], [2.0, 0.0]]),
                "target": torch.tensor([0, 1]),
            }
        ]
        classifier = SimpleNamespace(
            dataset="AwA2",
            model_name="resnet18",
            config={
                "classifier_classes": classes,
                "validation_fraction": 0.15,
                "seed": 42,
            },
            model=LogitsModel(),
            device=torch.device("cpu"),
            transform=None,
            _loader=lambda *_args: test_loader,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "matrix.png"
            with (
                patch(
                    "err_matrix.Classifier.load_configuration",
                    return_value=classifier,
                ),
                patch(
                    "err_matrix.read_awa2",
                    return_value=([], classes, {}),
                ),
                patch(
                    "err_matrix.make_splits",
                    return_value=({"test": []}, classes),
                ),
                patch(
                    "err_matrix.ConfusionMatrixDisplay",
                    wraps=ConfusionMatrixDisplay,
                ) as display_class,
            ):
                saved_path = build_confusion_matrix(
                    Path(temporary_directory) / "model_config.json",
                    output_path,
                )

            self.assertEqual(saved_path, output_path)
            self.assertGreater(output_path.stat().st_size, 0)
            self.assertEqual(
                display_class.call_args.kwargs["confusion_matrix"].tolist(),
                [[0, 1], [1, 0]],
            )

    def test_build_confusion_matrix_subsets_and_normalizes_cub(self) -> None:
        classes = ["bird-a", "bird-b", "bird-c", "bird-d"]
        test_loader = [
            {
                "image": torch.tensor(
                    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                ),
                "target": torch.tensor([0, 1, 2, 3]),
            }
        ]
        classifier = SimpleNamespace(
            dataset="CUB_200_2011",
            model_name="resnet18",
            config={
                "classifier_classes": classes,
                "validation_fraction": 0.15,
                "seed": 42,
            },
            model=LogitsModel(),
            device=torch.device("cpu"),
            transform=None,
            _loader=lambda *_args: test_loader,
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / "matrix.png"
            with (
                patch(
                    "err_matrix.Classifier.load_configuration",
                    return_value=classifier,
                ),
                patch(
                    "err_matrix.read_cub",
                    return_value=([], classes, {}),
                ),
                patch(
                    "err_matrix.make_splits",
                    return_value=({"test": []}, classes),
                ),
                patch(
                    "err_matrix.ConfusionMatrixDisplay",
                    wraps=ConfusionMatrixDisplay,
                ) as display_class,
            ):
                saved_path = build_confusion_matrix(
                    Path(temporary_directory) / "model_config.json",
                    output_path,
                    top_classes=2,
                )

            self.assertEqual(saved_path, output_path)
            self.assertEqual(len(display_class.call_args.kwargs["display_labels"]), 2)
            normalized_matrix = display_class.call_args.kwargs["confusion_matrix"]
            self.assertTrue(
                (normalized_matrix.sum(axis=1) == 1.0).all()
            )


if __name__ == "__main__":
    unittest.main()
