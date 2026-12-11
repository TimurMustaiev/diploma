import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from scripts.classifier import Classifier


class FixedLogitsModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(
            torch.tensor([[2.0, 0.0], [0.2, 0.3], [1.0, 0.0]]),
            requires_grad=False,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits[images[:, 0].long()]


class ClassifierTrainingTests(unittest.TestCase):
    def test_evaluate_returns_sample_mean_loss_for_uneven_batches(self) -> None:
        classifier = Classifier()
        classifier.model = FixedLogitsModel()
        batches = [
            {
                "image": torch.tensor([[0.0]]),
                "target": torch.tensor([0]),
            },
            {
                "image": torch.tensor([[1.0], [2.0]]),
                "target": torch.tensor([1, 1]),
            },
        ]

        metrics = classifier._evaluate(batches)  # type: ignore[arg-type]
        all_logits = classifier.model(torch.tensor([[0.0], [1.0], [2.0]]))
        expected_loss = nn.functional.cross_entropy(
            all_logits, torch.tensor([0, 1, 1])
        ).item()

        self.assertAlmostEqual(metrics["loss"], expected_loss)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)

    def test_training_saves_loss_from_best_accuracy_epoch(self) -> None:
        classifier = Classifier()
        model = nn.Module()
        model.fc = nn.Linear(1, 1)
        splits = {"train": [], "val": [], "test": []}
        metrics = [
            {"accuracy": 0.7, "loss": 0.23},
            {"accuracy": 0.9, "loss": 0.51},
            {"accuracy": 0.4, "loss": 0.8},
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            with (
                patch(
                    "scripts.classifier.read_awa2",
                    return_value=([], ["class"], {}),
                ),
                patch(
                    "scripts.classifier.make_splits",
                    return_value=(splits, ["class"]),
                ),
                patch.object(classifier, "_loader", return_value=object()),
                patch.object(classifier, "_build_model", return_value=model),
                patch.object(classifier, "_train_epoch"),
                patch.object(classifier, "_evaluate", side_effect=metrics),
                patch.object(classifier, "_save_latents"),
            ):
                classifier.train_model(output_dir, epochs=2, pretrained=False)

            config = json.loads(
                (output_dir / "model_config.json").read_text(encoding="utf-8")
            )

        self.assertEqual(config["best_epoch"], 2)
        self.assertEqual(config["best_validation_loss"], 0.51)
        self.assertEqual(config["test_accuracy"], 0.4)
        self.assertEqual(config["test_loss"], 0.8)


if __name__ == "__main__":
    unittest.main()
