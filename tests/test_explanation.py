import json
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image

from helpers import load_research_results
from scripts.explanation import _load_assets, choose_active_rule, get_explanation


class ExplanationTests(unittest.TestCase):
    def test_saved_attribute_order_remains_stable_across_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory) / "model" / "experiment"
            experiment_dir.mkdir(parents=True)
            (experiment_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "rating": [
                            {"attribute_index": 4, "name": "black", "score": 0.9},
                            {"attribute_index": 1, "name": "brown", "score": 0.8},
                        ],
                        "S_K": [4, 1],
                    }
                ),
                encoding="utf-8",
            )
            (experiment_dir / "thresholds.json").write_text(
                json.dumps({"thresholds": [[0.5], [0.25]]}),
                encoding="utf-8",
            )
            (experiment_dir / "rules.json").write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "conditions": [
                                    {
                                        "feature_index": 0,
                                        "attribute_index": 1,
                                        "attribute_name": "brown",
                                        "category": "high",
                                    }
                                ],
                                "decision": "fox",
                                "fidelity": 0.9,
                                "coverage": 0.4,
                                "priority": 0.8,
                            }
                        ],
                        "selected_indices": [1, 4],
                    }
                ),
                encoding="utf-8",
            )
            np.savez(
                experiment_dir.parent / "transition.npz",
                transition_matrix=np.asarray(
                    [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                ),
            )

            classifier = Mock()
            classifier.model = torch.nn.Sequential()
            classifier.model.add_module("fc", torch.nn.Linear(2, 2))
            classifier.config = {"classifier_classes": ["fox", "wolf"]}
            classifier.extract_features.return_value = torch.tensor([[0.2, 0.8]])

            self.addCleanup(_load_assets.cache_clear)
            _load_assets.cache_clear()
            with patch(
                "scripts.explanation.Classifier.load_configuration",
                return_value=classifier,
            ):
                assets = _load_assets(str(experiment_dir.resolve()))

        np.testing.assert_array_equal(assets.selected_indices, [1, 4])
        self.assertEqual(assets.attribute_names, ("brown", "black"))
        np.testing.assert_array_equal(assets.thresholds[0], [0.25])
        np.testing.assert_array_equal(assets.thresholds[1], [0.5])

    def test_known_rule_is_activated_through_explanation_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory) / "model" / "experiment"
            experiment_dir.mkdir(parents=True)
            (experiment_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "rating": [
                            {"attribute_index": 0, "name": "black", "score": 0.9}
                        ],
                        "S_K": [0],
                    }
                ),
                encoding="utf-8",
            )
            (experiment_dir / "thresholds.json").write_text(
                json.dumps({"thresholds": [[0.5, 0.7]]}),
                encoding="utf-8",
            )
            (experiment_dir / "rules.json").write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "conditions": [
                                    {
                                        "feature_index": 0,
                                        "category": "high",
                                    }
                                ],
                                "decision": "fox",
                                "fidelity": 0.95,
                                "coverage": 0.6,
                                "priority": 0.9,
                            }
                        ],
                        "selected_indices": [0],
                    }
                ),
                encoding="utf-8",
            )
            np.savez(
                experiment_dir.parent / "transition.npz",
                transition_matrix=np.asarray([[1.0]]),
            )

            classifier = Mock()
            classifier.model = torch.nn.Sequential()
            classifier.model.add_module("fc", torch.nn.Linear(1, 2))
            classifier.config = {"classifier_classes": ["fox", "wolf"]}
            classifier.extract_features.return_value = torch.tensor([[0.8]])

            image_buffer = BytesIO()
            Image.new("RGB", (1, 1)).save(image_buffer, format="PNG")

            self.addCleanup(_load_assets.cache_clear)
            _load_assets.cache_clear()
            with patch(
                "scripts.explanation.Classifier.load_configuration",
                return_value=classifier,
            ):
                result = get_explanation(image_buffer.getvalue(), experiment_dir)

        self.assertEqual(result["rule"]["decision"], "fox")
        self.assertEqual(result["rule"]["conditions"][0]["attribute"], "black")
        self.assertEqual(result["rule"]["conditions"][0]["category"], "високий")
        self.assertIsNone(result["abstention_reason"])

    def test_absence_of_rules_returns_abstention_through_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory) / "model" / "experiment"
            experiment_dir.mkdir(parents=True)
            (experiment_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "rating": [
                            {"attribute_index": 0, "name": "black", "score": 0.9}
                        ],
                        "S_K": [0],
                    }
                ),
                encoding="utf-8",
            )
            (experiment_dir / "thresholds.json").write_text(
                json.dumps({"thresholds": [[0.5]]}),
                encoding="utf-8",
            )
            (experiment_dir / "rules.json").write_text(
                json.dumps({"rules": [], "selected_indices": [0]}),
                encoding="utf-8",
            )
            np.savez(
                experiment_dir.parent / "transition.npz",
                transition_matrix=np.asarray([[1.0]]),
            )

            classifier = Mock()
            classifier.model = torch.nn.Sequential()
            classifier.model.add_module("fc", torch.nn.Linear(1, 2))
            classifier.config = {"classifier_classes": ["fox", "wolf"]}
            classifier.extract_features.return_value = torch.tensor([[0.8]])

            image_buffer = BytesIO()
            Image.new("RGB", (1, 1)).save(image_buffer, format="PNG")

            self.addCleanup(_load_assets.cache_clear)
            _load_assets.cache_clear()
            with patch(
                "scripts.explanation.Classifier.load_configuration",
                return_value=classifier,
            ):
                result = get_explanation(image_buffer.getvalue(), experiment_dir)

        self.assertIsNone(result["rule"])
        self.assertIn("Жодне правило", result["abstention_reason"])

    def test_load_assets_uses_saved_rule_metrics_without_validation_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            experiment_dir = Path(temporary_directory) / "model" / "experiment"
            experiment_dir.mkdir(parents=True)
            (experiment_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "rating": [
                            {"attribute_index": 0, "name": "black", "score": 0.9}
                        ],
                        "S_K": [0],
                    }
                ),
                encoding="utf-8",
            )
            (experiment_dir / "thresholds.json").write_text(
                json.dumps({"thresholds": [[]]}),
                encoding="utf-8",
            )
            (experiment_dir / "rules.json").write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "conditions": [],
                                "decision": "fox",
                                "fidelity": 0.83,
                                "coverage": 0.42,
                                "priority": 0.7,
                            }
                        ],
                        "selected_indices": [0],
                    }
                ),
                encoding="utf-8",
            )
            np.savez(
                experiment_dir.parent / "transition.npz",
                transition_matrix=np.asarray([[1.0]]),
            )

            classifier = Mock()
            classifier.model = torch.nn.Sequential()
            classifier.model.add_module("fc", torch.nn.Linear(1, 2))
            classifier.config = {"classifier_classes": ["fox", "wolf"]}
            classifier.extract_features.return_value = torch.tensor([[0.4]])

            self.addCleanup(_load_assets.cache_clear)
            _load_assets.cache_clear()
            with patch(
                "scripts.explanation.Classifier.load_configuration",
                return_value=classifier,
            ):
                assets = _load_assets(str(experiment_dir.resolve()))

                image_buffer = BytesIO()
                Image.new("RGB", (1, 1)).save(image_buffer, format="PNG")
                result = get_explanation(
                    image_buffer.getvalue(),
                    experiment_dir,
                )

        self.assertEqual(result["rule"]["coverage"], 0.42)
        self.assertEqual(result["rule"]["consistency"], 0.83)

    def test_research_rules_use_selected_attribute_names(self) -> None:
        experiment = type("Experiment", (), {})()
        experiment.parameters = {"epochs": 1, "learning_rate": 0.01, "K": 2}
        experiment.selected_attributes = {
            "rating": [
                {"attribute_index": 4, "name": "black", "score": 0.9},
                {"attribute_index": 1, "name": "brown", "score": 0.8},
            ],
            "components": {
                "reconstruction_quality": [0.1, 0.2, 0.3, 0.4, 0.5],
                "stability": [0.1, 0.2, 0.3, 0.4, 0.5],
                "discriminativeness": [0.1, 0.2, 0.3, 0.4, 0.5],
                "redundancy": [0.1, 0.2, 0.3, 0.4, 0.5],
            },
            "S_K": [4, 1],
        }
        experiment.rules = {
            "rules": [
                {"conditions": ((0, "low"), (1, "high")), "decision": "antelope"}
            ]
        }
        experiment.final_metrics = {"rule_before_compression_count": 1}

        research_data = load_research_results(experiment)

        self.assertEqual(
            research_data["rules"][0]["conditions"],
            [
                {"attribute": "black", "category": "низький"},
                {"attribute": "brown", "category": "високий"},
            ],
        )

    def test_no_active_rule_returns_abstention(self) -> None:
        selected, reason = choose_active_rule((), [])

        self.assertIsNone(selected)
        self.assertIn("Жодне правило", reason)

    def test_conflicting_rules_with_equal_saved_priority_abstain(self) -> None:
        rules = (
            {
                "conditions": ((0, "low"), (1, "mid")),
                "decision": "fox",
                "priority": 0.7,
            },
            {
                "conditions": ((0, "low"), (1, "high")),
                "decision": "wolf",
                "priority": 0.7,
            },
        )
        selected, reason = choose_active_rule(rules, [0, 1])

        self.assertIsNone(selected)
        self.assertIn("однаковим пріоритетом", reason)

    def test_lower_priority_conflict_does_not_override_highest_rule(self) -> None:
        rules = (
            {"conditions": ((0, "low"),), "decision": "fox", "priority": 0.9},
            {
                "conditions": ((0, "low"), (1, "high")),
                "decision": "wolf",
                "priority": 0.4,
            },
        )
        selected, reason = choose_active_rule(rules, [0, 1])

        self.assertEqual(selected, 0)
        self.assertIsNone(reason)

    def test_highest_saved_priority_wins_even_with_more_conditions(self) -> None:
        rules = (
            {"conditions": ((0, "low"),), "decision": "fox", "priority": 0.1},
            {
                "conditions": ((0, "low"), (1, "high"), (2, "mid")),
                "decision": "wolf",
                "priority": 0.9,
            },
        )
        selected, reason = choose_active_rule(rules, [0, 1])

        self.assertEqual(selected, 1)
        self.assertIsNone(reason)

    def test_same_decision_rules_choose_highest_saved_priority(self) -> None:
        rules = (
            {"conditions": ((0, "low"),), "decision": "fox", "priority": 0.2},
            {
                "conditions": ((1, "high"), (2, "mid")),
                "decision": "fox",
                "priority": 0.8,
            },
        )
        selected, reason = choose_active_rule(rules, [0, 1])

        self.assertEqual(selected, 1)
        self.assertIsNone(reason)

    def test_conflict_at_top_priority_abstains_even_with_lower_rule(self) -> None:
        rules = (
            {
                "conditions": ((0, "low"), (1, "high"), (2, "high")),
                "decision": "fox",
                "priority": 0.8,
            },
            {
                "conditions": ((0, "low"), (1, "high"), (3, "high")),
                "decision": "wolf",
                "priority": 0.8,
            },
            {"conditions": ((0, "low"),), "decision": "bear", "priority": 0.2},
        )
        selected, reason = choose_active_rule(rules, [0, 1, 2])

        self.assertIsNone(selected)
        self.assertIn("однаковим пріоритетом", reason)

    def test_non_tied_conflict_uses_highest_saved_priority(self) -> None:
        rules = (
            {"conditions": ((0, "low"),), "decision": "fox", "priority": 0.9},
            {
                "conditions": ((0, "low"), (1, "high"), (2, "mid")),
                "decision": "wolf",
                "priority": 0.1,
            },
        )
        selected, reason = choose_active_rule(rules, [0, 1])

        self.assertEqual(selected, 0)
        self.assertIsNone(reason)

    def test_missing_saved_priority_is_rejected(self) -> None:
        rules = ({"conditions": ((0, "low"),), "decision": "fox"},)

        with self.assertRaisesRegex(ValueError, "пріоритет"):
            choose_active_rule(rules, [0])


if __name__ == "__main__":
    unittest.main()
