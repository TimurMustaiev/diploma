import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.io import savemat
from torch import nn

import learning


class _LinearClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)
        with torch.no_grad():
            self.fc.weight.copy_(
                torch.tensor(
                    [
                        [-1.0, 0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0, 0.0],
                    ]
                )
            )
            self.fc.bias.zero_()


class FitExplainerTests(unittest.TestCase):
    def test_fit_explainer_uses_integrated_selection_without_compression(self) -> None:
        features = np.asarray(
            [
                [-2.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1, 1])
        semantics = np.asarray(
            [[0.0, 1.0], [0.25, 0.75], [0.75, 0.25], [1.0, 0.0]],
            dtype=np.float32,
        )

        class FakeClassifier:
            def __init__(self) -> None:
                self.config = {"classifier_classes": ["cat", "dog"]}
                self.device = torch.device("cpu")
                self.model: nn.Module | None = _LinearClassifier()

            @classmethod
            def load_configuration(cls, _config_path: Path) -> "FakeClassifier":
                return cls()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "models" / "resnet18" / "AwA2"
            output_dir.mkdir(parents=True)
            (output_dir / "model_config.json").write_text("{}", encoding="utf-8")
            (output_dir / "best_model.pt").write_bytes(b"checkpoint")
            np.savez(
                output_dir / "transition.npz",
                transition_matrix=np.asarray(
                    [[1.0, -1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
                ),
            )
            for split in ("train", "val", "test"):
                np.savez_compressed(
                    output_dir / f"latent_{split}.npz",
                    latent_vectors=features,
                )
                np.save(output_dir / f"class_labels_{split}.npy", labels)
                np.save(output_dir / f"semantic_targets_{split}.npy", semantics)
                np.save(output_dir / f"sample_ids_{split}.npy", np.asarray([f"{split}_0"]))

            selector_calls: list[tuple[int, int, int]] = []
            original_selector_fit = learning.AttributeSelector.select
            discretized_feature_counts: list[int] = []
            original_discretizer_fit = learning.Discretizer.fit

            def record_selector_fit(
                selector: learning.AttributeSelector,
                attributes: np.ndarray,
                selection_labels: np.ndarray,
                reconstructed_runs: np.ndarray,
                **kwargs: object,
            ) -> object:
                validation_data = kwargs["validation_data"]
                result = original_selector_fit(
                    selector,
                    attributes,
                    selection_labels,
                    reconstructed_runs,
                    **kwargs,
                )
                selector_calls.append(
                    (
                        reconstructed_runs.shape[0],
                        np.asarray(validation_data[2]).shape[0],
                        len(result.S_K),
                    )
                )
                return result

            def record_discretizer_features(
                discretizer: learning.Discretizer,
                values: np.ndarray,
                y_train: np.ndarray | None = None,
                *,
                output_dir: str | Path | None = None,
            ) -> learning.Discretizer:
                discretized_feature_counts.append(np.asarray(values).shape[1])
                return original_discretizer_fit(
                    discretizer,
                    values,
                    y_train,
                    output_dir=output_dir,
                )

            output = StringIO()
            with (
                patch("learning.Classifier", FakeClassifier),
                patch("learning.MODEL_CONFIGS_DIR", root / "models"),
                patch.object(
                    learning.AttributeSelector,
                    "fit",
                    new=record_selector_fit,
                ),
                patch.object(
                    learning.Discretizer,
                    "fit",
                    new=record_discretizer_features,
                ),
                patch.object(
                    learning.RuleCompressor,
                    "compress",
                    side_effect=AssertionError("Rule compression must be skipped."),
                ),
                redirect_stdout(output),
            ):
                learning.fit_explainer_with_integrated_selection_without_compression(
                    dataset="AwA2",
                    model_name="resnet18",
                    k=1,
                )

            self.assertEqual(
                selector_calls,
                [
                    (
                        learning.TRANSITION_BOOTSTRAP_RUNS,
                        learning.TRANSITION_BOOTSTRAP_RUNS,
                        1,
                    )
                ],
            )
            self.assertEqual(discretized_feature_counts, [1])
            self.assertIn("Кількість відібраних атрибутів: 1", output.getvalue())
            self.assertIn("Кількість правил:", output.getvalue())
            self.assertIn("Середня кількість умов у правилі:", output.getvalue())
            self.assertIn("Покриття на test:", output.getvalue())
            self.assertIn(
                "Fidelity правил до прогнозів моделі ŷ на test:",
                output.getvalue(),
            )
            self.assertIn("Точність класифікатора на test: 1.0000", output.getvalue())
            self.assertIn(
                "Похибка реконструкції семантичних атрибутів на test (MAE): 1.1250",
                output.getvalue(),
            )
            self.assertFalse((output_dir / "rules.json").exists())
            self.assertFalse((output_dir / "experiment_results.json").exists())
            mapper_results = json.loads(
                (output_dir / "semantic_mapper_results.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertIn("MAE_sem_test", mapper_results)
            self.assertIn("PCC_mean_test", mapper_results)
            self.assertIn("RMSE_test", mapper_results)

    def test_fit_explainer_selects_top_k_by_mutual_information_without_compression(
        self,
    ) -> None:
        features = np.asarray(
            [
                [-2.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1, 1])
        semantics = np.asarray(
            [[0.0, 1.0], [0.25, 0.75], [0.75, 0.25], [1.0, 0.0]],
            dtype=np.float32,
        )

        class FakeClassifier:
            def __init__(self) -> None:
                self.config = {"classifier_classes": ["cat", "dog"]}
                self.device = torch.device("cpu")
                self.model: nn.Module | None = _LinearClassifier()

            @classmethod
            def load_configuration(cls, _config_path: Path) -> "FakeClassifier":
                return cls()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "models" / "resnet18" / "AwA2"
            output_dir.mkdir(parents=True)
            (output_dir / "model_config.json").write_text("{}", encoding="utf-8")
            (output_dir / "best_model.pt").write_bytes(b"checkpoint")
            np.savez(
                output_dir / "transition.npz",
                transition_matrix=np.asarray(
                    [[1.0, -1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
                ),
            )
            for split in ("train", "val", "test"):
                np.savez_compressed(
                    output_dir / f"latent_{split}.npz",
                    latent_vectors=features,
                )
                np.save(output_dir / f"class_labels_{split}.npy", labels)
                np.save(output_dir / f"semantic_targets_{split}.npy", semantics)
                np.save(output_dir / f"sample_ids_{split}.npy", np.asarray([f"{split}_0"]))

            discretized_features: list[np.ndarray] = []
            original_discretizer_fit = learning.Discretizer.fit

            def record_discretizer_features(
                discretizer: learning.Discretizer,
                values: np.ndarray,
                y_train: np.ndarray | None = None,
                *,
                output_dir: str | Path | None = None,
            ) -> learning.Discretizer:
                discretized_features.append(np.asarray(values).copy())
                return original_discretizer_fit(
                    discretizer,
                    values,
                    y_train,
                    output_dir=output_dir,
                )

            output = StringIO()
            with (
                patch("learning.Classifier", FakeClassifier),
                patch("learning.MODEL_CONFIGS_DIR", root / "models"),
                patch(
                    "learning.mutual_info_classif",
                    return_value=np.asarray([0.1, 0.9]),
                ) as mutual_information,
                patch.object(
                    learning.Discretizer,
                    "fit",
                    new=record_discretizer_features,
                ),
                patch.object(
                    learning.AttributeSelector,
                    "fit",
                    side_effect=AssertionError(
                        "The multi-criteria selector must be skipped."
                    ),
                ),
                patch.object(
                    learning.RuleCompressor,
                    "compress",
                    side_effect=AssertionError("Rule compression must be skipped."),
                ),
                redirect_stdout(output),
            ):
                learning.fit_explainer_with_mutual_information_without_compression(
                    dataset="AwA2",
                    model_name="resnet18",
                    k=1,
                )

            mutual_information.assert_called_once()
            np.testing.assert_array_equal(
                mutual_information.call_args.args[0],
                semantics,
            )
            np.testing.assert_array_equal(
                mutual_information.call_args.args[1],
                labels,
            )
            self.assertEqual(len(discretized_features), 1)
            self.assertEqual(discretized_features[0].shape[1], 1)
            np.testing.assert_allclose(
                discretized_features[0][:, 0],
                -features[:, 0],
            )
            self.assertIn("Кількість відібраних атрибутів: 1", output.getvalue())
            self.assertIn("Кількість правил: 3", output.getvalue())
            self.assertIn("Покриття на test: 1.0000", output.getvalue())
            self.assertIn(
                "Fidelity правил до прогнозів моделі ŷ на test: 1.0000",
                output.getvalue(),
            )
            self.assertIn("Точність класифікатора на test: 1.0000", output.getvalue())
            self.assertIn(
                "Похибка реконструкції семантичних атрибутів на test (MAE): 1.1250",
                output.getvalue(),
            )
            self.assertFalse((output_dir / "rules.json").exists())
            self.assertFalse((output_dir / "experiment_results.json").exists())

    def test_fit_explainer_without_selection_or_compression_uses_all_attributes(
        self,
    ) -> None:
        features = np.asarray(
            [
                [-2.0, 0.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [2.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        labels = np.asarray([0, 0, 1, 1])
        semantics = np.asarray(
            [[0.0, 1.0], [0.25, 0.75], [0.75, 0.25], [1.0, 0.0]],
            dtype=np.float32,
        )

        class FakeClassifier:
            def __init__(self) -> None:
                self.config = {"classifier_classes": ["cat", "dog"]}
                self.device = torch.device("cpu")
                self.model: nn.Module | None = _LinearClassifier()

            @classmethod
            def load_configuration(cls, _config_path: Path) -> "FakeClassifier":
                return cls()

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            output_dir = root / "models" / "resnet18" / "AwA2"
            output_dir.mkdir(parents=True)
            (output_dir / "model_config.json").write_text("{}", encoding="utf-8")
            (output_dir / "best_model.pt").write_bytes(b"checkpoint")
            np.savez(
                output_dir / "transition.npz",
                transition_matrix=np.asarray(
                    [[1.0, -1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
                ),
            )
            for split in ("train", "val", "test"):
                np.savez_compressed(
                    output_dir / f"latent_{split}.npz",
                    latent_vectors=features,
                )
                np.save(output_dir / f"class_labels_{split}.npy", labels)
                np.save(output_dir / f"semantic_targets_{split}.npy", semantics)
                np.save(output_dir / f"sample_ids_{split}.npy", np.asarray([f"{split}_0"]))

            discretized_feature_counts: list[int] = []
            original_discretizer_fit = learning.Discretizer.fit

            def record_discretizer_features(
                discretizer: learning.Discretizer,
                values: np.ndarray,
                y_train: np.ndarray | None = None,
                *,
                output_dir: str | Path | None = None,
            ) -> learning.Discretizer:
                discretized_feature_counts.append(np.asarray(values).shape[1])
                return original_discretizer_fit(
                    discretizer,
                    values,
                    y_train,
                    output_dir=output_dir,
                )

            output = StringIO()
            with (
                patch("learning.Classifier", FakeClassifier),
                patch("learning.MODEL_CONFIGS_DIR", root / "models"),
                patch.object(
                    learning.Discretizer,
                    "fit",
                    new=record_discretizer_features,
                ),
                patch.object(
                    learning.AttributeSelector,
                    "fit",
                    side_effect=AssertionError("Attribute selection must be skipped."),
                ),
                patch.object(
                    learning.RuleCompressor,
                    "compress",
                    side_effect=AssertionError("Rule compression must be skipped."),
                ),
                redirect_stdout(output),
            ):
                learning.fit_explainer_without_selection_and_compression(
                    dataset="AwA2",
                    model_name="resnet18",
                )

            self.assertEqual(discretized_feature_counts, [semantics.shape[1]])
            self.assertIn("Кількість правил: 2", output.getvalue())
            self.assertIn("Середня кількість умов у правилі:", output.getvalue())
            self.assertIn("Покриття на test: 1.0000", output.getvalue())
            self.assertIn(
                "Fidelity правил до прогнозів моделі ŷ на test: 1.0000",
                output.getvalue(),
            )
            self.assertIn("Точність класифікатора на test: 1.0000", output.getvalue())
            self.assertIn(
                "Похибка реконструкції семантичних атрибутів на test (MAE): 1.1250",
                output.getvalue(),
            )
            self.assertFalse((output_dir / "rules.json").exists())
            self.assertFalse((output_dir / "experiment_results.json").exists())

    def test_fit_explainer_supports_each_dataset_and_resnet_model(self) -> None:
        random = np.random.default_rng(7)
        train_labels = np.tile([0, 1], 40)
        validation_labels = np.tile([0, 1], 20)

        def make_latents(labels: np.ndarray) -> np.ndarray:
            features = random.normal(0.0, 0.05, (labels.size, 4))
            features[:, 0] += labels * 2 - 1
            return features.astype(np.float32)

        train_features = make_latents(train_labels)
        validation_features = make_latents(validation_labels)
        train_semantics = np.column_stack((train_labels, 1 - train_labels)).astype(
            np.float32
        )
        validation_semantics = np.column_stack(
            (validation_labels, 1 - validation_labels)
        ).astype(np.float32)

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            recorded_run_counts: list[tuple[int, int]] = []
            original_selector_fit = learning.AttributeSelector.select

            class FakeClassifier:
                train_calls = 0
                load_calls = 0

                def __init__(self, dataset: str, model_name: str) -> None:
                    self.dataset = dataset
                    self.model_name = model_name
                    self.config = {"classifier_classes": ["cat", "dog"]}
                    self.device = torch.device("cpu")
                    self.model: nn.Module | None = None
                    self.output_dir = root / "models" / model_name / dataset

                @classmethod
                def load_configuration(cls, config_path: Path) -> "FakeClassifier":
                    classifier = cls("unused", "unused")
                    classifier.output_dir = config_path.parent
                    classifier.model = _LinearClassifier()
                    cls.load_calls += 1
                    return classifier

                def train_model(self, **_kwargs: object) -> Path:
                    type(self).train_calls += 1
                    self.output_dir.mkdir(parents=True, exist_ok=True)
                    self.model = _LinearClassifier()
                    (self.output_dir / "best_model.pt").write_bytes(b"checkpoint")
                    config_path = self.output_dir / "model_config.json"
                    config_path.write_text("{}", encoding="utf-8")
                    for split, features, labels, semantics in (
                        ("train", train_features, train_labels, train_semantics),
                        (
                            "val",
                            validation_features,
                            validation_labels,
                            validation_semantics,
                        ),
                        (
                            "test",
                            validation_features,
                            validation_labels,
                            validation_semantics,
                        ),
                    ):
                        np.savez_compressed(
                            self.output_dir / f"latent_{split}.npz",
                            latent_vectors=features,
                        )
                        np.save(self.output_dir / f"class_labels_{split}.npy", labels)
                        np.save(
                            self.output_dir / f"semantic_targets_{split}.npy",
                            semantics,
                        )
                        np.save(
                            self.output_dir / f"sample_ids_{split}.npy",
                            np.asarray([f"{split}_0"]),
                        )
                    return config_path

            def record_reconstructed_runs(
                selector: learning.AttributeSelector,
                attributes: np.ndarray,
                labels: np.ndarray,
                reconstructed_runs: np.ndarray,
                **kwargs: object,
            ) -> object:
                validation_data = kwargs["validation_data"]
                recorded_run_counts.append(
                    (
                        reconstructed_runs.shape[0],
                        np.asarray(validation_data[2]).shape[0],
                    )
                )
                return original_selector_fit(
                    selector,
                    attributes,
                    labels,
                    reconstructed_runs,
                    **kwargs,
                )

            for dataset, model_name in (
                ("AwA2", "resnet18"),
                ("AwA2", "resnet50"),
                ("CUB_200_2011", "resnet18"),
                ("CUB_200_2011", "resnet50"),
                ("SUN_Attribute", "resnet18"),
                ("SUN_Attribute", "resnet50"),
            ):
                with self.subTest(dataset=dataset, model_name=model_name):
                    dataset_dir = root / "datasets" / dataset
                    dataset_dir.mkdir(parents=True, exist_ok=True)
                    if dataset == "AwA2":
                        (dataset_dir / "predicates.txt").write_text(
                            "attribute_a\nattribute_b\n",
                            encoding="utf-8",
                        )
                    elif dataset == "CUB_200_2011":
                        (dataset_dir / "attributes.txt").write_text(
                            "1 attribute_a\n2 attribute_b\n",
                            encoding="utf-8",
                        )
                    else:
                        savemat(
                            dataset_dir / "attributes.mat",
                            {"attributes": np.array([["attribute_a"], ["attribute_b"]])},
                        )

                    with (
                        patch("learning.Classifier", FakeClassifier),
                        patch("learning.DATASETS_DIR", root / "datasets"),
                        patch("learning.MODEL_CONFIGS_DIR", root / "models"),
                        patch.object(
                            learning.AttributeSelector,
                            "fit",
                            new=record_reconstructed_runs,
                        ),
                    ):
                        rules_path = learning.fit_explainer(
                            dataset_name=dataset,
                            model_name=model_name,
                            f_min=0.85,
                            c_min=0.65,
                            k=2,
                            batch_size=16,
                        )
                    self.assertEqual(
                        recorded_run_counts[-1],
                        (learning.TRANSITION_BOOTSTRAP_RUNS,) * 2,
                    )

                    output_dir = root / "models" / model_name / dataset
                    self.assertEqual(rules_path, output_dir / "rules.json")
                    self.assertTrue(rules_path.is_file())
                    self.assertTrue((output_dir / "best_model.pt").is_file())
                    self.assertTrue((output_dir / "transition.npz").is_file())
                    self.assertTrue((output_dir / "selection.json").is_file())
                    self.assertTrue((output_dir / "thresholds.json").is_file())
                    self.assertTrue((output_dir / "attribute_registry.json").is_file())
                    with rules_path.open(encoding="utf-8") as file:
                        rules = json.load(file)["rules"]
                    with (output_dir / "rule_metrics.json").open(
                        encoding="utf-8"
                    ) as file:
                        rule_metrics = json.load(file)
                    self.assertEqual(rule_metrics["evaluation_split"], "validation")
                    self.assertEqual(
                        rule_metrics["ranking"],
                        [
                            "consistency_desc",
                            "coverage_desc",
                            "rule_index_asc",
                        ],
                    )
                    self.assertEqual(
                        len(rule_metrics["rules"]),
                        len(rules),
                    )
                    self.assertEqual(
                        [entry["rank"] for entry in rule_metrics["rules"]],
                        list(range(1, len(rules) + 1)),
                    )

            reused_output_dir = root / "models" / "resnet50" / "SUN_Attribute"
            original_mapper_fit = learning.SemanticMapper.fit

            def reject_cached_transition_fit(
                mapper: learning.SemanticMapper,
                A_train: np.ndarray,
                B_train: np.ndarray,
                A_validation: np.ndarray,
                B_validation: np.ndarray,
                alpha_candidates: np.ndarray,
                *,
                output_dir: Path,
            ) -> learning.SemanticMapper:
                if output_dir == reused_output_dir:
                    raise AssertionError("Cached transition matrix should be loaded.")
                return original_mapper_fit(
                    mapper,
                    A_train,
                    B_train,
                    A_validation,
                    B_validation,
                    alpha_candidates,
                    output_dir=output_dir,
                )

            train_calls_before_reuse = FakeClassifier.train_calls
            load_calls_before_reuse = FakeClassifier.load_calls
            with (
                patch("learning.Classifier", FakeClassifier),
                patch("learning.DATASETS_DIR", root / "datasets"),
                patch("learning.MODEL_CONFIGS_DIR", root / "models"),
                patch.object(
                    learning.SemanticMapper,
                    "fit",
                    new=reject_cached_transition_fit,
                ),
            ):
                learning.fit_explainer(
                    dataset_name="SUN_Attribute",
                    model_name="resnet50",
                    f_min=0.85,
                    c_min=0.65,
                    k=2,
                )

            self.assertEqual(FakeClassifier.train_calls, train_calls_before_reuse)
            self.assertEqual(FakeClassifier.load_calls, load_calls_before_reuse + 1)

    def test_fit_explainer_rejects_unsupported_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "dataset має бути"):
            learning.fit_explainer(
                dataset_name="unknown",
                model_name="resnet18",
                f_min=0.95,
                c_min=0.95,
            )
        with self.assertRaisesRegex(ValueError, "model_name має бути"):
            learning.fit_explainer(
                dataset_name="AwA2",
                model_name="vgg16",
                f_min=0.95,
                c_min=0.95,
            )


if __name__ == "__main__":
    unittest.main()
