import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.semantic_mapper import SemanticMapper


class SemanticMapperTests(unittest.TestCase):
    def test_lasso_skips_nonconvergent_alpha_and_uses_convergent_candidate(self) -> None:
        features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        targets = np.array([[1.0], [2.0], [3.0]])

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(
                SemanticMapper,
                "_fit_lasso",
                side_effect=[
                    (np.zeros((features.shape[1], targets.shape[1])), False),
                    (np.array([[1.0], [1.0]]), True),
                ],
            ):
                mapper = SemanticMapper(regression_type="lasso").fit(
                    features,
                    targets,
                    features,
                    targets,
                    np.array([0.1, 1.0]),
                    output_dir=Path(temp_dir),
                )

        self.assertEqual(mapper.lasso_convergence_, {0.1: False, 1.0: True})
        self.assertEqual(set(mapper.validation_scores_), {1.0})
        self.assertEqual(mapper.selected_alpha_, 1.0)

    def test_lasso_raises_only_when_no_alpha_candidate_converges(self) -> None:
        features = np.array([[1.0], [2.0]])
        targets = np.array([[1.0], [2.0]])

        with tempfile.TemporaryDirectory() as temp_dir:
            with patch.object(
                SemanticMapper,
                "_fit_lasso",
                return_value=(np.zeros((1, 1)), False),
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Жодне значення alpha не досягло збіжності",
                ):
                    SemanticMapper(regression_type="lasso").fit(
                        features,
                        targets,
                        features,
                        targets,
                        np.array([0.1, 1.0]),
                        output_dir=Path(temp_dir),
                    )
    def test_saved_transition_matrix_reproduces_out_of_sample_predictions(self) -> None:
        train_features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        train_targets = np.array([[2.0, 1.0], [1.0, 3.0], [3.0, 4.0]])
        test_features = np.array([[2.0, 1.0], [1.0, 3.0]])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            fitted = SemanticMapper().fit(
                train_features,
                train_targets,
                train_features,
                train_targets,
                np.array([0.1]),
                output_dir=output_dir,
            )
            loaded = SemanticMapper.load(output_dir / "transition.npz")
            with np.load(output_dir / "transition.npz") as saved:
                saved_matrix = saved["transition_matrix"]

        expected = test_features @ saved_matrix
        np.testing.assert_allclose(loaded.transform(test_features), expected)
        np.testing.assert_allclose(fitted.transform(test_features), expected)

    def test_fit_saves_transition_matrix_in_output_directory(self) -> None:
        features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        targets = np.array([[1.0], [2.0], [3.0]])
        alpha_candidates = np.array([0.1, 1.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "resnet18" / "AwA2"
            mapper = SemanticMapper().fit(
                features,
                targets,
                features,
                targets,
                alpha_candidates,
                output_dir=output_dir,
            )

            with np.load(output_dir / "transition.npz") as saved:
                saved_matrix = saved["transition_matrix"]
            saved_errors = np.loadtxt(
                output_dir / "attribute_errors.txt",
                dtype=np.float64,
            )
            saved_metrics = json.loads(
                (output_dir / "semantic_mapper_results.json").read_text(
                    encoding="utf-8"
                )
            )

        np.testing.assert_allclose(saved_matrix, mapper.transition_matrix_)
        np.testing.assert_allclose(saved_errors, mapper.attribute_errors_)
        predictions = features @ mapper.transition_matrix_
        residuals = targets - predictions
        expected_mae = np.mean(np.abs(residuals))
        expected_rmse = np.sqrt(np.mean(np.square(residuals)))
        self.assertAlmostEqual(saved_metrics["MAE_sem"], expected_mae)
        self.assertAlmostEqual(saved_metrics["RMSE"], expected_rmse)
        self.assertIn(mapper.selected_alpha_, alpha_candidates)
        self.assertEqual(len(mapper.validation_scores_), len(alpha_candidates))

    def test_fit_counts_zero_variance_attribute_as_zero_correlation(self) -> None:
        features = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
        targets = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            mapper = SemanticMapper().fit(
                features,
                targets,
                features,
                targets,
                np.array([0.1]),
                output_dir=output_dir,
            )
            metrics = json.loads(
                (output_dir / "semantic_mapper_results.json").read_text(
                    encoding="utf-8"
                )
            )

        predictions = mapper.transform(features)
        first_attribute_correlation = np.corrcoef(
            targets[:, 0],
            predictions[:, 0],
        )[0, 1]
        self.assertAlmostEqual(
            metrics["PCC_mean"],
            first_attribute_correlation / targets.shape[1],
        )

    def test_record_test_metrics_adds_test_values_to_results(self) -> None:
        features = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        targets = np.array([[1.0], [2.0], [3.0]])
        test_features = np.array([[2.0, 0.0], [0.0, 2.0]])
        test_targets = np.array([[1.5], [2.5]])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            mapper = SemanticMapper().fit(
                features,
                targets,
                features,
                targets,
                np.array([0.1]),
                output_dir=output_dir,
            )
            mapper.record_test_metrics(
                test_features,
                test_targets,
                output_dir=output_dir,
            )
            results = json.loads(
                (output_dir / "semantic_mapper_results.json").read_text(
                    encoding="utf-8"
                )
            )

        predictions = mapper.transform(test_features)
        residuals = test_targets - predictions
        self.assertAlmostEqual(
            results["MAE_sem_test"],
            np.mean(np.abs(residuals)),
        )
        self.assertAlmostEqual(
            results["RMSE_test"],
            np.sqrt(np.mean(np.square(residuals))),
        )
        self.assertAlmostEqual(
            results["PCC_mean_test"],
            SemanticMapper._mean_attribute_correlation(test_targets, predictions),
        )
        self.assertIn("MAE_sem", results)

    def test_load_restores_transition_matrix_for_transform(self) -> None:
        features = np.array([[1.0, 0.0], [0.0, 1.0]])
        targets = np.array([[2.0], [3.0]])

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            fitted = SemanticMapper().fit(
                features,
                targets,
                features,
                targets,
                np.array([0.1]),
                output_dir=output_dir,
            )

            loaded = SemanticMapper.load(output_dir / "transition.npz")

        np.testing.assert_allclose(loaded.transform(features), fitted.transform(features))
        self.assertEqual(loaded.n_features_in_, features.shape[1])


if __name__ == "__main__":
    unittest.main()
