import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.discretizer import Discretizer


class DiscretizerTests(unittest.TestCase):
    def test_test_transform_does_not_change_fitted_thresholds(self) -> None:
        train = np.array([[0.0], [1.0], [2.0], [3.0]])
        test = np.array([[-100.0], [1.5], [100.0]])
        discretizer = Discretizer(method="quantile", n_bins=3).fit(train)
        thresholds_before = tuple(cuts.copy() for cuts in discretizer.thresholds_)

        discretizer.transform(test)

        self.assertEqual(len(discretizer.thresholds_), len(thresholds_before))
        for fitted, unchanged in zip(discretizer.thresholds_, thresholds_before):
            np.testing.assert_array_equal(fitted, unchanged)

    def test_quantile_fit_and_transform_uses_training_thresholds(self) -> None:
        train = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
        discretizer = Discretizer(method="quantile", n_bins=3).fit(train)

        np.testing.assert_allclose(discretizer.thresholds_[0], [5 / 3, 10 / 3])
        np.testing.assert_array_equal(
            discretizer.transform(np.array([[0.0], [2.0], [4.0], [100.0]])),
            [[0], [1], [2], [2]],
        )

    def test_fit_saves_thresholds_json_in_output_directory(self) -> None:
        train = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "artifacts"
            discretizer = Discretizer(method="quantile", n_bins=3).fit(
                train,
                output_dir=output_dir,
            )

            with (output_dir / "thresholds.json").open(encoding="utf-8") as file:
                saved_thresholds = json.load(file)

        np.testing.assert_allclose(
            saved_thresholds["thresholds"],
            [cuts.tolist() for cuts in discretizer.thresholds_],
        )

    def test_duplicate_quantiles_do_not_create_empty_intervals(self) -> None:
        train = np.array([[0.0], [0.0], [0.0], [1.0], [1.0]])
        discretizer = Discretizer(n_bins=4).fit(train)

        np.testing.assert_array_equal(
            discretizer.Z_train_,
            [["bin_0"], ["bin_0"], ["bin_0"], ["bin_1"], ["bin_1"]],
        )
        np.testing.assert_array_equal(discretizer.thresholds_[0], [0.5])
        np.testing.assert_array_equal(
            discretizer.transform(train),
            [[0], [0], [0], [1], [1]],
        )

    def test_fit_stores_formula_categories_for_training_data(self) -> None:
        train = np.array([[0.0], [1.0], [2.0]])
        discretizer = Discretizer(n_bins=3).fit(train)

        np.testing.assert_array_equal(
            discretizer.Z_train_,
            [["low"], ["mid"], ["high"]],
        )

    def test_entropy_uses_classifier_predictions_and_mdl_stopping(self) -> None:
        feature = np.concatenate((np.arange(20), np.arange(20, 40))).astype(float)
        predictions = np.concatenate((np.zeros(20), np.ones(20)))
        train = feature[:, np.newaxis]
        discretizer = Discretizer(method="entropy", n_bins=3).fit(train, predictions)

        self.assertEqual(discretizer.thresholds_[0].size, 1)
        self.assertGreaterEqual(discretizer.thresholds_[0][0], 19.0)
        self.assertLess(discretizer.thresholds_[0][0], 20.0)
        np.testing.assert_array_equal(
            discretizer.transform(np.array([[0.0], [39.0]])),
            [[0], [1]],
        )

    def test_entropy_requires_aligned_training_predictions(self) -> None:
        train = np.array([[0.0], [1.0], [2.0]])

        with self.assertRaisesRegex(ValueError, "потрібно передати y_train"):
            Discretizer(method="entropy").fit(train)
        with self.assertRaisesRegex(ValueError, "одним прогнозом"):
            Discretizer(method="entropy").fit(train, [0, 1])

    def test_transform_requires_fit_and_matching_feature_count(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "fit"):
            Discretizer().transform(np.array([[1.0]]))

        discretizer = Discretizer().fit(np.array([[0.0], [1.0]]))
        with self.assertRaisesRegex(ValueError, "має містити 1 ознак"):
            discretizer.transform(np.array([[0.0, 1.0]]))


if __name__ == "__main__":
    unittest.main()
