import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.attribute_selector import AttributeSelector, selection_to_payload


class AttributeSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        random = np.random.default_rng(7)
        self.labels = np.tile([0, 1], 40)
        signal = self.labels.astype(np.float64)
        self.attributes = np.column_stack(
            (
                signal,
                signal,
                random.normal(size=self.labels.size),
                np.ones(self.labels.size),
            )
        )
        self.reconstructed_runs = np.stack(
            [
                self.attributes + random.normal(0.0, 0.05 + index * 0.01, self.attributes.shape)
                for index in range(4)
            ]
        )

    def test_fit_returns_full_greedy_rating_and_requested_subset(self) -> None:
        result = AttributeSelector().select(
            self.attributes,
            self.labels,
            self.reconstructed_runs,
            k=2,
        )

        ranked_indices = tuple(entry.attribute_index for entry in result.rating)
        self.assertEqual(set(ranked_indices), set(range(self.attributes.shape[1])))
        self.assertEqual(result.S_K, frozenset(ranked_indices[:2]))
        self.assertEqual(len(result.selection_log), self.attributes.shape[1])
        for name in (
            "reconstruction_quality",
            "stability",
            "discriminativeness",
            "redundancy",
        ):
            self.assertTrue(np.all((result.components[name] >= 0) & (result.components[name] <= 1)))

    def test_reconstruction_quality_normalizes_mean_absolute_error(self) -> None:
        selector = AttributeSelector()
        result = selector.select(
            self.attributes,
            self.labels,
            self.reconstructed_runs,
            k=2,
        )
        expected_error = np.mean(
            np.abs(self.reconstructed_runs - self.attributes[np.newaxis, :, :]),
            axis=(0, 1),
        )

        np.testing.assert_allclose(
            result.components["reconstruction_error"],
            expected_error,
        )
        np.testing.assert_allclose(
            result.components["reconstruction_quality"],
            selector._normalize(
                expected_error,
                higher_is_better=False,
                constant_value=1.0,
            ),
        )

    def test_fit_saves_result_to_selection_json_in_output_directory(self) -> None:
        attribute_names = ("attribute_a", "attribute_b", "attribute_c", "attribute_d")
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "artifacts"
            result = AttributeSelector().select(
                self.attributes,
                self.labels,
                self.reconstructed_runs,
                k=2,
                output_dir=output_dir,
                attribute_names=attribute_names,
            )

            with (output_dir / "selection.json").open(encoding="utf-8") as file:
                saved_result = json.load(file)

        self.assertEqual(
            saved_result,
            selection_to_payload(result, attribute_names),
        )
        self.assertEqual(
            saved_result["rating"],
            [
                {
                    "attribute_index": entry.attribute_index,
                    "score": entry.score,
                    "name": attribute_names[entry.attribute_index],
                }
                for entry in result.rating
            ],
        )
        self.assertEqual(saved_result["S_K"], sorted(result.S_K))
        self.assertEqual(len(saved_result["selection_log"]), len(result.selection_log))

    def test_redundancy_and_integrated_score_follow_formula_2_12_and_2_13(self) -> None:
        selector = AttributeSelector()
        result = selector.select(
            self.attributes,
            self.labels,
            self.reconstructed_runs,
            k=3,
        )
        absolute_correlations = selector._absolute_correlations(self.attributes)
        selected: list[int] = []

        for entry in result.selection_log:
            expected_redundancy = (
                0.0
                if not selected
                else float(np.max(absolute_correlations[entry.attribute_index, selected]))
            )
            self.assertAlmostEqual(entry.redundancy, expected_redundancy)
            self.assertAlmostEqual(
                entry.score,
                selector.alpha * entry.reconstruction_quality
                + selector.beta * entry.stability
                + selector.gamma * entry.discriminativeness
                - selector.delta * entry.redundancy,
            )
            selected.append(entry.attribute_index)

    def test_invalid_run_count_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "щонайменше два запуски"):
            AttributeSelector().select(
                self.attributes,
                self.labels,
                self.reconstructed_runs[:1],
                k=2,
            )

    def test_weights_must_sum_to_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "має дорівнювати 1"):
            AttributeSelector(alpha=0.5, beta=0.5, gamma=0.5, delta=0.5)


if __name__ == "__main__":
    unittest.main()
