import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.rule_compressor import RuleCompressor
from scripts.rule_inducer import Rule


class RuleCompressorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.validation_categories = np.array(
            [["a", "x"], ["a", "y"], ["b", "x"], ["b", "y"]]
        )
        self.model_predictions = np.array([0, 0, 1, 1])

    def test_compress_writes_condition_names_to_rules_json(self) -> None:
        rules = (Rule(((0, "a"), (1, "x")), 0),)

        with tempfile.TemporaryDirectory() as temporary_directory:
            self.assertTrue(
                isinstance(
                    RuleCompressor(f_min=1.0, c_min=1.0).compress(
                        rules,
                        (self.validation_categories, self.model_predictions),
                        output_dir=temporary_directory,
                        selected_indices=(4, 1),
                        attribute_names=("first", "brown", "third", "fourth", "black"),
                    ),
                    tuple,
                )
            )
            payload = json.loads(
                (Path(temporary_directory) / "rules.json").read_text(
                    encoding="utf-8"
                )
            )

        condition = payload["rules"][0]["conditions"][0]
        self.assertEqual(condition["feature_index"], 0)
        self.assertEqual(condition["attribute_index"], 4)
        self.assertEqual(condition["attribute_name"], "black")
        self.assertEqual(payload["selected_indices"], [4, 1])

    def test_compress_logs_accepted_and_rejected_changes_until_stable(self) -> None:
        rules = (
            Rule(((0, "a"), (1, "x")), 0),
            Rule(((0, "a"), (1, "y")), 0),
            Rule(((0, "b"),), 1),
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)

        journal = compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
        )

        self.assertTrue(any(entry.accepted for entry in journal))
        self.assertTrue(any(not entry.accepted for entry in journal))
        self.assertEqual(
            compressor.rules_,
            (Rule(((0, "a"),), 0), Rule(((0, "b"),), 1)),
        )
        self.assertEqual(compressor.fidelity_, 1.0)
        self.assertEqual(compressor.coverage_, 1.0)
        for entry in journal:
            if entry.accepted:
                self.assertLess(entry.objective_after, entry.objective_before)
                self.assertGreaterEqual(entry.fidelity_after, compressor.f_min)
                self.assertGreaterEqual(entry.coverage_after, compressor.c_min)

    def test_compress_caches_condition_masks_across_candidate_evaluations(self) -> None:
        rules = (
            Rule(((0, "a"), (1, "x")), 0),
            Rule(((0, "a"), (1, "y")), 0),
            Rule(((0, "b"),), 1),
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)

        with patch.object(
            RuleCompressor,
            "_condition_mask",
            wraps=RuleCompressor._condition_mask,
        ) as condition_mask:
            compressor.compress(
                rules,
                (self.validation_categories, self.model_predictions),
            )

        self.assertEqual(condition_mask.call_count, 4)

    def test_compress_checks_redundant_rules_only_after_condition_reduction(self) -> None:
        rules = (Rule(((0, "a"), (1, "x")), 0),)

        with patch.object(
            RuleCompressor,
            "_redundant_rule_index",
            wraps=RuleCompressor._redundant_rule_index,
        ) as redundant_rule_index:
            RuleCompressor(f_min=0.0, c_min=0.0).compress(
                rules,
                (self.validation_categories, self.model_predictions),
            )

        self.assertEqual(redundant_rule_index.call_count, 1)

    def test_sample_outcomes_skips_samples_without_active_rules(self) -> None:
        covered, agreements = RuleCompressor._sample_outcomes(
            np.array([[False]], dtype=np.bool_),
            np.array([1.0], dtype=np.float64),
            np.array([0], dtype=np.intp),
            np.array([0], dtype=np.intp),
            np.array([0], dtype=np.intp),
        )

        np.testing.assert_array_equal(covered, [False])
        np.testing.assert_array_equal(agreements, [False])

    def test_compress_keeps_last_zero_coverage_rule_for_class(self) -> None:
        categories = np.array([["a"], ["b"]])
        predictions = np.array([0, 1])
        rules = (Rule(((0, "z"),), 0),)
        compressor = RuleCompressor(f_min=0.0, c_min=0.0)

        journal = compressor.compress(rules, (categories, predictions))

        self.assertEqual(compressor.rules_, rules)
        self.assertTrue(
            any(
                entry.operation == "remove_redundant_rule"
                and not entry.accepted
                and entry.reason == "Правило є єдиним для свого класу."
                for entry in journal
            )
        )

    def test_compress_removes_zero_coverage_rule_when_class_has_another_rule(self) -> None:
        categories = np.array([["a"], ["b"]])
        predictions = np.array([0, 1])
        rules = (
            Rule(((0, "z"),), 0),
            Rule(((0, "a"),), 0),
        )
        compressor = RuleCompressor(f_min=0.0, c_min=0.0)

        compressor.compress(rules, (categories, predictions))

        self.assertEqual(compressor.rules_, (Rule(((0, "a"),), 0),))

    def test_compress_removes_duplicate_conditions_explicitly(self) -> None:
        rules = (
            Rule(((0, "a"), (0, "a"), (1, "x")), 0),
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)

        journal = compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
        )

        duplicate_entries = [
            entry
            for entry in journal
            if entry.operation == "remove_duplicate_condition"
        ]
        self.assertTrue(duplicate_entries)
        self.assertTrue(duplicate_entries[0].accepted)
        for rule in compressor.rules_ or ():
            self.assertEqual(
                len(rule.conditions),
                len(set(rule.conditions)),
            )

    def test_compress_merges_rules_differing_in_one_condition(self) -> None:
        categories = np.array(
            [
                ["high", "mid", "forest", "x"],
                ["high", "mid", "x", "desert"],
                ["low", "mid", "forest", "x"],
                ["low", "mid", "x", "desert"],
            ]
        )
        predictions = np.array([1, 1, 0, 0])
        rules = (
            Rule(
                ((0, "high"), (1, "mid"), (2, "forest")),
                1,
            ),
            Rule(
                ((0, "high"), (1, "mid"), (3, "desert")),
                1,
            ),
        )
        compressor = RuleCompressor(f_min=0.5, c_min=0.5)

        journal = compressor.compress(rules, (categories, predictions))

        self.assertEqual(
            compressor.rules_,
            (Rule(((0, "high"), (1, "mid")), 1),),
        )
        self.assertTrue(
            any(
                entry.operation == "merge_rules"
                and entry.accepted
                for entry in journal
            )
        )

    def test_compress_merges_rules_differing_only_by_condition_value(self) -> None:
        categories = np.array(
            [
                ["high", "forest"],
                ["high", "desert"],
                ["low", "forest"],
                ["low", "desert"],
            ]
        )
        predictions = np.array([1, 1, 0, 0])
        rules = (
            Rule(((0, "high"), (1, "forest")), 1),
            Rule(((0, "high"), (1, "desert")), 1),
        )
        compressor = RuleCompressor(f_min=0.5, c_min=0.5)

        compressor.compress(rules, (categories, predictions))

        self.assertEqual(
            compressor.rules_,
            (Rule(((0, "high"),), 1),),
        )

    def test_compress_removes_identical_rules_and_nested_rules(self) -> None:
        identical_rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"),), 0),
        )
        identical_compressor = RuleCompressor(f_min=1.0, c_min=0.5)
        identical_journal = identical_compressor.compress(
            identical_rules,
            (self.validation_categories, self.model_predictions),
        )

        self.assertEqual(
            identical_compressor.rules_,
            (Rule(((0, "a"),), 0),),
        )
        self.assertTrue(
            any(
                entry.operation == "remove_redundant_rule"
                for entry in identical_journal
            )
        )

        nested_rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"), (1, "x")), 0),
        )
        nested_compressor = RuleCompressor(f_min=1.0, c_min=0.5)
        nested_compressor.compress(
            nested_rules,
            (self.validation_categories, self.model_predictions),
        )

        self.assertEqual(
            nested_compressor.rules_,
            (Rule(((0, "a"),), 0),),
        )

    def test_metrics_resolve_conflicts_by_lower_rule_length(self) -> None:
        categories = np.array([["a", "b", "c"]])
        predictions = np.array([1])
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"), (1, "b"), (2, "c")), 1),
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)

        journal = compressor.compress(rules, (categories, predictions))

        self.assertTrue(journal)
        self.assertEqual(journal[0].fidelity_before, 1.0)
        self.assertEqual(journal[0].coverage_before, 1.0)
        self.assertEqual(compressor.fidelity_, 1.0)
        self.assertEqual(compressor.coverage_, 1.0)

    def test_metrics_resolve_conflicts_with_close_rule_lengths(self) -> None:
        categories = np.array([["a", "b"]])
        predictions = np.array([1])
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"), (1, "b")), 1),
        )
        compressor = RuleCompressor(f_min=0.0, c_min=0.0)

        compressor.compress(rules, (categories, predictions))

        self.assertEqual(compressor.fidelity_, 1.0)
        self.assertEqual(compressor.coverage_, 1.0)

    def test_metrics_cover_sample_using_smallest_active_rule_priority(self) -> None:
        categories = np.array([["a", "b", "c", "d"]])
        predictions = np.array([2])
        rules = (
            Rule(((0, "a"), (1, "b"), (2, "c")), 0),
            Rule(((0, "a"), (1, "b"), (3, "d")), 1),
            Rule(((0, "a"),), 2),
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)

        journal = compressor.compress(rules, (categories, predictions))

        self.assertTrue(journal)
        self.assertEqual(journal[0].coverage_before, 1.0)
        self.assertEqual(journal[0].fidelity_before, 1.0)

    def test_metrics_abstain_when_active_rules_conflict(self) -> None:
        rules = [
            Rule(((0, "a"),), 0),
            Rule(((1, "b"),), 1),
        ]

        metrics = RuleCompressor._metrics(
            rules,
            (("a", "b"),),
            (1,),
        )

        self.assertEqual(metrics.fidelity, 0.0)
        self.assertEqual(metrics.coverage, 0.0)
        self.assertEqual(metrics.average_rule_length, 1.0)
        self.assertEqual(metrics.rule_count, 2)
        self.assertEqual(metrics.condition_count, 2)

    def test_metrics_cover_when_active_rules_have_one_decision(self) -> None:
        rules = [
            Rule(((0, "a"),), 1),
            Rule(((0, "a"), (1, "b")), 1),
        ]

        metrics = RuleCompressor._metrics(
            rules,
            (("a", "b"),),
            (1,),
        )

        self.assertEqual(metrics.fidelity, 1.0)
        self.assertEqual(metrics.coverage, 1.0)
        self.assertEqual(metrics.average_rule_length, 1.5)
        self.assertEqual(metrics.rule_count, 2)
        self.assertEqual(metrics.condition_count, 3)

    def test_metrics_use_only_objects_with_one_active_decision(self) -> None:
        categories = np.array(
            [
                ["a", "b", "c"],
                ["x", "y", "z"],
                ["u", "v", "w"],
                ["d", "e", "f"],
            ]
        )
        predictions = np.array([1, 0, 1, 1])
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"), (1, "b"), (2, "c")), 1),
            Rule(((0, "x"),), 0),
            Rule(((0, "x"), (1, "y")), 1),
            Rule(((0, "d"),), 0),
        )
        compressor = RuleCompressor(f_min=0.5, c_min=0.5)

        journal = compressor.compress(rules, (categories, predictions))

        self.assertTrue(journal)
        self.assertAlmostEqual(journal[0].fidelity_before, 2.0 / 3.0)
        self.assertAlmostEqual(journal[0].coverage_before, 0.75)

    def test_compress_selects_thresholds_on_linear_candidate_grid(self) -> None:
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "b"),), 1),
        )
        compressor = RuleCompressor(f_min=0.5, c_min=0.5)

        journal = compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
            f_min_candidates=np.linspace(0.5, 1.0, num=3),
            c_min_candidates=np.linspace(0.5, 1.0, num=3),
        )

        self.assertIsNotNone(compressor.selected_thresholds_)
        self.assertIsNotNone(compressor.threshold_grid_results_)
        self.assertEqual(len(compressor.threshold_grid_results_ or ()), 9)
        if compressor.selected_thresholds_ is not None:
            f_min, c_min = compressor.selected_thresholds_
            self.assertGreaterEqual(f_min, 0.5)
            self.assertLessEqual(f_min, 1.0)
            self.assertGreaterEqual(c_min, 0.5)
            self.assertLessEqual(c_min, 1.0)
            self.assertEqual(compressor.f_min, f_min)
            self.assertEqual(compressor.c_min, c_min)
        for entry in journal:
            if entry.accepted:
                self.assertGreaterEqual(entry.fidelity_after, compressor.f_min)
                self.assertGreaterEqual(entry.coverage_after, compressor.c_min)

    def test_compress_uses_default_zero_to_one_grid_with_0_05_step(self) -> None:
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "b"),), 1),
        )
        compressor = RuleCompressor(f_min=0.5, c_min=0.5)

        compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
            f_min_candidates=None,
            c_min_candidates=np.arange(0.0, 1.0 + 0.025, 0.05),
        )

        results = compressor.threshold_grid_results_
        self.assertIsNotNone(results)
        self.assertEqual(len(results or ()), 21 * 21)
        values = {
            round(float(result["f_min"]), 2)
            for result in results or ()
        }
        self.assertEqual(values, {round(index * 0.05, 2) for index in range(21)})

    def test_priority_weights_are_normalized_validation_grid_weights(self) -> None:
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "a"), (1, "y")), 1),
        )
        compressor = RuleCompressor(f_min=0.0, c_min=0.0)

        compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
        )

        weights = compressor.priority_weights_
        self.assertIsNotNone(weights)
        if weights is not None:
            self.assertAlmostEqual(sum(weights), 1.0)
            self.assertTrue(
                all(
                    abs(weight * 10 - round(weight * 10)) < 1e-9
                    for weight in weights
                )
            )

    def test_compress_accepts_separate_training_data(self) -> None:
        rules = (
            Rule(((0, "a"),), 0),
            Rule(((0, "b"),), 1),
        )
        train_categories = np.array(
            [["a", "x"], ["b", "y"], ["b", "y"]]
        )
        train_predictions = np.array([0, 1, 1])

        compressor = RuleCompressor(f_min=0.0, c_min=0.0)
        compressor.compress(
            rules,
            (self.validation_categories, self.model_predictions),
            train_data=(train_categories, train_predictions),
        )

        self.assertIsNotNone(compressor.priority_weights_)

    def test_compression_uses_user_provided_thresholds(self) -> None:
        rules = (
            Rule(((0, "a"), (1, "x")), 0),
            Rule(((0, "a"), (1, "y")), 0),
            Rule(((0, "b"), (1, "x")), 1),
        )
        compressor = RuleCompressor(f_min=0.95, c_min=0.7)
        predictions = np.array([0, 0, 1, 1])

        compressor.compress(rules, (self.validation_categories, predictions))

        self.assertAlmostEqual(compressor.fidelity_before_compression_, 1.0)
        self.assertAlmostEqual(compressor.coverage_before_compression_, 0.75)
        self.assertAlmostEqual(compressor.f_min, 0.95)
        self.assertAlmostEqual(compressor.c_min, 0.7)
        for entry in compressor.log_ or ():
            if entry.accepted:
                self.assertGreaterEqual(entry.fidelity_after, compressor.f_min)
                self.assertGreaterEqual(entry.coverage_after, compressor.c_min)

    def test_compress_saves_rules_json_in_output_directory(self) -> None:
        rules = (
            Rule(((0, "a"), (1, "x")), 0),
            Rule(((0, "a"), (1, "y")), 0),
            Rule(((0, "b"),), 1),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "artifacts"
            compressor = RuleCompressor(f_min=1.0, c_min=1.0)
            compressor.compress(
                rules,
                (self.validation_categories, self.model_predictions),
                train_data=(
                    self.validation_categories,
                    self.model_predictions,
                ),
                output_dir=output_dir,
            )

            with (output_dir / "rules.json").open(encoding="utf-8") as file:
                saved_rules = json.load(file)

        self.assertEqual(len(saved_rules["rules"]), len(compressor.rules_))
        self.assertIsInstance(saved_rules["priority_length_max"], int)
        self.assertEqual(
            saved_rules["selected_indices"],
            list(range(self.validation_categories.shape[1])),
        )
        for saved_rule, rule in zip(saved_rules["rules"], compressor.rules_):
            self.assertEqual(
                saved_rule["conditions"],
                [
                    {
                        "feature_index": feature_index,
                        "attribute_index": feature_index,
                        "category": value,
                    }
                    for feature_index, value in rule.conditions
                ],
            )
            self.assertEqual(saved_rule["decision"], rule.decision)
            self.assertTrue(
                0.0 <= saved_rule["fidelity"] <= 1.0
            )
            self.assertTrue(
                0.0 <= saved_rule["coverage"] <= 1.0
            )
            self.assertIsInstance(saved_rule["priority"], float)
        self.assertEqual(
            tuple(rule["priority"] for rule in saved_rules["rules"]),
            compressor.rule_priorities_,
        )

    def test_compress_saves_compression_log_json_in_output_directory(self) -> None:
        rules = (
            Rule(((0, "a"), (1, "x")), 0),
            Rule(((0, "a"), (1, "y")), 0),
            Rule(((0, "b"),), 1),
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory) / "artifacts"
            compressor = RuleCompressor(f_min=1.0, c_min=1.0)
            journal = compressor.compress(
                rules,
                (self.validation_categories, self.model_predictions),
                output_dir=output_dir,
            )

            with (
                output_dir / "compression_log.json"
            ).open(encoding="utf-8") as file:
                saved_log = json.load(file)

        entries = saved_log["compression_log"]
        self.assertEqual(len(entries), len(journal))
        self.assertEqual(
            [entry["iteration"] for entry in entries],
            list(range(1, len(journal) + 1)),
        )
        self.assertTrue(
            all(
                set(
                    (
                        "iteration",
                        "operation",
                        "rule_index",
                        "condition",
                        "accepted",
                        "fidelity_before",
                        "fidelity_after",
                        "coverage_before",
                        "coverage_after",
                        "objective_before",
                        "objective_after",
                        "reason",
                    )
                )
                == set(entry)
                for entry in entries
            )
        )

    def test_compress_rejects_changes_that_violate_validation_constraints(self) -> None:
        rules = tuple(
            Rule(((0, first), (1, second)), decision)
            for first, second, decision in (
                ("a", "x", 0),
                ("a", "y", 1),
                ("b", "x", 1),
                ("b", "y", 0),
            )
        )
        compressor = RuleCompressor(f_min=1.0, c_min=1.0)
        predictions = np.array([0, 1, 1, 0])

        journal = compressor.compress(
            rules,
            (self.validation_categories, predictions),
        )

        self.assertTrue(journal)
        self.assertTrue(all(not entry.accepted for entry in journal))
        self.assertEqual(compressor.rules_, rules)

    def test_compress_rejects_misaligned_validation_data(self) -> None:
        compressor = RuleCompressor(f_min=0.95, c_min=0.95)

        with self.assertRaisesRegex(ValueError, "один прогноз"):
            compressor.compress(
                (Rule(((0, "a"),), 0),),
                (self.validation_categories, np.array([0])),
            )

    def test_thresholds_must_be_between_zero_and_one(self) -> None:
        with self.assertRaisesRegex(ValueError, "f_min"):
            RuleCompressor(f_min=1.1, c_min=0.5)
        with self.assertRaisesRegex(ValueError, "c_min"):
            RuleCompressor(f_min=0.5, c_min=-0.1)


if __name__ == "__main__":
    unittest.main()
