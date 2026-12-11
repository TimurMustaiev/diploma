import unittest

import numpy as np

from scripts.discretizer import Discretizer
from scripts.rule_inducer import Rule, RuleInducer


class RuleInducerTests(unittest.TestCase):
    def test_fit_accepts_discretizer_training_categories(self) -> None:
        continuous = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
        discretizer = Discretizer(n_bins=3).fit(continuous)

        inducer = RuleInducer().induce(
            discretizer.Z_train_,
            np.array([0, 0, 1, 1, 2, 2]),
        )

        self.assertEqual(
            inducer.rules_,
            (
                Rule(((0, "low"),), 0),
                Rule(((0, "mid"),), 1),
                Rule(((0, "high"),), 2),
            ),
        )

    def test_fit_induces_rules_for_each_model_decision(self) -> None:
        Z_train = np.array(
            [
                ["low", "x"],
                ["low", "y"],
                ["high", "x"],
                ["high", "y"],
            ]
        )
        inducer = RuleInducer().induce(Z_train, np.array([0, 0, 1, 1]))

        self.assertEqual(
            inducer.rules_,
            (
                Rule(((0, "low"),), 0),
                Rule(((0, "high"),), 1),
            ),
        )
        self.assertEqual(inducer.classes_, (0, 1))
        self.assertEqual(inducer.uncovered_indices_, ())

    def test_fit_adds_conditions_until_the_rule_is_consistent(self) -> None:
        Z_train = np.array(
            [
                ["low", "x"],
                ["low", "y"],
                ["high", "x"],
                ["high", "y"],
            ]
        )
        inducer = RuleInducer().induce(Z_train, np.array([0, 1, 1, 1]))

        self.assertEqual(
            inducer.rules_[0],
            Rule(((0, "low"), (1, "x")), 0),
        )

    def test_fit_reports_indistinguishable_rows_as_uncovered(self) -> None:
        Z_train = np.array([["low"], ["low"], ["high"]])
        inducer = RuleInducer().induce(Z_train, np.array([0, 1, 1]))

        self.assertEqual(inducer.uncovered_indices_, (0, 1))
        self.assertEqual(inducer.rules_, (Rule(((0, "high"),), 1),))

    def test_fit_requires_aligned_two_dimensional_training_data(self) -> None:
        with self.assertRaisesRegex(ValueError, "двовимірною матрицею"):
            RuleInducer().induce(np.array(["low", "high"]), np.array([0, 1]))
        with self.assertRaisesRegex(ValueError, "одним прогнозом"):
            RuleInducer().induce(np.array([["low"], ["high"]]), np.array([0]))

if __name__ == "__main__":
    unittest.main()
