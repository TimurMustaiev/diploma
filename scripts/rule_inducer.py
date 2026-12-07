"""Індукція продукційних правил алгоритмом LEM2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable, NamedTuple, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from scripts.rule_priority import select_rule_by_priority


@dataclass(frozen=True)
class Rule:
    """Правило у вигляді кон'юнкції пар (індекс ознаки, категорія)."""

    conditions: tuple[tuple[int, Hashable], ...]
    decision: Hashable


class RuleMetrics(NamedTuple):
    """Глобальні та структурні метрики набору продукційних правил."""

    fidelity: float
    coverage: float
    average_rule_length: float
    rule_count: int
    condition_count: int


@dataclass(frozen=True)
class _Descriptor:
    feature_index: int
    value: Hashable
    mask: NDArray[np.bool_]
    order: int


class RuleInducer:
    """Індукує узгоджені правила для прогнозів базового класифікатора.

    Правила зберігають індекси ознак, оскільки ``Z_train`` не містить їхніх
    назв. Зразки, нерозрізнювані за всіма категоріями, але з різними
    рішеннями, не входять до правил і записуються в ``uncovered_indices_``.
    """

    def __init__(self) -> None:
        self.rules_: tuple[Rule, ...] | None = None
        self.classes_: tuple[Hashable, ...] | None = None
        self.uncovered_indices_: tuple[int, ...] | None = None

    def induce(self, Z_train: ArrayLike, y_model_train: ArrayLike) -> RuleInducer:
        """Побудувати правила LEM2 над категоріями та прогнозами моделі."""
        self.rules_ = None
        self.classes_ = None
        self.uncovered_indices_ = None
        conditions = self._as_matrix(Z_train)
        targets = self._as_targets(y_model_train, conditions.shape[0])

        classes: list[Hashable] = []
        class_indices: dict[Hashable, int] = {}
        encoded_targets = np.empty(len(targets), dtype=np.int64)
        for sample_index, target in enumerate(targets):
            class_index = class_indices.get(target)
            if class_index is None:
                class_index = len(classes)
                classes.append(target)
                class_indices[target] = class_index
            encoded_targets[sample_index] = class_index

        descriptors = self._descriptors(conditions)
        ambiguous = self._ambiguous_rows(conditions, encoded_targets)
        rules: list[Rule] = []

        for class_index, decision in enumerate(classes):
            remaining = (encoded_targets == class_index) & ~ambiguous
            while np.any(remaining):
                covered = np.ones(conditions.shape[0], dtype=np.bool_)
                selected: list[tuple[int, Hashable]] = []
                selected_set: set[tuple[int, Hashable]] = set()

                while np.any(covered & (encoded_targets != class_index)):
                    goal = remaining & covered
                    best_descriptor: _Descriptor | None = None
                    best_key: tuple[int, int, int, int] | None = None

                    for descriptor in descriptors:
                        key_condition = (descriptor.feature_index, descriptor.value)
                        narrowed = covered & descriptor.mask
                        if (
                            key_condition in selected_set
                            or not np.any(goal & descriptor.mask)
                            or np.array_equal(narrowed, covered)
                        ):
                            continue

                        key = (
                            -int(np.count_nonzero(goal & descriptor.mask)),
                            int(np.count_nonzero(descriptor.mask)),
                            descriptor.feature_index,
                            descriptor.order,
                        )
                        if best_key is None or key < best_key:
                            best_key = key
                            best_descriptor = descriptor

                    if best_descriptor is None:
                        raise RuntimeError(
                            "LEM2 не зміг відокремити навчальний зразок "
                            "від класів з іншим рішенням."
                        )

                    condition = (
                        best_descriptor.feature_index,
                        best_descriptor.value,
                    )
                    selected.append(condition)
                    selected_set.add(condition)
                    covered &= best_descriptor.mask

                rules.append(Rule(tuple(selected), decision))
                remaining &= ~covered

        self.rules_ = tuple(rules)
        self.classes_ = tuple(classes)
        self.uncovered_indices_ = tuple(
            int(index) for index in np.flatnonzero(ambiguous)
        )
        return self

    @staticmethod
    def _metrics(
        rules: tuple[Rule, ...] | list[Rule],
        Z: ArrayLike,
        targets: ArrayLike,
        *,
        rule_priorities: Sequence[float] | None = None,
    ) -> RuleMetrics:
        """Оцінити правила на заданій вибірці з розв'язанням конфліктів."""
        if not isinstance(rules, (tuple, list)):
            raise ValueError("rules має бути кортежем або списком правил.")

        normalized_rules: list[Rule] = []
        for rule in rules:
            if not isinstance(rule, Rule):
                raise ValueError("rules має містити лише об'єкти Rule.")
            normalized_rules.append(rule)

        patterns = RuleInducer._as_matrix(Z)
        normalized_targets = RuleInducer._as_targets(targets, patterns.shape[0])

        condition_count = 0
        active_rules: list[NDArray[np.bool_]] = []

        for rule in normalized_rules:
            for feature_index, value in rule.conditions:
                if (
                    isinstance(feature_index, bool)
                    or not isinstance(feature_index, (int, np.integer))
                    or not 0 <= feature_index < patterns.shape[1]
                ):
                    raise ValueError(
                        "Індекс ознаки в умові правила має бути в межах "
                        "кількості ознак Z."
                    )
                RuleInducer._normalize_scalar(value, "R")
            condition_count += len(rule.conditions)

            covered = np.ones(patterns.shape[0], dtype=np.bool_)
            for feature_index, value in rule.conditions:
                normalized_value = RuleInducer._normalize_scalar(value, "R")
                covered &= np.asarray(
                    patterns[:, feature_index] == normalized_value,
                    dtype=np.bool_,
                )
            active_rules.append(covered)

        rule_count = len(normalized_rules)
        if active_rules:
            active_rule_matrix = np.stack(active_rules)
        else:
            active_rule_matrix = np.empty(
                (0, patterns.shape[0]),
                dtype=np.bool_,
            )

        if rule_priorities is None:
            priority_scores = RuleInducer._rule_priority_scores(
                normalized_rules,
                active_rule_matrix,
                normalized_targets,
            )
        else:
            priority_scores = np.asarray(rule_priorities, dtype=np.float64)
            if (
                priority_scores.shape != (rule_count,)
                or not np.isfinite(priority_scores).all()
            ):
                raise ValueError(
                    "rule_priorities має містити скінченний пріоритет "
                    "для кожного правила."
                )

        covered_samples = np.zeros(patterns.shape[0], dtype=np.bool_)
        agreement_samples = np.zeros(patterns.shape[0], dtype=np.bool_)

        for sample_index in range(patterns.shape[0]):
            active_indices = np.flatnonzero(
                active_rule_matrix[:, sample_index]
            )
            winner, conflict = select_rule_by_priority(
                active_indices,
                priority_scores,
                [rule.decision for rule in normalized_rules],
            )
            if winner is None or conflict:
                continue
            covered_samples[sample_index] = True
            agreement_samples[sample_index] = (
                normalized_rules[winner].decision
                == normalized_targets[sample_index]
            )

        covered_count = int(np.count_nonzero(covered_samples))
        fidelity = (
            float(np.count_nonzero(agreement_samples)) / covered_count
            if covered_count
            else 0.0
        )
        coverage = (
            covered_count / patterns.shape[0]
            if patterns.shape[0]
            else 0.0
        )
        return RuleMetrics(
            fidelity=fidelity,
            coverage=coverage,
            average_rule_length=(
                float(condition_count / rule_count) if rule_count else 0.0
            ),
            rule_count=rule_count,
            condition_count=condition_count,
        )

    @staticmethod
    def _rule_priority_scores(
        rules: list[Rule],
        active_rules: NDArray[np.bool_],
        targets: Sequence[Hashable],
    ) -> NDArray[np.float64]:
        """Обчислити пріоритети з рівними вагами fidelity, coverage і довжини."""
        if not active_rules.size:
            return np.empty(0, dtype=np.float64)

        rule_lengths = np.asarray(
            [len(rule.conditions) for rule in rules],
            dtype=np.float64,
        )
        maximum_length = float(rule_lengths.max(initial=0))
        normalized_lengths = (
            rule_lengths / maximum_length
            if maximum_length > 0.0
            else np.zeros_like(rule_lengths)
        )

        scores = np.zeros(len(rules), dtype=np.float64)
        for rule_index, rule_active in enumerate(active_rules):
            covered_indices = np.flatnonzero(rule_active)
            coverage = (
                len(covered_indices) / len(targets)
                if targets
                else 0.0
            )
            fidelity = (
                float(
                    np.count_nonzero(
                        [
                            targets[index] == rules[rule_index].decision
                            for index in covered_indices
                        ]
                    )
                )
                / len(covered_indices)
                if covered_indices.size
                else 0.0
            )
            scores[rule_index] = (
                fidelity / 3.0
                + coverage / 3.0
                - normalized_lengths[rule_index] / 3.0
            )
        return scores

    @staticmethod
    def _as_matrix(values: ArrayLike) -> NDArray[Any]:
        matrix = np.asarray(values)
        if matrix.ndim != 2:
            raise ValueError("Z_train має бути двовимірною матрицею.")
        if matrix.shape[0] == 0 or matrix.shape[1] == 0:
            raise ValueError("Z_train має містити рядки та принаймні одну ознаку.")

        for value in matrix.flat:
            RuleInducer._normalize_scalar(value, "Z_train")
        return matrix

    @staticmethod
    def _as_targets(values: ArrayLike, expected_size: int) -> list[Hashable]:
        targets = np.asarray(values)
        if targets.ndim != 1 or targets.size != expected_size:
            raise ValueError(
                "y_model_train має бути вектором з одним прогнозом "
                "на кожен рядок Z_train."
            )
        return [
            RuleInducer._normalize_scalar(value, "y_model_train")
            for value in targets
        ]

    @staticmethod
    def _normalize_scalar(value: Any, name: str) -> Hashable:
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or (
            isinstance(value, (float, np.floating)) and not np.isfinite(value)
        ):
            raise ValueError(f"{name} не має містити пропущені або нескінченні значення.")
        try:
            hash(value)
        except TypeError as error:
            raise ValueError(f"Значення {name} мають бути скалярними.") from error
        return value

    @classmethod
    def _descriptors(cls, matrix: NDArray[Any]) -> tuple[_Descriptor, ...]:
        descriptors: list[_Descriptor] = []
        order = 0
        for feature_index in range(matrix.shape[1]):
            masks: dict[Hashable, NDArray[np.bool_]] = {}
            for sample_index, raw_value in enumerate(matrix[:, feature_index]):
                value = cls._normalize_scalar(raw_value, "Z_train")
                if value not in masks:
                    masks[value] = np.zeros(matrix.shape[0], dtype=np.bool_)
                    descriptors.append(
                        _Descriptor(
                            feature_index,
                            value,
                            masks[value],
                            order,
                        )
                    )
                    order += 1
                masks[value][sample_index] = True
        return tuple(descriptors)

    @classmethod
    def _ambiguous_rows(
        cls,
        matrix: NDArray[Any],
        encoded_targets: NDArray[np.int64],
    ) -> NDArray[np.bool_]:
        pattern_classes: dict[tuple[Hashable, ...], set[int]] = {}
        patterns: list[tuple[Hashable, ...]] = []
        for sample in matrix:
            pattern = tuple(cls._normalize_scalar(value, "Z_train") for value in sample)
            patterns.append(pattern)
            pattern_classes.setdefault(pattern, set())

        for pattern, class_index in zip(patterns, encoded_targets):
            pattern_classes[pattern].add(int(class_index))

        return np.asarray(
            [len(pattern_classes[pattern]) > 1 for pattern in patterns],
            dtype=np.bool_,
        )