"""Індукція продукційних правил алгоритмом LEM2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Hashable

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Rule:
    """Правило у вигляді кон'юнкції пар (індекс ознаки, категорія)."""

    conditions: tuple[tuple[int, Hashable], ...]
    decision: Hashable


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