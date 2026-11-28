"""Стиснення продукційних правил із контролем validation-метрик."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from scripts.rule_inducer import Rule


@dataclass(frozen=True)
class CompressionLogEntry:
    """Результат однієї спроби спрощення набору правил."""

    iteration: int
    operation: str
    rule_index: int
    condition: tuple[int, Hashable] | None
    accepted: bool
    fidelity_before: float
    fidelity_after: float
    coverage_before: float
    coverage_after: float
    objective_before: float
    objective_after: float
    reason: str


class RuleCompressor:
    """Скорочує правила, зберігаючи узгодженість і покриття на валідації.

    ``validation_data`` у ``compress`` має вигляд
    ``(Z_validation, y_model_validation)``: категорії умов і прогнози
    базового класифікатора для тих самих validation-зразків.
    """

    def __init__(
        self,
        f_min: float,
        c_min: float,
        eta: float = 1.0,
    ) -> None:
        self._validate_threshold(f_min, "f_min")
        self._validate_threshold(c_min, "c_min")
        if (
            isinstance(eta, bool)
            or not isinstance(eta, (int, float, np.integer, np.floating))
            or not np.isfinite(eta)
            or eta <= 0
        ):
            raise ValueError("eta має бути додатним скінченним числом.")

        self.f_min = float(f_min)
        self.c_min = float(c_min)
        self.eta = float(eta)
        self.rules_: tuple[Rule, ...] | None = None
        self.log_: tuple[CompressionLogEntry, ...] | None = None
        self.fidelity_: float | None = None
        self.coverage_: float | None = None
        self.fidelity_before_compression_: float | None = None
        self.coverage_before_compression_: float | None = None

    def compress(
        self,
        R: tuple[Rule, ...] | list[Rule],
        validation_data: tuple[ArrayLike, ArrayLike],
        *,
        output_dir: str | Path | None = None,
        selected_indices: Sequence[int] | None = None,
        attribute_names: Sequence[str] | None = None,
    ) -> tuple[CompressionLogEntry, ...]:
        """Спробувати вилучити надлишкові умови та правила до стаціонарності.

        Прийняті й відхилені спроби повертаються в порядку виконання.
        Остаточні правила та validation-метрики доступні через ``rules_``,
        ``fidelity_`` і ``coverage_``. Якщо передано ``output_dir``, остаточні
        правила записуються у ``rules.json``.
        """
        self.rules_ = None
        self.log_ = None
        self.fidelity_ = None
        self.coverage_ = None
        self.fidelity_before_compression_ = None
        self.coverage_before_compression_ = None

        rules = self._as_rules(R)
        features, targets = self._as_validation_data(validation_data)
        for value in features.flat:
            self._normalize(value, "Z_validation")
        for rule in rules:
            for condition in rule.conditions:
                if (
                    isinstance(condition[0], bool)
                    or not isinstance(condition[0], (int, np.integer))
                    or not 0 <= condition[0] < features.shape[1]
                ):
                    raise ValueError(
                        "Індекс ознаки в умові правила має бути в межах "
                        "кількості ознак Z_validation."
                    )
                self._normalize(condition[1], "R")
            self._normalize(rule.decision, "R")

        condition_masks: dict[tuple[int, Hashable], NDArray[np.bool_]] = {}

        def get_condition_mask(
            condition: tuple[int, Hashable],
        ) -> NDArray[np.bool_]:
            if condition not in condition_masks:
                condition_masks[condition] = self._condition_mask(features, condition)
            return condition_masks[condition]

        def get_rule_mask(rule: Rule) -> NDArray[np.bool_]:
            mask = np.ones(features.shape[0], dtype=np.bool_)
            for condition in rule.conditions:
                mask &= get_condition_mask(condition)
            return mask

        compressed = list(rules)
        log: list[CompressionLogEntry] = []
        rule_masks = tuple(get_rule_mask(rule) for rule in compressed)
        active_rules = (
            np.stack(rule_masks)
            if rule_masks
            else np.empty((0, features.shape[0]), dtype=np.bool_)
        )
        decision_codes, target_codes = self._encode_labels(compressed, targets)
        priorities = np.asarray(
            [len(rule.conditions) for rule in compressed],
            dtype=np.intp,
        ) # це масив де 1 елемент - кількість умов у 1 правилі
        rule_counts = np.zeros(
            (
                int(priorities.max()) + 1 if priorities.size else 1,
                int(max(decision_codes.max(initial=-1), target_codes.max(initial=-1)))
                + 1,
                features.shape[0],
            ),
            dtype=np.int32,
        )
        priority_totals = np.zeros(
            (rule_counts.shape[0], features.shape[0]),
            dtype=np.int32,
        )
        for rule_index, mask in enumerate(rule_masks):
            self._adjust_rule_counts(
                rule_counts,
                priority_totals,
                priorities[rule_index],
                decision_codes[rule_index],
                mask,
                1,
            )

        sample_indices = np.arange(features.shape[0])
        covered_samples, agreement_samples = self._sample_outcomes(
            rule_counts,
            priority_totals,
            target_codes,
            sample_indices,
        )
        covered_count = int(np.count_nonzero(covered_samples))
        agreement_count = int(np.count_nonzero(agreement_samples))

        # обрахунок F та C
        fidelity = agreement_count / covered_count if covered_count else 0.0
        coverage = covered_count / features.shape[0]
        self.fidelity_before_compression_ = fidelity
        self.coverage_before_compression_ = coverage

        condition_count = sum(priorities) # N_cond
        objective = float(condition_count + self.eta * len(compressed)) # цільова функція (те, що мінімізуємо)
        while True:
            changed = False

            for rule_index in range(len(compressed)): #цикл видалення умов
                condition_index = 0
                while condition_index < len(compressed[rule_index].conditions):
                    current = compressed[rule_index] # поточне правило
                    removed_condition = current.conditions[condition_index]
                    candidate_rule = Rule(
                        current.conditions[:condition_index]
                        + current.conditions[condition_index + 1 :],
                        current.decision,
                    ) # поточний кандидат
                    previous_mask = active_rules[rule_index].copy()
                    candidate_mask = get_rule_mask(candidate_rule)
                    affected_indices = np.flatnonzero(previous_mask | candidate_mask)
                    previous_covered = covered_samples[affected_indices].copy()
                    previous_agreements = agreement_samples[affected_indices].copy()
                    previous_priority = priorities[rule_index]
                    decision_code = decision_codes[rule_index]

                    candidate_priority = len(candidate_rule.conditions)
                    self._adjust_rule_counts(
                        rule_counts,
                        priority_totals,
                        previous_priority,
                        decision_code,
                        previous_mask,
                        -1,
                    )
                    self._adjust_rule_counts(
                        rule_counts,
                        priority_totals,
                        candidate_priority,
                        decision_code,
                        candidate_mask,
                        1,
                    )
                    active_rules[rule_index] = candidate_mask
                    priorities[rule_index] = candidate_priority
                    candidate_covered, candidate_agreements = self._sample_outcomes(
                        rule_counts,
                        priority_totals,
                        target_codes,
                        affected_indices,
                    )
                    new_covered_count = (
                        covered_count
                        - int(np.count_nonzero(previous_covered))
                        + int(np.count_nonzero(candidate_covered))
                    )
                    new_agreement_count = (
                        agreement_count
                        - int(np.count_nonzero(previous_agreements))
                        + int(np.count_nonzero(candidate_agreements))
                    )

                    # перерахунок F та C
                    new_fidelity = (
                        new_agreement_count / new_covered_count
                        if new_covered_count
                        else 0.0
                    )
                    new_coverage = new_covered_count / len(targets)
                    candidate_objective = float(
                        condition_count - 1 + self.eta * len(compressed)
                    )
                    accepted, reason = self._is_acceptable(
                        new_fidelity,
                        new_coverage,
                        candidate_objective,
                        objective,
                    )
                    log.append(
                        self._log_entry(
                            len(log) + 1,
                            "remove_condition",
                            rule_index,
                            removed_condition,
                            accepted,
                            fidelity,
                            new_fidelity,
                            coverage,
                            new_coverage,
                            objective,
                            candidate_objective,
                            reason,
                        )
                    )
                    if accepted:
                        compressed[rule_index] = candidate_rule
                        fidelity, coverage = new_fidelity, new_coverage
                        covered_count = new_covered_count
                        agreement_count = new_agreement_count
                        covered_samples[affected_indices] = candidate_covered
                        agreement_samples[affected_indices] = candidate_agreements
                        condition_count -= 1
                        objective = candidate_objective
                        changed = True
                    else:
                        self._adjust_rule_counts(
                            rule_counts,
                            priority_totals,
                            candidate_priority,
                            decision_code,
                            candidate_mask,
                            -1,
                        )
                        self._adjust_rule_counts(
                            rule_counts,
                            priority_totals,
                            previous_priority,
                            decision_code,
                            previous_mask,
                            1,
                        )
                        active_rules[rule_index] = previous_mask
                        priorities[rule_index] = previous_priority
                    if not accepted:
                        condition_index += 1

            rule_removed = False
            for rule_index, rule in enumerate(compressed):
                redundant_index = self._redundant_rule_index(
                    compressed, rule_index, active_rules
                )
                if redundant_index is None:
                    continue

                removed_rule = compressed[redundant_index]
                removed_mask = active_rules[redundant_index]
                affected_indices = np.flatnonzero(removed_mask)
                previous_covered = covered_samples[affected_indices].copy()
                previous_agreements = agreement_samples[affected_indices].copy()
                removed_priority = priorities[redundant_index]
                removed_decision = decision_codes[redundant_index]
                self._adjust_rule_counts(
                    rule_counts,
                    priority_totals,
                    removed_priority,
                    removed_decision,
                    removed_mask,
                    -1,
                )
                candidate_covered, candidate_agreements = self._sample_outcomes(
                    rule_counts,
                    priority_totals,
                    target_codes,
                    affected_indices,
                )
                new_covered_count = (
                    covered_count
                    - int(np.count_nonzero(previous_covered))
                    + int(np.count_nonzero(candidate_covered))
                )
                new_agreement_count = (
                    agreement_count
                    - int(np.count_nonzero(previous_agreements))
                    + int(np.count_nonzero(candidate_agreements))
                )
                new_fidelity = (
                    new_agreement_count / new_covered_count
                    if new_covered_count
                    else 0.0
                )
                new_coverage = new_covered_count / len(targets)
                candidate_objective = float(
                    condition_count
                    - len(removed_rule.conditions)
                    + self.eta * (len(compressed) - 1)
                )
                accepted, reason = self._is_acceptable(
                    new_fidelity,
                    new_coverage,
                    candidate_objective,
                    objective,
                )
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_redundant_rule",
                        redundant_index,
                        None,
                        accepted,
                        fidelity,
                        new_fidelity,
                        coverage,
                        new_coverage,
                        objective,
                        candidate_objective,
                        reason,
                    )
                )
                if accepted:
                    compressed.pop(redundant_index)
                    fidelity, coverage = new_fidelity, new_coverage
                    covered_count = new_covered_count
                    agreement_count = new_agreement_count
                    covered_samples[affected_indices] = candidate_covered
                    agreement_samples[affected_indices] = candidate_agreements
                    active_rules = np.delete(active_rules, redundant_index, axis=0)
                    priorities = np.delete(priorities, redundant_index)
                    decision_codes = np.delete(decision_codes, redundant_index)
                    condition_count -= len(removed_rule.conditions)
                    objective = candidate_objective
                    changed = True
                    rule_removed = True
                    break
                self._adjust_rule_counts(
                    rule_counts,
                    priority_totals,
                    removed_priority,
                    removed_decision,
                    removed_mask,
                    1,
                )

            if not changed:
                break
            if rule_removed:
                continue

        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            if selected_indices is None:
                selected_indices = tuple(range(features.shape[1]))

            def serialize_condition(
                feature_index: int,
                value: Hashable,
            ) -> dict[str, Any]:
                if not 0 <= feature_index < len(selected_indices):
                    raise ValueError("Індекс ознаки в умові виходить за межі списку.")
                attribute_index = int(selected_indices[feature_index])
                condition = {
                    "feature_index": feature_index,
                    "attribute_index": attribute_index,
                    "category": self._json_value(value),
                }
                if attribute_names is not None:
                    if not 0 <= attribute_index < len(attribute_names):
                        raise ValueError(
                            "Оригінальний індекс атрибута виходить за межі назв."
                        )
                    condition["attribute_name"] = attribute_names[attribute_index]
                return condition

            payload = {
                "rules": [
                    {
                        "conditions": [
                            serialize_condition(feature_index, value)
                            for feature_index, value in rule.conditions
                        ],
                        "decision": self._json_value(rule.decision),
                    }
                    for rule in compressed
                ]
            }
            (destination / "rules.json").write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

        self.rules_ = tuple(compressed)
        self.log_ = tuple(log)
        self.fidelity_ = fidelity
        self.coverage_ = coverage
        return self.log_

    @staticmethod
    def _validate_threshold(value: float, name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"{name} має бути скінченним числом у межах [0, 1].")

    @classmethod
    def _as_rules(cls, rules: tuple[Rule, ...] | list[Rule]) -> tuple[Rule, ...]:
        if not isinstance(rules, (tuple, list)):
            raise ValueError("R має бути послідовністю правил Rule.")
        for rule in rules:
            if not isinstance(rule, Rule):
                raise ValueError("Усі елементи R мають бути правилами Rule.")
            if not isinstance(rule.conditions, tuple):
                raise ValueError(
                    "Умови Rule мають бути кортежем пар (індекс, значення)."
                )
            for condition in rule.conditions:
                if not isinstance(condition, tuple) or len(condition) != 2:
                    raise ValueError(
                        "Умови Rule мають бути кортежем пар (індекс, значення)."
                    )
        return tuple(rules)

    @classmethod
    def _as_validation_data(
        cls,
        validation_data: tuple[ArrayLike, ArrayLike],
    ) -> tuple[NDArray[Any], tuple[Hashable, ...]]:
        if not isinstance(validation_data, tuple) or len(validation_data) != 2:
            raise ValueError(
                "validation_data має бути парою "
                "(Z_validation, y_model_validation)."
            )
        raw_features, raw_targets = validation_data
        features = np.asarray(raw_features)
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
            raise ValueError(
                "Z_validation має бути непорожньою двовимірною матрицею."
            )
        targets = np.asarray(raw_targets)
        if targets.ndim != 1 or targets.size != features.shape[0]:
            raise ValueError(
                "y_model_validation має містити один прогноз на кожен "
                "рядок Z_validation."
            )
        normalized_targets = tuple(
            cls._normalize(value, "y_model_validation") for value in targets
        )
        return features, normalized_targets

    @staticmethod
    def _normalize(value: Any, name: str) -> Hashable:
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or (
            isinstance(value, (float, np.floating)) and not np.isfinite(value)
        ):
            raise ValueError(
                f"{name} не має містити пропущені або нескінченні значення."
            )
        try:
            hash(value)
        except TypeError as error:
            raise ValueError(f"Значення {name} мають бути скалярними.") from error
        return value

    @staticmethod
    def _json_value(value: Any) -> Any:
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, tuple):
            return [RuleCompressor._json_value(item) for item in value]
        return value

    @staticmethod
    def _metrics(
        rules: list[Rule],
        patterns: tuple[tuple[Hashable, ...], ...],
        targets: tuple[Hashable, ...],
    ) -> tuple[float, float, tuple[NDArray[np.bool_], ...]]:
        features = np.asarray(patterns)
        active_rules = tuple(
            RuleCompressor._rule_mask(rule, features) for rule in rules
        )
        active_rule_matrix = (
            np.stack(active_rules)
            if active_rules
            else np.empty((0, len(targets)), dtype=np.bool_)
        )
        decision_codes, target_codes = RuleCompressor._encode_labels(rules, targets)
        fidelity, coverage = RuleCompressor._metrics_from_active_rules(
            rules, active_rule_matrix, decision_codes, target_codes
        )
        return fidelity, coverage, active_rules

    @staticmethod
    def _condition_mask(
        features: NDArray[Any],
        condition: tuple[int, Hashable],
    ) -> NDArray[np.bool_]:
        feature_index, value = condition
        column = features[:, feature_index]
        try:
            mask = np.asarray(np.equal(column, value), dtype=np.bool_)
        except (TypeError, ValueError):
            mask = np.asarray([item == value for item in column], dtype=np.bool_)
        if mask.shape != (features.shape[0],):
            mask = np.asarray([item == value for item in column], dtype=np.bool_)
        return mask

    @staticmethod
    def _rule_mask(
        rule: Rule,
        features: NDArray[Any],
    ) -> NDArray[np.bool_]:
        mask = np.ones(features.shape[0], dtype=np.bool_)
        for condition in rule.conditions:
            mask &= RuleCompressor._condition_mask(features, condition)
        return mask

    @staticmethod
    def _metrics_from_active_rules(
        rules: list[Rule],
        active_rules: NDArray[np.bool_],
        decision_codes: NDArray[np.intp],
        target_codes: NDArray[np.intp],
    ) -> tuple[float, float]:
        if not decision_codes.size:
            return 0.0, 0.0

        priorities = np.asarray(
            [len(rule.conditions) for rule in rules],
            dtype=np.intp,
        )
        decision_count = int(decision_codes.max(initial=-1)) + 1
        decision_presence = np.zeros(
            (
                int(priorities.max(initial=0)) + 1,
                decision_count,
                active_rules.shape[1],
            ),
            dtype=np.bool_,
        )
        for rule_index, active in enumerate(active_rules):
            decision_presence[
                priorities[rule_index], decision_codes[rule_index]
            ] |= active

        covered, agreements = RuleCompressor._sample_outcomes(
            decision_presence,
            np.any(decision_presence, axis=1).astype(np.int32),
            target_codes,
            np.arange(active_rules.shape[1]),
        )
        covered_count = int(np.count_nonzero(covered))
        agreement_count = int(np.count_nonzero(agreements))

        fidelity = agreement_count / covered_count if covered_count else 0.0
        coverage = covered_count / len(target_codes)
        return fidelity, coverage

    @staticmethod
    def _sample_outcomes(
        rule_counts: NDArray[np.int32],
        priority_totals: NDArray[np.int32],
        target_codes: NDArray[np.intp],
        sample_indices: NDArray[np.intp],
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        if sample_indices.size == 0:
            empty = np.empty(0, dtype=np.bool_)
            return empty, empty

        priority_values = np.arange(rule_counts.shape[0], dtype=np.intp)
        active_priorities = priority_totals[:, sample_indices] > 0
        has_active_rule = np.any(active_priorities, axis=0)
        active_decisions = np.any(
            np.take(rule_counts, sample_indices, axis=2) > 0,
            axis=0,
        )
        has_single_decision = np.count_nonzero(active_decisions, axis=0) == 1
        highest_priority = np.max(
            np.where(
                active_priorities,
                priority_values[:, np.newaxis],
                -1,
            ),
            axis=0,
        )
        selected_decisions = np.argmax(
            rule_counts[
                highest_priority[:, np.newaxis],
                np.arange(rule_counts.shape[1])[np.newaxis, :],
                sample_indices[:, np.newaxis],
            ]
            > 0,
            axis=1,
        )

        covered = has_active_rule & has_single_decision
        agreements = covered & (
            selected_decisions == target_codes[sample_indices]
        )
        return covered, agreements

    @staticmethod
    def _adjust_rule_counts(
        rule_counts: NDArray[np.int32],
        priority_totals: NDArray[np.int32],
        priority: int,
        decision: int,
        active_samples: NDArray[np.bool_],
        delta: int,
    ) -> None:
        rule_counts[priority, decision, active_samples] += delta
        priority_totals[priority, active_samples] += delta

    @staticmethod
    def _encode_labels(
        rules: list[Rule],
        targets: tuple[Hashable, ...],
    ) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
        label_codes: dict[Hashable, int] = {}

        def encode(
            values: tuple[Hashable, ...] | list[Hashable],
        ) -> NDArray[np.intp]:
            codes = np.empty(len(values), dtype=np.intp)
            for index, value in enumerate(values):
                if value not in label_codes:
                    label_codes[value] = len(label_codes)
                codes[index] = label_codes[value]
            return codes

        return (
            encode([rule.decision for rule in rules]),
            encode(targets),
        )

    def _is_acceptable(
        self,
        fidelity: float,
        coverage: float,
        objective_after: float,
        objective_before: float,
    ) -> tuple[bool, str]:
        if fidelity < self.f_min:
            return False, "Узгодженість нижча за f_min."
        if coverage < self.c_min:
            return False, "Покриття нижче за c_min."
        if objective_after >= objective_before:
            return False, "Цільова функція не зменшилася."
        return True, "Обмеження виконано, цільова функція зменшилася."

    @staticmethod
    def _log_entry(
        iteration: int,
        operation: str,
        rule_index: int,
        condition: tuple[int, Hashable] | None,
        accepted: bool,
        fidelity_before: float,
        fidelity_after: float,
        coverage_before: float,
        coverage_after: float,
        objective_before: float,
        objective_after: float,
        reason: str,
    ) -> CompressionLogEntry:
        return CompressionLogEntry(
            iteration=iteration,
            operation=operation,
            rule_index=rule_index,
            condition=condition,
            accepted=accepted,
            fidelity_before=fidelity_before,
            fidelity_after=fidelity_after,
            coverage_before=coverage_before,
            coverage_after=coverage_after,
            objective_before=objective_before,
            objective_after=objective_after,
            reason=reason,
        )

    @staticmethod
    def _redundant_rule_index(
        rules: list[Rule],
        rule_index: int,
        active_rules: NDArray[np.bool_],
    ) -> int | None:
        rule = rules[rule_index]
        if not np.any(active_rules[rule_index]):
            return rule_index

        condition_set = set(rule.conditions)
        for other_index, other in enumerate(rules):
            if other_index == rule_index or other.decision != rule.decision:
                continue
            if set(other.conditions).issubset(condition_set): # перевірка входження умов меншого правила до більшого (надлишковість)
                return rule_index
        return None