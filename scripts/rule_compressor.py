"""Стиснення продукційних правил із контролем validation-метрик."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Hashable

import numpy as np
from numpy.typing import ArrayLike, NDArray

from scripts.rule_evaluator import has_ambiguous_active_rules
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
        f_min: float = 0.95,
        c_min: float = 0.95,
        eta: float = 1.0,
        validation_margin: float | None = None,
    ) -> None:
        self._validate_threshold(f_min, "f_min")
        self._validate_threshold(c_min, "c_min")
        if validation_margin is not None:
            self._validate_threshold(validation_margin, "validation_margin")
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
        self.validation_margin = (
            None if validation_margin is None else float(validation_margin)
        )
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
        patterns = tuple(
            tuple(self._normalize(value, "Z_validation") for value in sample)
            for sample in features
        )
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

        compressed = list(rules)
        log: list[CompressionLogEntry] = []
        fidelity, coverage, active_rules = self._metrics(
            compressed, patterns, targets
        )
        self.fidelity_before_compression_ = fidelity
        self.coverage_before_compression_ = coverage
        if self.validation_margin is not None:
            self.f_min = max(0.0, fidelity - self.validation_margin)
            self.c_min = max(0.0, coverage - self.validation_margin)

        while True:
            changed = False

            for rule_index in range(len(compressed)):
                condition_index = 0
                while condition_index < len(compressed[rule_index].conditions):
                    current = compressed[rule_index]
                    removed_condition = current.conditions[condition_index]
                    candidate_rule = Rule(
                        current.conditions[:condition_index]
                        + current.conditions[condition_index + 1 :],
                        current.decision,
                    )
                    candidate_rules = list(compressed)
                    candidate_rules[rule_index] = candidate_rule
                    new_fidelity, new_coverage, new_active = self._metrics(
                        candidate_rules, patterns, targets
                    )
                    accepted, reason = self._is_acceptable(
                        new_fidelity,
                        new_coverage,
                        self._objective(candidate_rules),
                        self._objective(compressed),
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
                            self._objective(compressed),
                            self._objective(candidate_rules),
                            reason,
                        )
                    )
                    if accepted:
                        compressed = candidate_rules
                        fidelity, coverage, active_rules = (
                            new_fidelity,
                            new_coverage,
                            new_active,
                        )
                        changed = True
                    else:
                        condition_index += 1

            rule_removed = False
            for rule_index, rule in enumerate(compressed):
                redundant_index = self._redundant_rule_index(
                    compressed, rule_index, active_rules
                )
                if redundant_index is None:
                    continue

                candidate_rules = list(compressed)
                del candidate_rules[redundant_index]
                new_fidelity, new_coverage, new_active = self._metrics(
                    candidate_rules, patterns, targets
                )
                accepted, reason = self._is_acceptable(
                    new_fidelity,
                    new_coverage,
                    self._objective(candidate_rules),
                    self._objective(compressed),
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
                        self._objective(compressed),
                        self._objective(candidate_rules),
                        reason,
                    )
                )
                if accepted:
                    compressed = candidate_rules
                    fidelity, coverage, active_rules = (
                        new_fidelity,
                        new_coverage,
                        new_active,
                    )
                    changed = True
                    rule_removed = True
                    break

            if not changed:
                break
            if rule_removed:
                continue

        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            payload = {
                "rules": [
                    {
                        "conditions": [
                            [feature_index, self._json_value(value)]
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
        active_rules: list[NDArray[np.bool_]] = []
        for rule in rules:
            mask = np.ones(len(patterns), dtype=np.bool_)
            for feature_index, value in rule.conditions:
                mask &= np.asarray(
                    [pattern[feature_index] == value for pattern in patterns],
                    dtype=np.bool_,
                )
            active_rules.append(mask)

        covered = 0
        agreements = 0
        priorities = tuple(len(rule.conditions) for rule in rules)
        decisions = tuple(rule.decision for rule in rules)
        for sample_index, target in enumerate(targets):
            active_indices = tuple(
                rule_index
                for rule_index, mask in enumerate(active_rules)
                if mask[sample_index]
            )
            if not active_indices or has_ambiguous_active_rules(
                priorities, decisions, active_indices
            ):
                continue

            highest_priority_rule = max(
                active_indices, key=lambda index: priorities[index]
            )
            covered += 1
            agreements += int(decisions[highest_priority_rule] == target)

        fidelity = agreements / covered if covered else 0.0
        coverage = covered / len(patterns)
        return fidelity, coverage, tuple(active_rules)

    def _objective(self, rules: list[Rule]) -> float:
        # Формула (2.15): мінімізуємо число умов плюс eta, помножене на число правил.
        condition_count = sum(len(rule.conditions) for rule in rules)
        return float(condition_count + self.eta * len(rules))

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
        active_rules: tuple[NDArray[np.bool_], ...],
    ) -> int | None:
        rule = rules[rule_index]
        if not np.any(active_rules[rule_index]):
            return rule_index

        condition_set = set(rule.conditions)
        for other_index, other in enumerate(rules):
            if other_index == rule_index or other.decision != rule.decision:
                continue
            if set(other.conditions).issubset(condition_set):
                return rule_index
        return None