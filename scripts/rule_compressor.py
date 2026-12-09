"""Стиснення продукційних правил із контролем validation-метрик."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import combinations, product
import json
from pathlib import Path
from typing import Any, Hashable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from scripts.rule_inducer import Rule
from scripts.rule_priority import select_rule_by_priority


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


@dataclass(frozen=True)
class RuleMetrics:
    """Метрики набору правил і сумарні характеристики його структури."""

    fidelity: float
    coverage: float
    active_rules: tuple[NDArray[np.bool_], ...]
    average_rule_length: float
    rule_count: int
    condition_count: int

    def __iter__(self):
        yield self.fidelity
        yield self.coverage
        yield self.active_rules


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
        self.priority_weights_: tuple[float, float, float] | None = None
        self.rule_priorities_: tuple[float, ...] | None = None
        self.selected_thresholds_: tuple[float, float] | None = None
        self.threshold_grid_results_: tuple[dict[str, float | int], ...] | None = None

    def compress(
        self,
        R: tuple[Rule, ...] | list[Rule],
        validation_data: tuple[ArrayLike, ArrayLike],
        *,
        train_data: tuple[ArrayLike, ArrayLike] | None = None,
        output_dir: str | Path | None = None,
        selected_indices: Sequence[int] | None = None,
        attribute_names: Sequence[str] | None = None,
        f_min_candidates: Sequence[float] | ArrayLike | None = None,
        c_min_candidates: Sequence[float] | ArrayLike | None = None,
    ) -> tuple[CompressionLogEntry, ...]:
        """Стиснути правила й, за потреби, підібрати пороги на валідаційній сітці."""
        if f_min_candidates is not None or c_min_candidates is not None:
            self.selected_thresholds_ = None
            self.threshold_grid_results_ = None
            default_grid = tuple(
                round(float(value), 2)
                for value in np.linspace(0.0, 1.0, 11)
            )
            f_candidates = self._validate_candidate_grid(
                f_min_candidates if f_min_candidates is not None else default_grid,
                "f_min_candidates",
            )
            c_candidates = self._validate_candidate_grid(
                c_min_candidates if c_min_candidates is not None else default_grid,
                "c_min_candidates",
            )
            grid_results: list[dict[str, float | int]] = []
            best_compressor: RuleCompressor | None = None
            best_key: tuple[float, float, float, float, float] | None = None

            for f_candidate in f_candidates:
                for c_candidate in c_candidates:
                    candidate_compressor = RuleCompressor(
                        f_min=f_candidate,
                        c_min=c_candidate,
                        eta=self.eta,
                    )
                    candidate_compressor.compress(
                        R,
                        validation_data,
                        train_data=train_data,
                        selected_indices=selected_indices,
                        attribute_names=attribute_names,
                    )
                    if (
                        candidate_compressor.rules_ is None
                        or candidate_compressor.fidelity_ is None
                        or candidate_compressor.coverage_ is None
                    ):
                        continue

                    condition_count = sum(
                        len(rule.conditions)
                        for rule in candidate_compressor.rules_
                    )
                    objective = float(
                        condition_count
                        + self.eta * len(candidate_compressor.rules_)
                    )
                    grid_results.append(
                        {
                            "f_min": f_candidate,
                            "c_min": c_candidate,
                            "fidelity": float(candidate_compressor.fidelity_),
                            "coverage": float(candidate_compressor.coverage_),
                            "objective": objective,
                            "rule_count": len(candidate_compressor.rules_),
                            "condition_count": condition_count,
                        }
                    )
                    selection_key = (
                        objective,
                        -float(candidate_compressor.fidelity_),
                        -float(candidate_compressor.coverage_),
                        f_candidate,
                        c_candidate,
                    )
                    if best_key is None or selection_key < best_key:
                        best_key = selection_key
                        best_compressor = candidate_compressor

            if best_compressor is None:
                raise RuntimeError(
                    "Не вдалося підібрати пороги на валідаційній сітці."
                )

            selected_f_min = best_compressor.f_min
            selected_c_min = best_compressor.c_min
            self.f_min = selected_f_min
            self.c_min = selected_c_min
            self.selected_thresholds_ = (selected_f_min, selected_c_min)
            self.threshold_grid_results_ = tuple(grid_results)
            return self._compress_impl(
                R,
                validation_data,
                train_data=train_data,
                output_dir=output_dir,
                selected_indices=selected_indices,
                attribute_names=attribute_names,
            )

        return self._compress_impl(
            R,
            validation_data,
            train_data=train_data,
            output_dir=output_dir,
            selected_indices=selected_indices,
            attribute_names=attribute_names,
        )

    def _compress_impl(
        self,
        R: tuple[Rule, ...] | list[Rule],
        validation_data: tuple[ArrayLike, ArrayLike],
        *,
        train_data: tuple[ArrayLike, ArrayLike] | None = None,
        output_dir: str | Path | None = None,
        selected_indices: Sequence[int] | None = None,
        attribute_names: Sequence[str] | None = None,
    ) -> tuple[CompressionLogEntry, ...]:
        """Спробувати вилучити надлишкові умови та правила до стаціонарності.

        Прийняті й відхилені спроби повертаються в порядку виконання.
        Остаточні правила та validation-метрики доступні через ``rules_``,
        ``fidelity_`` і ``coverage_``. Якщо передано ``output_dir``, остаточні
        правила записуються у ``rules.json``, а журнал спрощення —
        у ``compression_log.json``.
        Збережені для кожного правила ``coverage`` та ``fidelity``
        (узгодженість) обчислюються на ``train_data``, якщо його передано,
        або на validation-даних в іншому разі.
        Якщо передано ``train_data``, F_r і C_r для пріоритету обчислюються
        на навчальній вибірці; інакше використовуються validation-дані.
        """
        self.rules_ = None
        self.log_ = None
        self.fidelity_ = None
        self.coverage_ = None
        self.fidelity_before_compression_ = None
        self.coverage_before_compression_ = None
        self.priority_weights_ = None
        self.rule_priorities_ = None

        rules = self._as_rules(R)
        features, targets = self._as_validation_data(validation_data)

        if train_data is None:
            train_features, train_targets = features, targets
        else:
            train_features, train_targets = self._as_validation_data(train_data)
        if train_features.shape[1] != features.shape[1]:
            raise ValueError(
                "Z_train і Z_validation мають містити однакову кількість ознак."
            )
        for value in features.flat:
            self._normalize(value, "Z_validation")
        for value in train_features.flat:
            self._normalize(value, "Z_train")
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

        condition_masks: dict[tuple[int, Hashable], NDArray[np.uint8]] = {}

        def get_condition_mask(
            condition: tuple[int, Hashable],
        ) -> NDArray[np.uint8]:
            if condition not in condition_masks:
                condition_masks[condition] = np.packbits(
                    self._condition_mask(features, condition)
                )
            return condition_masks[condition]

        def get_rule_mask(rule: Rule) -> NDArray[np.bool_]:
            packed_mask = np.full(
                (features.shape[0] + 7) // 8,
                255,
                dtype=np.uint8,
            )
            for condition in rule.conditions:
                packed_mask &= get_condition_mask(condition)
            return np.unpackbits(
                packed_mask,
                count=features.shape[0],
            ).astype(np.bool_, copy=False)

        train_condition_masks: dict[
            tuple[int, Hashable],
            NDArray[np.uint8],
        ] = {}

        def get_train_condition_mask(
            condition: tuple[int, Hashable],
        ) -> NDArray[np.uint8]:
            if condition not in train_condition_masks:
                train_condition_masks[condition] = np.packbits(
                    self._condition_mask(
                        train_features,
                        condition,
                    )
                )
            return train_condition_masks[condition]

        def get_train_rule_mask(rule: Rule) -> NDArray[np.bool_]:
            packed_mask = np.full(
                (train_features.shape[0] + 7) // 8,
                255,
                dtype=np.uint8,
            )
            for condition in rule.conditions:
                packed_mask &= get_train_condition_mask(condition)
            return np.unpackbits(
                packed_mask,
                count=train_features.shape[0],
            ).astype(np.bool_, copy=False)

        compressed: list[Rule] = []
        duplicate_removals: list[tuple[int, tuple[int, Hashable]]] = []
        for rule_index, rule in enumerate(rules):
            unique_conditions: list[tuple[int, Hashable]] = []
            seen_conditions: set[tuple[int, Hashable]] = set()
            for condition in rule.conditions:
                if condition in seen_conditions:
                    duplicate_removals.append((rule_index, condition))
                    continue
                seen_conditions.add(condition)
                unique_conditions.append(condition)
            compressed.append(Rule(tuple(unique_conditions), rule.decision))
        log: list[CompressionLogEntry] = []
        rule_masks = tuple(get_rule_mask(rule) for rule in compressed)
        active_rules = (
            np.stack(rule_masks)
            if rule_masks
            else np.empty((0, features.shape[0]), dtype=np.bool_)
        )
        active_rule_indices_by_sample = [
            np.flatnonzero(active_rules[:, sample_index])
            for sample_index in range(features.shape[0])
        ]
        if train_features is features:
            train_active_rules = active_rules
        else:
            train_rule_masks = tuple(
                get_train_rule_mask(rule) for rule in compressed
            )
            train_active_rules = (
                np.stack(train_rule_masks)
                if train_rule_masks
                else np.empty((0, train_features.shape[0]), dtype=np.bool_)
            )
        decision_codes, target_codes = self._encode_labels(compressed, targets)
        label_codes = {
            rule.decision: int(decision_codes[index])
            for index, rule in enumerate(compressed)
        }

        def encode_decisions(candidate_rules: list[Rule]) -> NDArray[np.intp]:
            return np.asarray(
                [label_codes[rule.decision] for rule in candidate_rules],
                dtype=np.intp,
            )

        train_decision_codes = encode_decisions(compressed)
        train_target_codes = np.asarray(
            [
                label_codes[target]
                if target in label_codes
                else len(label_codes)
                for target in train_targets
            ],
            dtype=np.intp,
        )

        priority_length_max = max(
            (len(rule.conditions) for rule in compressed),
            default=1,
        )
        priority_weights = self._select_priority_weights(
            compressed,
            active_rules,
            decision_codes,
            target_codes,
            train_active_rules,
            train_decision_codes,
            train_target_codes,
        )
        self.priority_weights_ = priority_weights
        rule_priority_scores = self._rule_priority_scores(
            compressed,
            train_active_rules,
            train_decision_codes,
            train_target_codes,
            priority_weights,
            priority_length_max,
        )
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
            active_rules,
            rule_priority_scores,
            decision_codes,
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

        duplicate_count = len(duplicate_removals)
        if duplicate_count:
            original_objective = objective + duplicate_count
            for duplicate_number, (rule_index, condition) in enumerate(
                duplicate_removals,
                start=1,
            ):
                candidate_objective = original_objective - duplicate_number
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_duplicate_condition",
                        rule_index,
                        condition,
                        True,
                        fidelity,
                        fidelity,
                        coverage,
                        coverage,
                        original_objective - duplicate_number + 1,
                        candidate_objective,
                        "Дубльовану умову видалено до побудови validation-метрик.",
                    )
                )

        signature_index: dict[
            tuple[Hashable, frozenset[tuple[int, Hashable]]],
            set[int],
        ] = {}
        common_signature_index: dict[
            tuple[Hashable, frozenset[tuple[int, Hashable]]],
            set[int],
        ] = {}
        common_signature_variants: dict[
            tuple[Hashable, frozenset[tuple[int, Hashable]]],
            dict[tuple[int, Hashable], set[int]],
        ] = {}
        larger_signature_index: dict[
            tuple[Hashable, frozenset[tuple[int, Hashable]]],
            set[int],
        ] = {}

        def add_signature(
            index: dict[
                tuple[Hashable, frozenset[tuple[int, Hashable]]],
                set[int],
            ],
            key: tuple[Hashable, frozenset[tuple[int, Hashable]]],
            rule_index: int,
        ) -> None:
            index.setdefault(key, set()).add(rule_index)

        def remove_signature(
            index: dict[
                tuple[Hashable, frozenset[tuple[int, Hashable]]],
                set[int],
            ],
            key: tuple[Hashable, frozenset[tuple[int, Hashable]]],
            rule_index: int,
        ) -> None:
            matching_rules = index[key]
            matching_rules.remove(rule_index)
            if not matching_rules:
                del index[key]

        def index_rule(rule_index: int, rule: Rule) -> None:
            conditions = frozenset(rule.conditions)
            add_signature(
                signature_index,
                (rule.decision, conditions),
                rule_index,
            )
            for condition in conditions:
                common_signature = (
                    rule.decision,
                    conditions - {condition},
                )
                add_signature(
                    common_signature_index,
                    common_signature,
                    rule_index,
                )
                common_signature_variants.setdefault(
                    common_signature,
                    {},
                ).setdefault(condition, set()).add(rule_index)
            for first, second in combinations(conditions, 2):
                add_signature(
                    larger_signature_index,
                    (rule.decision, conditions - {first, second}),
                    rule_index,
                )

        def unindex_rule(rule_index: int, rule: Rule) -> None:
            conditions = frozenset(rule.conditions)
            remove_signature(
                signature_index,
                (rule.decision, conditions),
                rule_index,
            )
            for condition in conditions:
                common_signature = (
                    rule.decision,
                    conditions - {condition},
                )
                remove_signature(
                    common_signature_index,
                    common_signature,
                    rule_index,
                )
                variants = common_signature_variants[common_signature]
                matching_rules = variants[condition]
                matching_rules.remove(rule_index)
                if not matching_rules:
                    del variants[condition]
                if not variants:
                    del common_signature_variants[common_signature]
            for first, second in combinations(conditions, 2):
                remove_signature(
                    larger_signature_index,
                    (rule.decision, conditions - {first, second}),
                    rule_index,
                )

        def has_pending_merge(rule_index: int, rule: Rule) -> bool:
            conditions = frozenset(rule.conditions)
            for condition in conditions:
                variants = common_signature_variants.get(
                    (rule.decision, conditions - {condition}),
                    {},
                )
                for other_condition, matching_rule_ids in variants.items():
                    if other_condition == condition:
                        continue
                    if any(
                        matching_rule_id != rule_index
                        for matching_rule_id in matching_rule_ids
                    ):
                        return True

            for first, second in combinations(conditions, 2):
                matching_rules = signature_index.get(
                    (rule.decision, conditions - {first, second}),
                    (),
                )
                if any(index != rule_index for index in matching_rules):
                    return True

            larger_rules = larger_signature_index.get(
                (rule.decision, conditions),
                (),
            )
            return any(index != rule_index for index in larger_rules)

        for rule_index, rule in enumerate(compressed):
            index_rule(rule_index, rule)

        merge_pair_pending_cache: dict[
            int,
            tuple[tuple[tuple[int, Hashable], ...], bool],
        ] = {}

        def try_remove_condition(
            rule_index: int,
            condition_index: int,
            operation: str,
        ) -> bool:
            nonlocal covered_count
            nonlocal agreement_count
            nonlocal fidelity
            nonlocal coverage
            nonlocal condition_count
            nonlocal objective
            nonlocal changed
            nonlocal train_active_rules
            nonlocal rule_priority_scores

            current = compressed[rule_index]
            removed_condition = current.conditions[condition_index]
            previous_mask = active_rules[rule_index].copy()
            if not np.any(previous_mask):
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_condition",
                        rule_index,
                        removed_condition,
                        False,
                        fidelity,
                        fidelity,
                        coverage,
                        coverage,
                        objective,
                        objective,
                        "Правило є єдиним для свого класу.",
                    )
                )
                return False

            cached_merge_state = merge_pair_pending_cache.get(rule_index)
            if (
                cached_merge_state is None
                or cached_merge_state[0] != current.conditions
            ):
                merge_pair_pending = has_pending_merge(rule_index, current)
                merge_pair_pending_cache[rule_index] = (
                    current.conditions,
                    merge_pair_pending,
                )
            else:
                merge_pair_pending = cached_merge_state[1]
            if merge_pair_pending:
                candidate_objective = float(
                    condition_count - 1 + self.eta * len(compressed)
                )
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_condition",
                        rule_index,
                        removed_condition,
                        False,
                        fidelity,
                        fidelity,
                        coverage,
                        coverage,
                        objective,
                        candidate_objective,
                        "Умова зберігається до завершального об'єднання правил.",
                    )
                )
                return False

            candidate_rule = Rule(
                current.conditions[:condition_index]
                + current.conditions[condition_index + 1 :],
                current.decision,
            )
            if not candidate_rule.conditions:
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_condition",
                        rule_index,
                        removed_condition,
                        False,
                        fidelity,
                        fidelity,
                        coverage,
                        coverage,
                        objective,
                        objective,
                        "Правило не може залишитися без умов.",
                    )
                )
                return False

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
            candidate_train_active_mask = (
                get_rule_mask(candidate_rule)
                if train_features is features
                else get_train_rule_mask(candidate_rule)
            )
            candidate_priority_score = self._rule_priority_scores(
                [candidate_rule],
                candidate_train_active_mask[np.newaxis, :],
                train_decision_codes[rule_index : rule_index + 1],
                train_target_codes,
                priority_weights,
                priority_length_max,
            )[0]
            previous_priority_score = rule_priority_scores[rule_index]
            rule_priority_scores[rule_index] = candidate_priority_score
            candidate_active_indices_by_sample: dict[
                int,
                NDArray[np.intp],
            ] = {}
            candidate_covered = np.zeros(affected_indices.size, dtype=np.bool_)
            candidate_agreements = np.zeros(
                affected_indices.size,
                dtype=np.bool_,
            )
            for sample_position, sample_index in enumerate(affected_indices):
                sample_index_int = int(sample_index)
                active_indices = active_rule_indices_by_sample[sample_index_int]
                if previous_mask[sample_index] != candidate_mask[sample_index]:
                    if candidate_mask[sample_index]:
                        active_indices = np.append(active_indices, rule_index)
                    else:
                        active_indices = active_indices[
                            active_indices != rule_index
                        ]
                    candidate_active_indices_by_sample[sample_index_int] = (
                        active_indices
                    )
                winner, conflict = select_rule_by_priority(
                    active_indices,
                    rule_priority_scores,
                    decision_codes,
                )
                if winner is None or conflict:
                    continue
                candidate_covered[sample_position] = True
                candidate_agreements[sample_position] = (
                    decision_codes[winner] == target_codes[sample_index]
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
                    operation,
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
                unindex_rule(rule_index, current)
                compressed[rule_index] = candidate_rule
                index_rule(rule_index, candidate_rule)
                train_active_rules[rule_index] = candidate_train_active_mask
                for sample_index, active_indices in (
                    candidate_active_indices_by_sample.items()
                ):
                    active_rule_indices_by_sample[sample_index] = active_indices
                fidelity, coverage = new_fidelity, new_coverage
                covered_count = new_covered_count
                agreement_count = new_agreement_count
                covered_samples[affected_indices] = candidate_covered
                agreement_samples[affected_indices] = candidate_agreements
                condition_count -= 1
                objective = candidate_objective
                changed = True
                return True

            rule_priority_scores[rule_index] = previous_priority_score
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
            return False

        while True:
            changed = False
            merge_pair_pending_cache.clear()

            # 1. Видалення умов.
            for rule_index in range(len(compressed)): #цикл видалення умов
                condition_index = 0
                while condition_index < len(compressed[rule_index].conditions):
                    accepted = try_remove_condition(
                        rule_index,
                        condition_index,
                        "remove_condition",
                    )
                    if not accepted:
                        condition_index += 1

            if not changed:
                break
                break
            if rule_removed:
                continue

        # Завершальна фаза: об'єднання правил одного рішення.
        rule_ids = list(range(len(compressed)))
        active_rule_flags = np.any(active_rules, axis=1)

        def merge_candidate_indices(first_index: int) -> list[int]:
            first_rule = compressed[first_index]
            first_conditions = frozenset(first_rule.conditions)
            first_id = rule_ids[first_index]
            candidate_ids: set[int] = set()

            for condition in first_conditions:
                variants = common_signature_variants.get(
                    (first_rule.decision, first_conditions - {condition}),
                    {},
                )
                for other_condition, rule_ids_for_variant in variants.items():
                    if other_condition != condition:
                        candidate_ids.update(rule_ids_for_variant)
            for first_condition, second_condition in combinations(
                first_conditions,
                2,
            ):
                candidate_ids.update(
                    signature_index.get(
                        (
                            first_rule.decision,
                            first_conditions
                            - {first_condition, second_condition},
                        ),
                        (),
                    )
                )
            candidate_ids.update(
                larger_signature_index.get(
                    (first_rule.decision, first_conditions),
                    (),
                )
            )

            candidates: list[int] = []
            for candidate_id in sorted(candidate_ids):
                if candidate_id <= first_id:
                    continue
                second_index = bisect_left(rule_ids, candidate_id)
                second_rule = compressed[second_index]
                if not active_rule_flags[second_index]:
                    continue
                if (
                    len(
                        first_conditions
                        ^ frozenset(second_rule.conditions)
                    )
                    == 2
                ):
                    candidates.append(second_index)
            return candidates

        while True:
            merge_changed = False

            for first_index, first_rule in enumerate(compressed):
                if not active_rule_flags[first_index]:
                    continue
                for second_index in merge_candidate_indices(first_index):
                    second_rule = compressed[second_index]

                    first_conditions = set(first_rule.conditions)
                    second_conditions = set(second_rule.conditions)
                    common_conditions = first_conditions & second_conditions
                    merged_rule = Rule(
                        tuple(
                            condition
                            for condition in first_rule.conditions
                            if condition in common_conditions
                        ),
                        first_rule.decision,
                    )
                    merged_mask = get_rule_mask(merged_rule)
                    merged_train_mask = (
                        merged_mask
                        if train_features is features
                        else get_train_rule_mask(merged_rule)
                    )
                    merged_priority_score = self._rule_priority_scores(
                        [merged_rule],
                        merged_train_mask[np.newaxis, :],
                        decision_codes[first_index : first_index + 1],
                        train_target_codes,
                        priority_weights,
                        priority_length_max,
                    )[0]
                    candidate_priority_scores = np.delete(
                        rule_priority_scores,
                        second_index,
                    )
                    candidate_priority_scores[first_index] = (
                        merged_priority_score
                    )
                    candidate_decisions = np.delete(
                        decision_codes,
                        second_index,
                    )
                    candidate_priorities = np.delete(
                        priorities,
                        second_index,
                    )
                    candidate_priorities[first_index] = len(
                        merged_rule.conditions
                    )

                    affected_indices = np.flatnonzero(
                        active_rules[first_index]
                        | active_rules[second_index]
                        | merged_mask
                    )
                    candidate_covered = np.zeros(
                        affected_indices.size,
                        dtype=np.bool_,
                    )
                    candidate_agreements = np.zeros(
                        affected_indices.size,
                        dtype=np.bool_,
                    )
                    for sample_position, sample_index in enumerate(
                        affected_indices
                    ):
                        candidate_active_indices = [
                            int(active_rule_index)
                            - int(active_rule_index > second_index)
                            for active_rule_index in (
                                active_rule_indices_by_sample[
                                    int(sample_index)
                                ]
                            )
                            if active_rule_index
                            not in (first_index, second_index)
                        ]
                        if merged_mask[sample_index]:
                            candidate_active_indices.append(first_index)
                        winner, conflict = select_rule_by_priority(
                            candidate_active_indices,
                            candidate_priority_scores,
                            candidate_decisions,
                        )
                        if winner is None or conflict:
                            continue
                        candidate_covered[sample_position] = True
                        candidate_agreements[sample_position] = (
                            candidate_decisions[winner]
                            == target_codes[sample_index]
                        )
                    new_covered_count = int(
                        covered_count
                        - np.count_nonzero(covered_samples[affected_indices])
                        + np.count_nonzero(candidate_covered)
                    )
                    new_agreement_count = int(
                        agreement_count
                        - np.count_nonzero(agreement_samples[affected_indices])
                        + np.count_nonzero(candidate_agreements)
                    )
                    new_fidelity = (
                        new_agreement_count / new_covered_count
                        if new_covered_count
                        else 0.0
                    )
                    new_coverage = new_covered_count / len(targets)
                    candidate_condition_count = int(
                        candidate_priorities.sum()
                    )
                    candidate_objective = float(
                        candidate_condition_count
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
                            "merge_rules",
                            first_index,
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
                    if not accepted:
                        continue

                    first_id = rule_ids[first_index]
                    second_id = rule_ids[second_index]
                    unindex_rule(first_id, first_rule)
                    unindex_rule(second_id, second_rule)
                    self._adjust_rule_counts(
                        rule_counts,
                        priority_totals,
                        priorities[first_index],
                        decision_codes[first_index],
                        active_rules[first_index],
                        -1,
                    )
                    self._adjust_rule_counts(
                        rule_counts,
                        priority_totals,
                        priorities[second_index],
                        decision_codes[second_index],
                        active_rules[second_index],
                        -1,
                    )
                    self._adjust_rule_counts(
                        rule_counts,
                        priority_totals,
                        len(merged_rule.conditions),
                        decision_codes[first_index],
                        merged_mask,
                        1,
                    )
                    candidate_rules = compressed.copy()
                    candidate_rules[first_index] = merged_rule
                    candidate_rules.pop(second_index)
                    candidate_active_rules = np.concatenate(
                        (
                            active_rules[:first_index],
                            merged_mask[np.newaxis, :],
                            active_rules[first_index + 1 : second_index],
                            active_rules[second_index + 1 :],
                        ),
                        axis=0,
                    )
                    if train_features is features:
                        candidate_train_active_rules = candidate_active_rules
                    else:
                        candidate_train_active_rules = np.concatenate(
                            (
                                train_active_rules[:first_index],
                                merged_train_mask[np.newaxis, :],
                                train_active_rules[first_index + 1 : second_index],
                                train_active_rules[second_index + 1 :],
                            ),
                            axis=0,
                        )
                    for sample_index, active_rule_indices in enumerate(
                        active_rule_indices_by_sample
                    ):
                        updated_indices = active_rule_indices[
                            (active_rule_indices != first_index)
                            & (active_rule_indices != second_index)
                        ].copy()
                        updated_indices[updated_indices > second_index] -= 1
                        if merged_mask[sample_index]:
                            updated_indices = np.append(
                                updated_indices,
                                first_index,
                            )
                        active_rule_indices_by_sample[sample_index] = (
                            updated_indices
                        )
                    index_rule(first_id, merged_rule)
                    rule_ids.pop(second_index)
                    active_rule_flags = np.concatenate(
                        (
                            active_rule_flags[:first_index],
                            np.array([bool(np.any(merged_mask))]),
                            active_rule_flags[first_index + 1 : second_index],
                            active_rule_flags[second_index + 1 :],
                        )
                    )
                    compressed = candidate_rules
                    active_rules = candidate_active_rules
                    train_active_rules = candidate_train_active_rules
                    priorities = candidate_priorities
                    decision_codes = candidate_decisions
                    covered_samples[affected_indices] = candidate_covered
                    agreement_samples[affected_indices] = candidate_agreements
                    covered_count = new_covered_count
                    agreement_count = new_agreement_count
                    fidelity = new_fidelity
                    coverage = new_coverage
                    condition_count = candidate_condition_count
                    objective = candidate_objective
                    rule_priority_scores = candidate_priority_scores
                    merge_changed = True
                    break
                if merge_changed:
                    break

            if not merge_changed:
                break

        signature_index.clear()
        common_signature_index.clear()
        common_signature_variants.clear()
        larger_signature_index.clear()
        merge_pair_pending_cache.clear()

        # Видалення еквівалентних і вкладених правил виконується один раз
        # після спрощення умов та об'єднання.
        retained_rule_mask = np.ones(len(compressed), dtype=np.bool_)
        rule_condition_sets: dict[
            int,
            frozenset[tuple[int, Hashable]],
        ] = {}
        condition_postings: dict[
            tuple[Hashable, tuple[int, Hashable]],
            set[int],
        ] = {}
        empty_rule_ids: dict[Hashable, set[int]] = {}
        decision_rule_counts: dict[Hashable, int] = {}
        for rule_index, rule in enumerate(compressed):
            rule_id = rule_ids[rule_index]
            conditions = frozenset(rule.conditions)
            rule_condition_sets[rule_id] = conditions
            decision_rule_counts[rule.decision] = (
                decision_rule_counts.get(rule.decision, 0) + 1
            )
            if conditions:
                for condition in conditions:
                    condition_postings.setdefault(
                        (rule.decision, condition),
                        set(),
                    ).add(rule_id)
            else:
                empty_rule_ids.setdefault(rule.decision, set()).add(rule_id)

        def find_redundant_rule(rule_index: int) -> tuple[bool, bool]:
            if not np.any(active_rules[rule_index]):
                return True, False

            rule = compressed[rule_index]
            rule_id = rule_ids[rule_index]
            conditions = rule_condition_sets[rule_id]
            candidates = set(empty_rule_ids.get(rule.decision, ()))
            for condition in conditions:
                candidates.update(
                    condition_postings.get(
                        (rule.decision, condition),
                        (),
                    )
                )
            for candidate_id in sorted(candidates):
                if candidate_id == rule_id:
                    continue
                candidate_conditions = rule_condition_sets[candidate_id]
                if candidate_conditions <= conditions:
                    return True, candidate_conditions == conditions
            return False, False

        def unindex_redundant_rule(rule_index: int, rule: Rule) -> None:
            rule_id = rule_ids[rule_index]
            conditions = rule_condition_sets.pop(rule_id)
            decision_rule_counts[rule.decision] -= 1
            if conditions:
                for condition in conditions:
                    key = (rule.decision, condition)
                    matching_rules = condition_postings[key]
                    matching_rules.remove(rule_id)
                    if not matching_rules:
                        del condition_postings[key]
            else:
                matching_rules = empty_rule_ids[rule.decision]
                matching_rules.remove(rule_id)
                if not matching_rules:
                    del empty_rule_ids[rule.decision]

        rule_index = 0
        removed_rule_count = 0
        remaining_rule_count = len(compressed)
        while rule_index < len(compressed):
            is_redundant, is_equivalent = find_redundant_rule(rule_index)
            if not is_redundant:
                rule_index += 1
                continue

            removed_rule = compressed[rule_index]
            removed_mask = active_rules[rule_index]
            is_zero_coverage = not np.any(removed_mask)
            same_decision_count = decision_rule_counts[removed_rule.decision]
            if is_zero_coverage and same_decision_count == 1:
                log.append(
                    self._log_entry(
                        len(log) + 1,
                        "remove_redundant_rule",
                        rule_index - removed_rule_count,
                        None,
                        False,
                        fidelity,
                        fidelity,
                        coverage,
                        coverage,
                        objective,
                        objective,
                        "Правило є єдиним для свого класу.",
                    )
                )
                rule_index += 1
                continue

            affected_indices = np.flatnonzero(removed_mask)
            previous_covered = covered_samples[affected_indices].copy()
            previous_agreements = agreement_samples[affected_indices].copy()
            removed_priority = priorities[rule_index]
            removed_decision = decision_codes[rule_index]
            self._adjust_rule_counts(
                rule_counts,
                priority_totals,
                removed_priority,
                removed_decision,
                removed_mask,
                -1,
            )
            if is_zero_coverage or is_equivalent:
                candidate_covered = previous_covered
                candidate_agreements = previous_agreements
                new_covered_count = covered_count
                new_agreement_count = agreement_count
            else:
                candidate_covered = np.zeros(
                    affected_indices.size,
                    dtype=np.bool_,
                )
                candidate_agreements = np.zeros(
                    affected_indices.size,
                    dtype=np.bool_,
                )
                for sample_position, sample_index in enumerate(
                    affected_indices
                ):
                    candidate_active_indices = active_rule_indices_by_sample[
                        int(sample_index)
                    ]
                    candidate_active_indices = candidate_active_indices[
                        candidate_active_indices != rule_index
                    ]
                    winner, conflict = select_rule_by_priority(
                        candidate_active_indices,
                        rule_priority_scores,
                        decision_codes,
                    )
                    if winner is None or conflict:
                        continue
                    candidate_covered[sample_position] = True
                    candidate_agreements[sample_position] = (
                        decision_codes[winner] == target_codes[sample_index]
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
                + self.eta * (remaining_rule_count - 1)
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
                    rule_index - removed_rule_count,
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
            if not accepted:
                self._adjust_rule_counts(
                    rule_counts,
                    priority_totals,
                    removed_priority,
                    removed_decision,
                    removed_mask,
                    1,
                )
                rule_index += 1
                continue

            fidelity, coverage = new_fidelity, new_coverage
            covered_count = new_covered_count
            agreement_count = new_agreement_count
            covered_samples[affected_indices] = candidate_covered
            agreement_samples[affected_indices] = candidate_agreements
            for sample_index in affected_indices:
                sample_index_int = int(sample_index)
                active_rule_indices = active_rule_indices_by_sample[
                    sample_index_int
                ]
                active_rule_indices_by_sample[sample_index_int] = (
                    active_rule_indices[
                        active_rule_indices != rule_index
                    ]
                )
            active_rules[rule_index] = False
            train_active_rules[rule_index] = False
            retained_rule_mask[rule_index] = False
            unindex_redundant_rule(rule_index, removed_rule)
            remaining_rule_count -= 1
            condition_count -= len(removed_rule.conditions)
            objective = candidate_objective
            removed_rule_count += 1
            rule_index += 1

        compressed = [
            rule
            for rule_index, rule in enumerate(compressed)
            if retained_rule_mask[rule_index]
        ]
        active_rules = active_rules[retained_rule_mask]
        train_active_rules = train_active_rules[retained_rule_mask]
        priorities = priorities[retained_rule_mask]
        decision_codes = decision_codes[retained_rule_mask]
        rule_priority_scores = rule_priority_scores[retained_rule_mask]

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

            serialized_rules = []
            for rule_index, rule in enumerate(compressed):
                active_train_indices = np.flatnonzero(
                    train_active_rules[rule_index]
                )
                rule_fidelity = (
                    float(
                        sum(
                            train_targets[sample_index] == rule.decision
                            for sample_index in active_train_indices
                        )
                        / len(active_train_indices)
                    )
                    if active_train_indices.size
                    else 0.0
                )
                rule_coverage = float(
                    len(active_train_indices) / len(train_targets)
                )
                serialized_rules.append(
                    {
                        "conditions": [
                            serialize_condition(feature_index, value)
                            for feature_index, value in rule.conditions
                        ],
                        "decision": self._json_value(rule.decision),
                        "fidelity": rule_fidelity,
                        "coverage": rule_coverage,
                        "priority": float(rule_priority_scores[rule_index]),
                    }
                )

            payload = {
                "rules": serialized_rules,
                "priority_length_max": int(priority_length_max),
                "selected_indices": [
                    int(index) for index in selected_indices
                ],
            }
            if self.selected_thresholds_ is not None:
                payload["selected_thresholds"] = {
                    "f_min": self.selected_thresholds_[0],
                    "c_min": self.selected_thresholds_[1],
                }
            if self.threshold_grid_results_ is not None:
                payload["threshold_grid_results"] = [
                    dict(result) for result in self.threshold_grid_results_
                ]
            (destination / "rules.json").write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
            log_payload = {
                "compression_log": [
                    {
                        "iteration": entry.iteration,
                        "operation": entry.operation,
                        "rule_index": entry.rule_index,
                        "condition": (
                            serialize_condition(*entry.condition)
                            if entry.condition is not None
                            else None
                        ),
                        "accepted": entry.accepted,
                        "fidelity_before": entry.fidelity_before,
                        "fidelity_after": entry.fidelity_after,
                        "coverage_before": entry.coverage_before,
                        "coverage_after": entry.coverage_after,
                        "objective_before": entry.objective_before,
                        "objective_after": entry.objective_after,
                        "reason": entry.reason,
                    }
                    for entry in log
                ]
            }
            (destination / "compression_log.json").write_text(
                json.dumps(log_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        self.rules_ = tuple(compressed)
        self.log_ = tuple(log)
        self.fidelity_ = fidelity
        self.coverage_ = coverage
        self.rule_priorities_ = tuple(
            float(priority) for priority in rule_priority_scores
        )
        return self.log_

    @classmethod
    def _validate_candidate_grid(
        cls,
        candidates: Sequence[float] | ArrayLike,
        name: str,
    ) -> tuple[float, ...]:
        try:
            values = np.asarray(candidates, dtype=np.float64)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} має містити скінченні числа у межах [0, 1]."
            ) from error
        if values.ndim != 1 or values.size == 0:
            raise ValueError(f"{name} має бути непорожньою одновимірною сіткою.")

        validated: list[float] = []
        for value in values:
            cls._validate_threshold(float(value), name)
            rounded = round(float(value), 10)
            if rounded not in validated:
                validated.append(rounded)
        if not validated:
            raise ValueError(f"{name} має бути непорожньою сіткою.")
        return tuple(sorted(validated))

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
        *,
        rule_priorities: Sequence[float] | None = None,
    ) -> RuleMetrics:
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
            rules,
            active_rule_matrix,
            decision_codes,
            target_codes,
            rule_priorities=rule_priorities,
        )
        rule_lengths = [len(rule.conditions) for rule in rules]
        return RuleMetrics(
            fidelity=fidelity,
            coverage=coverage,
            active_rules=active_rules,
            average_rule_length=(
                float(np.mean(rule_lengths)) if rule_lengths else 0.0
            ),
            rule_count=len(rules),
            condition_count=sum(rule_lengths),
        )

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
        *,
        rule_priorities: Sequence[float] | None = None,
    ) -> tuple[float, float]:
        if not decision_codes.size:
            return 0.0, 0.0

        if rule_priorities is None:
            maximum_length = max(
                (len(rule.conditions) for rule in rules),
                default=1,
            )
            priority_scores = RuleCompressor._rule_priority_scores(
                rules,
                active_rules,
                decision_codes,
                target_codes,
                (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
                maximum_length,
            )
        else:
            priority_scores = np.asarray(rule_priorities, dtype=np.float64)
            if (
                priority_scores.shape != (len(rules),)
                or not np.isfinite(priority_scores).all()
            ):
                raise ValueError(
                    "rule_priorities має містити скінченний пріоритет для кожного правила."
                )

        if rule_priorities is None:
            covered = np.zeros(len(target_codes), dtype=np.bool_)
            agreements = np.zeros(len(target_codes), dtype=np.bool_)
            for sample_index in range(len(target_codes)):
                active_indices = np.flatnonzero(active_rules[:, sample_index])
                if active_indices.size == 0:
                    continue
                active_decisions = {
                    int(decision_codes[index]) for index in active_indices
                }
                active_lengths = {
                    len(rules[int(index)].conditions) for index in active_indices
                }
                if len(active_decisions) > 1 and len(active_lengths) == 1:
                    continue
                sample_covered, sample_agreements = (
                    RuleCompressor._sample_outcomes(
                        active_rules[:, sample_index : sample_index + 1],
                        priority_scores,
                        decision_codes,
                        target_codes[sample_index : sample_index + 1],
                        np.array([0], dtype=np.intp),
                    )
                )
                covered[sample_index] = bool(sample_covered[0])
                agreements[sample_index] = bool(sample_agreements[0])
        else:
            covered, agreements = RuleCompressor._sample_outcomes(
                active_rules,
                priority_scores,
                decision_codes,
                target_codes,
                np.arange(len(target_codes)),
            )
        covered_count = int(np.count_nonzero(covered))
        agreement_count = int(np.count_nonzero(agreements))
        fidelity = agreement_count / covered_count if covered_count else 0.0
        coverage = covered_count / len(target_codes)
        return fidelity, coverage

    @staticmethod
    def _rule_priority_scores(
        rules: list[Rule],
        active_rules: NDArray[np.bool_],
        decision_codes: NDArray[np.intp],
        target_codes: NDArray[np.intp],
        weights: tuple[float, float, float],
        maximum_length: int | None = None,
    ) -> NDArray[np.float64]:
        if not active_rules.size:
            return np.empty(0, dtype=np.float64)

        omega_fidelity, omega_coverage, omega_length = weights
        rule_lengths = np.asarray(
            [len(rule.conditions) for rule in rules],
            dtype=np.float64,
        )
        normalized_maximum_length = float(
            maximum_length
            if maximum_length is not None
            else rule_lengths.max(initial=0)
        )
        normalized_lengths = (
            rule_lengths / normalized_maximum_length
            if normalized_maximum_length > 0.0
            else np.zeros_like(rule_lengths)
        )

        scores = np.zeros(len(rules), dtype=np.float64)
        for rule_index, rule_active in enumerate(active_rules):
            covered_indices = np.flatnonzero(rule_active)
            coverage = (
                len(covered_indices) / len(target_codes)
                if target_codes.size
                else 0.0
            )
            fidelity = (
                float(
                    np.count_nonzero(
                        target_codes[covered_indices]
                        == decision_codes[rule_index]
                    )
                )
                / len(covered_indices)
                if covered_indices.size
                else 0.0
            )
            scores[rule_index] = (
                omega_fidelity * fidelity
                + omega_coverage * coverage
                - omega_length * normalized_lengths[rule_index]
            )
        return scores

    def _select_priority_weights(
        self,
        rules: list[Rule],
        validation_active_rules: NDArray[np.bool_],
        validation_decision_codes: NDArray[np.intp],
        validation_target_codes: NDArray[np.intp],
        train_active_rules: NDArray[np.bool_],
        train_decision_codes: NDArray[np.intp],
        train_target_codes: NDArray[np.intp],
    ) -> tuple[float, float, float]:
        if not rules:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

        denominator = 10
        best_weights: tuple[float, float, float] | None = None
        best_score = (-np.inf, -np.inf, -np.inf)
        for fidelity_units, coverage_units in product(
            range(denominator + 1),
            repeat=2,
        ):
            length_units = denominator - fidelity_units - coverage_units
            if length_units < 0:
                continue

            weights = (
                fidelity_units / denominator,
                coverage_units / denominator,
                length_units / denominator,
            )
            rule_scores = self._rule_priority_scores(
                rules,
                train_active_rules,
                train_decision_codes,
                train_target_codes,
                weights,
            )

            covered = np.zeros(validation_target_codes.shape, dtype=np.bool_)
            agreements = np.zeros(
                validation_target_codes.shape,
                dtype=np.bool_,
            )
            for sample_index in range(validation_target_codes.size):
                active_rule_indices = np.flatnonzero(
                    validation_active_rules[:, sample_index]
                )
                if active_rule_indices.size == 0:
                    continue
                covered[sample_index] = True
                winner = max(
                    (int(rule_index) for rule_index in active_rule_indices),
                    key=lambda rule_index: (
                        float(rule_scores[rule_index]),
                        -rule_index,
                    ),
                )
                agreements[sample_index] = (
                    validation_decision_codes[winner]
                    == validation_target_codes[sample_index]
                )

            covered_count = int(np.count_nonzero(covered))
            agreement_count = int(np.count_nonzero(agreements))
            fidelity = (
                agreement_count / covered_count
                if covered_count
                else 0.0
            )
            coverage = (
                covered_count / len(validation_target_codes)
                if validation_target_codes.size
                else 0.0
            )
            average_rule_length = float(
                np.mean(
                    [len(rule.conditions) for rule in rules]
                )
            )
            score = (
                fidelity,
                coverage,
                -average_rule_length,
            )
            if score > best_score:
                best_weights = weights
                best_score = score

        if best_weights is None:
            raise RuntimeError(
                "Не вдалося підібрати ваги пріоритету на валідаційній сітці."
            )
        return best_weights

    @staticmethod
    def _sample_outcomes(
        active_rules: NDArray[np.bool_],
        rule_priority_scores: NDArray[np.float64],
        decision_codes: NDArray[np.intp],
        target_codes: NDArray[np.intp],
        sample_indices: NDArray[np.intp],
    ) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        if sample_indices.size == 0:
            empty = np.empty(0, dtype=np.bool_)
            return empty, empty

        covered = np.zeros(sample_indices.size, dtype=np.bool_)
        agreements = np.zeros(sample_indices.size, dtype=np.bool_)
        for sample_position, sample_index in enumerate(sample_indices):
            active_rule_indices = np.flatnonzero(active_rules[:, sample_index])
            winner, conflict = select_rule_by_priority(
                active_rule_indices,
                rule_priority_scores,
                decision_codes,
            )
            if winner is None or conflict:
                continue
            covered[sample_position] = True
            agreements[sample_position] = (
                decision_codes[winner] == target_codes[sample_index]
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
