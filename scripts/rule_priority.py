"""Shared selection policy for active rule predictions."""

from __future__ import annotations

from math import isclose
from typing import Hashable, Sequence


def select_rule_by_priority(
    active_indices: Sequence[int],
    priorities: Sequence[float],
    decisions: Sequence[Hashable],
) -> tuple[int | None, bool]:
    if len(active_indices) == 0:
        return None, False

    top_priority = max(float(priorities[index]) for index in active_indices)
    top_indices = tuple(
        index
        for index in active_indices
        if isclose(
            float(priorities[index]),
            top_priority,
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    )
    top_decisions = {decisions[index] for index in top_indices}
    if len(top_decisions) > 1:
        return None, True
    return min(top_indices), False
