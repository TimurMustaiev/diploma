"""Shared decision rules for resolving active production rules."""

from __future__ import annotations

from typing import Hashable, Sequence


def has_ambiguous_active_rules(
    priorities: Sequence[int],
    decisions: Sequence[Hashable],
    active_indices: Sequence[int],
) -> bool:
    if not active_indices:
        return False

    highest_priority = max(priorities[index] for index in active_indices)
    close_priority_decisions = {
        decisions[index]
        for index in active_indices
        if highest_priority - priorities[index] <= 1
    }
    return len(close_priority_decisions) > 1
