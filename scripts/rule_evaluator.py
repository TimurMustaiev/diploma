"""Shared decision rules for resolving active production rules."""

from __future__ import annotations

from typing import Hashable, Sequence


def non_conflicting_active_rules(
    decisions: Sequence[Hashable],
    active_indices: Sequence[int],
) -> tuple[int, ...]:
    """Return active rules when their decisions do not conflict."""
    if not active_indices:
        return ()
    if len({decisions[index] for index in active_indices}) > 1:
        return ()
    return tuple(active_indices)
