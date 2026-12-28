# Copyright 2026 The RLinf Authors.
# SPDX-License-Identifier: Apache-2.0

"""TP-aligned release decisions and atomic sequence-group migration for RLinf."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

from .dynamic import Binding
from .work import Layout

Group = TypeVar("Group")


def release(
    binding: Binding,
    layout: Layout,
    actor_dp: int,
    valid_dp: Sequence[int],
    reported: int,
    total: int,
    running: Sequence[int],
) -> int:
    """Recheck pre_process_impl reports and the current actor group capacity."""
    if not binding.ready or binding.arm not in ("L1", "L2-open", "L2-full"):
        raise ValueError("release requires admission")
    p = binding.score.schedule
    if (
        reported != total
        or total <= 0
        or actor_dp < 0
        or len(running) * layout.rollout_tp + actor_dp * layout.actor_tp != layout.world
        or len(running) <= p.keep
        or not p.early_flops
    ):
        raise ValueError("incomplete per-instance reports")
    if any(type(n) is not int or not 0 <= n <= layout.active_limit for n in running):
        raise ValueError("invalid service occupancy")
    projected = list(p.tail.counts) + [0] * (len(running) - p.keep)
    for _, src, dst in p.tail.moves:
        if not 0 <= dst < p.keep <= src < len(running):
            raise ValueError("retired or invalid rollout instance")
        projected[src] += 1
        projected[dst] -= 1
    if list(running) != projected or sum(running) > total:
        raise ValueError("live report disagrees with transition proposal")
    additional = (len(running) - p.keep) * layout.rollout_tp
    after = actor_dp + additional // layout.actor_tp
    if (
        (actor_dp and actor_dp not in valid_dp)
        or additional % layout.actor_tp
        or after not in valid_dp
        or after not in layout.actor_valid_dp
    ):
        raise ValueError("invalid incremental actor topology")
    return after


def assign(
    binding: Binding,
    recipients: Sequence[int],
    batches: Sequence[Group],
    members: Callable[[Group], Sequence[str]],
) -> list[list[Group]]:
    """Map original SeqGroupInfo objects to real receiver IDs without splitting."""
    if not binding.ready or binding.arm not in ("L1", "L2-open", "L2-full"):
        raise ValueError("keep the native sequential assignment")
    p = binding.score.schedule
    if sorted(recipients) != list(range(p.keep)):
        raise ValueError("recipient rank map changed")
    by_id = {uid: dst for uid, _, dst in p.tail.moves}
    if len(by_id) != len(p.tail.moves):
        raise ValueError("duplicate migration request")
    result: dict[int, list[Group]] = {r: [] for r in recipients}
    moved = set()
    for group in batches:
        ids = tuple(members(group))
        if (
            not ids
            or len(set(ids)) != len(ids)
            or moved.intersection(ids)
            or not set(ids) <= by_id.keys()
        ):
            raise ValueError("missing, unknown or duplicate sequence")
        targets = {by_id[i] for i in ids}
        if len(targets) != 1:
            raise ValueError("group spans destinations")
        result[targets.pop()].append(group)
        moved.update(ids)
    if moved != by_id.keys():
        raise ValueError("partially received batch")
    return [result[i] for i in recipients]
