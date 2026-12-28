# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Workload- and frequency-aware model of RLinf's dynamic rollout/actor handover.

One global step of ``rlinf.workers.dynamic_scheduler`` hands GPUs from the
rollout pool to the actor part-way through the step: the scheduler waits for
rollout to drain, migrates the unfinished sequence groups onto the surviving
instances, and lets the actor train on the released GPUs while that tail keeps
decoding. This module reproduces that handover and compares the upstream
decisions with workload-aware ones.

Three upstream decisions are modeled as written:

* ``RolloutManager.pre_process_impl`` triggers the handover when ``running_tasks``
  falls to the hardcoded ``rollout_total_tasks // 2``, which counts requests and
  ignores how much decoding each one still owes.
* ``migrate_policy`` floors the surviving instance count at
  ``ceil(running_tasks / max_running_requests)`` and
  ``find_release_instance_num_needed`` then walks ``actor_valid_dp_sizes`` for
  the largest TP-aligned DP jump that fits. The walk is reused here unchanged;
  only the floor it is given differs.
* ``_assign_sequences_sequential`` fills migrate-in instances in order until each
  reaches ``running_tasks // n_instances`` aborted sequences, the
  ``# TODO(balance_batches)`` the class docstring records. Counting aborted
  sequences treats a group with a few tokens left and one with thousands as
  equal, so a skewed tail lands on one instance.

The ClockStrider strategy replaces each with its token- and KV-aware form,
keeping the same TP alignment, and then picks an SM clock per phase. Arms reuse
:class:`~rlinf.clockstrider.spatial_planner.Arm` and its capability table, so
``Native`` and ``L1`` emit no MHz locks while ``L2``, ``L1+L2`` and
``ClosedLoop`` do.

Where the token-aware release stops paying: a tail dominated by one very long
sequence group cannot be split, so no assignment shortens it. Keeping more
instances alive to decode it then costs energy without buying time, and on a
part with a high idle floor the step energy can come out above the upstream
plan's. The rules here are not clamped to hide that; measure before assuming a
skew is mild enough.

The fixture builders at the end of this module synthesize workloads for tests
and dry runs. They are not hardware measurements.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from rlinf.clockstrider.async_dvfs import transition_energy_j
from rlinf.clockstrider.closed_loop import (
    ClockTargets,
    ClosedLoopController,
    Phase,
    StageSample,
)
from rlinf.clockstrider.cost_model import (
    Calibration,
    FrequencyAwareCostModel,
    Stage,
)
from rlinf.clockstrider.spatial_planner import Arm


class TransitionPhase(Enum):
    """The phases one dynamic handover runs through.

    ``MIGRATE`` is serialized: the sequence groups move before either pool can
    proceed. ``ROLLOUT_TAIL`` and ``TRAIN`` then overlap, which is the point of
    the dynamic scheduler, so the step time is the migrate phase plus whichever
    of the two finishes last.
    """

    MIGRATE = "migrate"
    ROLLOUT_TAIL = "rollout_tail"
    TRAIN = "train"

    @property
    def stage(self) -> Stage:
        """The calibrated stage curve this phase's clock sensitivity rides.

        The migrate phase moves KV blocks over the interconnect, so it tracks
        the bandwidth-bound rollout curve rather than the training one.
        """
        return Stage.TRAIN if self is TransitionPhase.TRAIN else Stage.ROLLOUT

    @property
    def is_concurrent(self) -> bool:
        """Whether the phase overlaps the other pool instead of blocking it."""
        return self is not TransitionPhase.MIGRATE


class TransitionRule(Enum):
    """How the scheduler decides the handover is due."""

    COUNT_HALF = "count_half"
    TOKEN_KV_AWARE = "token_kv_aware"


class ReleaseRule(Enum):
    """How the scheduler floors the number of surviving rollout instances."""

    REQUEST_COUNT = "request_count"
    TOKEN_KV_MAKESPAN = "token_kv_makespan"


class MigrationAlgo(Enum):
    """How migrated sequence groups are spread over the surviving instances."""

    SEQUENTIAL = "sequential"
    LPT = "lpt"


@dataclass(frozen=True)
class SeqGroupWork:
    """One migration unit, carrying what ``SeqGroupInfo`` costs to finish.

    Upstream migrates ``SeqGroupInfo`` objects and balances on ``num_aborted``.
    The work that actually lands on the receiving instance is the decode tokens
    those aborted sequences still owe and the KV they occupy.

    Attributes:
        group_id: Identifier of the sequence group, ``SeqGroupInfo.id``.
        num_aborted: Aborted sequences to re-roll, ``SeqGroupInfo.num_aborted``.
        remaining_tokens: Decode tokens the aborted sequences still owe.
        kv_tokens: KV-cache tokens the group occupies on its host instance.
    """

    group_id: int
    num_aborted: int
    remaining_tokens: int
    kv_tokens: int


@dataclass(frozen=True)
class RolloutInstanceReport:
    """One instance's state, as ``RolloutManager.report`` collects it.

    Attributes:
        instance_id: Rollout instance index.
        running_tasks: Sequences the instance is still decoding.
        remaining_tokens: Decode tokens those sequences still owe.
        kv_tokens: KV-cache tokens the instance currently holds.
    """

    instance_id: int
    running_tasks: int
    remaining_tokens: int
    kv_tokens: int


@dataclass(frozen=True)
class DrainSample:
    """One probe of rollout drain progress between ``report`` calls.

    Attributes:
        step: Probe index inside the drain loop.
        total_tasks: Tasks dispatched so far, ``RolloutReport.total_tasks``.
        running_tasks: Tasks still decoding.
        remaining_tokens: Decode tokens the running tasks still owe.
        kv_tokens: KV-cache tokens held across the pool.
    """

    step: int
    total_tasks: int
    running_tasks: int
    remaining_tokens: int
    kv_tokens: int


@dataclass(frozen=True)
class SchedulerTopology:
    """TP-aligned pools, as ``DynamicSchedulerState`` records them.

    Attributes:
        rollout_instances: Live rollout instances before the handover.
        rollout_mp_size: Model-parallel width of one rollout instance.
        actor_mp_size: Model-parallel width of one actor replica.
        actor_dp_size: Actor data-parallel size before the handover.
        actor_valid_dp_sizes: DP sizes the actor may jump to, ascending, as
            ``get_valid_dp_sizes`` returns them.
    """

    rollout_instances: int
    rollout_mp_size: int
    actor_mp_size: int
    actor_dp_size: int
    actor_valid_dp_sizes: tuple[int, ...]

    def __post_init__(self) -> None:
        """Check the pools are TP-aligned and the current DP size is valid."""
        if self.rollout_instances < 1 or self.rollout_mp_size < 1:
            raise ValueError(
                f"rollout pool must be non-empty, got {self.rollout_instances} "
                f"instances of width {self.rollout_mp_size}"
            )
        if self.actor_dp_size not in self.actor_valid_dp_sizes:
            raise ValueError(
                f"actor_dp_size {self.actor_dp_size} is not in "
                f"actor_valid_dp_sizes {self.actor_valid_dp_sizes}"
            )
        if list(self.actor_valid_dp_sizes) != sorted(set(self.actor_valid_dp_sizes)):
            raise ValueError(
                f"actor_valid_dp_sizes must be ascending and unique, got "
                f"{self.actor_valid_dp_sizes}"
            )

    @property
    def rollout_gpus(self) -> int:
        """GPUs the rollout pool holds before the handover."""
        return self.rollout_instances * self.rollout_mp_size

    @property
    def actor_gpus(self) -> int:
        """GPUs the actor pool holds before the handover."""
        return self.actor_dp_size * self.actor_mp_size


@dataclass(frozen=True)
class TransitionWorkload:
    """One global step's rollout state and the throughputs it is costed with.

    Attributes:
        rollout_total_tasks: ``group_size * rollout_batch_size``, the tasks the
            step dispatches.
        max_running_requests: ``rollout.max_running_requests``, the concurrent
            sequences one instance accepts.
        kv_token_budget: KV-cache tokens one instance can hold.
        drain: Drain probes, earliest first.
        reports: Per-instance state at the moment the handover fires.
        migrating: Sequence groups the migrate-out instances hand over.
        train_tokens: Tokens the actor's training phase consumes this step.
        rollout_tokens_per_ms: Decode tokens one rollout instance retires per
            millisecond at the boost clock.
        train_tokens_per_ms: Tokens one actor GPU trains on per millisecond at
            the boost clock.
        kv_tokens_per_ms: KV tokens the interconnect moves per millisecond.
    """

    rollout_total_tasks: int
    max_running_requests: int
    kv_token_budget: int
    drain: tuple[DrainSample, ...]
    reports: tuple[RolloutInstanceReport, ...]
    migrating: tuple[SeqGroupWork, ...]
    train_tokens: int
    rollout_tokens_per_ms: float
    train_tokens_per_ms: float
    kv_tokens_per_ms: float

    def __post_init__(self) -> None:
        """Check the workload is complete enough to plan a handover from."""
        if not self.drain:
            raise ValueError("a workload needs at least one drain probe, got 0")
        if not self.reports:
            raise ValueError("a workload needs at least one instance report, got 0")
        for name in (
            "rollout_tokens_per_ms",
            "train_tokens_per_ms",
            "kv_tokens_per_ms",
        ):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.kv_token_budget < 1 or self.max_running_requests < 1:
            raise ValueError(
                f"kv_token_budget and max_running_requests must be positive, got "
                f"{self.kv_token_budget} and {self.max_running_requests}"
            )

    @property
    def migrating_tokens(self) -> int:
        """Decode tokens the migrated groups still owe."""
        return sum(group.remaining_tokens for group in self.migrating)

    @property
    def migrating_kv_tokens(self) -> int:
        """KV tokens the migrate phase moves over the interconnect."""
        return sum(group.kv_tokens for group in self.migrating)

    @property
    def migrating_tasks(self) -> int:
        """Aborted sequences the migrated groups carry."""
        return sum(group.num_aborted for group in self.migrating)


@dataclass(frozen=True)
class TransitionDecision:
    """When the handover fires, and on which rule.

    Attributes:
        rule: Which rule picked the probe.
        step: Drain probe the handover fires on.
        running_tasks: Tasks still decoding at that probe.
        remaining_tokens: Decode tokens still owed at that probe.
        threshold: The value the rule compared against.
    """

    rule: TransitionRule
    step: int
    running_tasks: int
    remaining_tokens: int
    threshold: float


@dataclass(frozen=True)
class ReleasePlan:
    """How many rollout instances retire, and where the actor's DP size lands.

    Attributes:
        rule: Which rule set the surviving-instance floor.
        min_instance_num: The floor the rule produced.
        released_instance_num: Instances the handover retires.
        actor_dp_size: DP size the actor jumps to, from
            ``actor_valid_dp_sizes``.
        released_gpu_num: GPUs the retiring instances free.
    """

    rule: ReleaseRule
    min_instance_num: int
    released_instance_num: int
    actor_dp_size: int
    released_gpu_num: int


@dataclass(frozen=True)
class MigrationAssignment:
    """Where each migrated sequence group landed, and what that costs.

    Attributes:
        algo: Which assignment rule produced it.
        instance_ids: Migrate-in instances, in the order they were offered
            groups.
        assigned: Groups each instance received, aligned with ``instance_ids``.
        loads: Decode tokens each instance owes afterwards, its own plus what
            it received.
        task_loads: Running sequences each instance owes afterwards.
    """

    algo: MigrationAlgo
    instance_ids: tuple[int, ...]
    assigned: tuple[tuple[SeqGroupWork, ...], ...]
    loads: tuple[int, ...]
    task_loads: tuple[int, ...]

    @property
    def makespan_tokens(self) -> int:
        """Decode tokens the slowest instance owes, which sets the tail length."""
        return max(self.loads)

    @property
    def mean_load_tokens(self) -> float:
        """Decode tokens the instances owe on average."""
        return math.fsum(self.loads) / len(self.loads)

    @property
    def imbalance_pct(self) -> float:
        """How far the slowest instance runs past the average, as a percentage."""
        mean = self.mean_load_tokens
        return 0.0 if mean == 0.0 else 100.0 * (self.makespan_tokens / mean - 1.0)

    @property
    def assigned_group_ids(self) -> frozenset[int]:
        """Every group the assignment placed, for conservation checks."""
        return frozenset(group.group_id for groups in self.assigned for group in groups)


@dataclass(frozen=True)
class PhasePlan:
    """One phase's clock, duration and energy.

    Attributes:
        phase: Which phase.
        n_gpus: GPUs the phase runs on.
        mhz: SM clock locked for it, ``0`` meaning unlocked.
        duration_ms: How long it takes at that clock.
        power_w: Pool power while it runs.
    """

    phase: TransitionPhase
    n_gpus: int
    mhz: int
    duration_ms: float
    power_w: float

    @property
    def energy_j(self) -> float:
        """Joules the phase draws."""
        return self.power_w * self.duration_ms / 1000.0

    def as_dict(self) -> dict[str, object]:
        """Return the phase as JSON-serializable fields.

        Returns:
            A mapping of the clock, duration, power and energy.
        """
        return {
            "phase": self.phase.value,
            "n_gpus": self.n_gpus,
            "mhz": self.mhz,
            "duration_ms": self.duration_ms,
            "power_w": self.power_w,
            "energy_j": self.energy_j,
        }


@dataclass(frozen=True)
class TransitionPlan:
    """One arm's whole handover: the decisions, the clocks, and the cost.

    Attributes:
        arm: The arm this plan belongs to.
        decision: When the handover fired.
        release: How many instances retired and where the actor DP size landed.
        assignment: Where the migrated groups landed.
        phases: One entry per phase, migrate first.
        switch_energy_j: Energy of the clock changes between phases.
        idle_j: Energy the pool that finishes first draws while it waits.
    """

    arm: Arm
    decision: TransitionDecision
    release: ReleasePlan
    assignment: MigrationAssignment
    phases: tuple[PhasePlan, ...]
    switch_energy_j: float
    idle_j: float

    def phase(self, phase: TransitionPhase) -> PhasePlan:
        """Return one phase's plan.

        Args:
            phase: Which phase to look up.

        Returns:
            That phase's plan.

        Raises:
            KeyError: If the plan has no such phase.
        """
        for entry in self.phases:
            if entry.phase is phase:
                return entry
        raise KeyError(
            f"plan for arm {self.arm.value} has no {phase.value} phase; it has "
            f"{[entry.phase.value for entry in self.phases]}"
        )

    @property
    def concurrent_ms(self) -> float:
        """Length of the overlapped tail-and-train window."""
        return max(
            entry.duration_ms for entry in self.phases if entry.phase.is_concurrent
        )

    @property
    def iter_time_ms(self) -> float:
        """Step time: the serialized migrate phase plus the overlapped window."""
        return self.phase(TransitionPhase.MIGRATE).duration_ms + self.concurrent_ms

    @property
    def iter_energy_j(self) -> float:
        """Step energy, counting the waiting pool and the clock changes."""
        return (
            math.fsum(entry.energy_j for entry in self.phases)
            + self.idle_j
            + self.switch_energy_j
        )

    @property
    def tail_slack_ms(self) -> float:
        """How far apart the overlapped tail and train phases finish."""
        tail = self.phase(TransitionPhase.ROLLOUT_TAIL).duration_ms
        train = self.phase(TransitionPhase.TRAIN).duration_ms
        return abs(tail - train)

    @property
    def targets(self) -> ClockTargets:
        """The overlapped phases' clocks, as the async writer takes them."""
        return ClockTargets(
            rollout_mhz=self.phase(TransitionPhase.ROLLOUT_TAIL).mhz,
            train_mhz=self.phase(TransitionPhase.TRAIN).mhz,
        )

    @property
    def nonzero_lock_count(self) -> int:
        """How many phases the arm locks away from the boost clock."""
        return sum(1 for entry in self.phases if entry.mhz != 0)

    def as_dict(self) -> dict[str, object]:
        """Return the plan as JSON-serializable fields.

        Returns:
            A mapping of every decision, the phases, and the step cost.
        """
        return {
            "arm": self.arm.value,
            "transition_rule": self.decision.rule.value,
            "transition_step": self.decision.step,
            "transition_running_tasks": self.decision.running_tasks,
            "transition_remaining_tokens": self.decision.remaining_tokens,
            "release_rule": self.release.rule.value,
            "min_instance_num": self.release.min_instance_num,
            "released_instance_num": self.release.released_instance_num,
            "released_gpu_num": self.release.released_gpu_num,
            "actor_dp_size": self.release.actor_dp_size,
            "migration_algo": self.assignment.algo.value,
            "migration_makespan_tokens": self.assignment.makespan_tokens,
            "migration_imbalance_pct": self.assignment.imbalance_pct,
            "phases": [entry.as_dict() for entry in self.phases],
            "nonzero_lock_count": self.nonzero_lock_count,
            "switch_energy_j": self.switch_energy_j,
            "idle_j": self.idle_j,
            "iter_time_ms": self.iter_time_ms,
            "iter_energy_j": self.iter_energy_j,
            "tail_slack_ms": self.tail_slack_ms,
        }


class DynamicTransitionPlanner:
    """Plans one dynamic handover per arm on a calibrated device family.

    The planner owns the frequency-aware cost model the phases are costed with.
    Which rules an arm may use comes from
    :attr:`~rlinf.clockstrider.spatial_planner.Arm.capabilities`, so the arm
    vocabulary stays the one the spatial planner already uses.
    """

    def __init__(
        self,
        calibration: Calibration,
        topology: SchedulerTopology,
        *,
        switch_ms: float = 4.0,
        migrate_time_budget_frac: float = 0.02,
    ) -> None:
        """Bind a planner to one device family and pool layout.

        Args:
            calibration: Anchors and curves of the family the pools run on.
            topology: The TP-aligned pools before the handover.
            switch_ms: Acknowledged duration of one clock change.
            migrate_time_budget_frac: How much longer the serialized migrate
                phase may take in exchange for a lower clock. The overlapped
                phases get no budget: they only absorb slack they already have.

        Raises:
            ValueError: If a duration or budget is out of range.
        """
        if switch_ms < 0.0:
            raise ValueError(f"switch_ms must be non-negative, got {switch_ms}")
        if not 0.0 <= migrate_time_budget_frac < 1.0:
            raise ValueError(
                f"migrate_time_budget_frac must be in [0, 1), got "
                f"{migrate_time_budget_frac}"
            )
        self.calibration = calibration
        self.device = calibration.device
        self.topology = topology
        self.switch_ms = switch_ms
        self.migrate_time_budget_frac = migrate_time_budget_frac
        self.model = FrequencyAwareCostModel(calibration)

    def _check_workload(self, workload: TransitionWorkload) -> None:
        """Check a workload describes the pools this planner was built for."""
        if len(workload.reports) != self.topology.rollout_instances:
            raise ValueError(
                f"workload reports {len(workload.reports)} rollout instances but "
                f"the topology has {self.topology.rollout_instances}"
            )

    # ---------------------------------------------------------------- rules

    def transition_rule(self, arm: Arm) -> TransitionRule:
        """Return the handover trigger an arm uses.

        Args:
            arm: The arm being planned.

        Returns:
            The upstream count rule, or the token- and KV-aware one.
        """
        return (
            TransitionRule.TOKEN_KV_AWARE
            if arm.capabilities.joint_partition
            else TransitionRule.COUNT_HALF
        )

    def release_rule(self, arm: Arm) -> ReleaseRule:
        """Return the surviving-instance floor an arm uses.

        Args:
            arm: The arm being planned.

        Returns:
            The upstream request-count floor, or the token-and-KV makespan one.
        """
        return (
            ReleaseRule.TOKEN_KV_MAKESPAN
            if arm.capabilities.joint_partition
            else ReleaseRule.REQUEST_COUNT
        )

    def migration_algo(self, arm: Arm) -> MigrationAlgo:
        """Return the migration assignment an arm uses.

        Args:
            arm: The arm being planned.

        Returns:
            The upstream sequential fill, or longest-processing-time first.
        """
        return (
            MigrationAlgo.LPT
            if arm.capabilities.joint_partition
            else MigrationAlgo.SEQUENTIAL
        )

    # ------------------------------------------------------------ decisions

    def decide_transition(
        self, arm: Arm, workload: TransitionWorkload, release: ReleasePlan
    ) -> TransitionDecision:
        """Pick the drain probe the handover fires on.

        The upstream rule waits for ``running_tasks`` to halve, counting
        requests. The token- and KV-aware rule waits instead until the decode
        work still owed would fit inside the training phase it is about to
        overlap on the GPUs ``release`` frees, so neither pool ends up waiting
        on the other.

        Args:
            arm: The arm being planned.
            workload: The step's drain probes and throughputs.
            release: How many instances retire, which fixes both the surviving
                instance count and the actor DP size the tail overlaps.

        Returns:
            The probe the handover fires on.

        Raises:
            ValueError: If no probe ever satisfies the rule, or the handover
                would not be TP-aligned.
        """
        self._check_workload(workload)
        rule = self.transition_rule(arm)
        if release.released_gpu_num % self.topology.rollout_mp_size != 0:
            raise ValueError(
                f"handover is not TP-aligned: {release.released_gpu_num} freed "
                f"GPUs do not divide into rollout instances of width "
                f"{self.topology.rollout_mp_size}"
            )
        survivors = max(
            1, self.topology.rollout_instances - release.released_instance_num
        )
        if rule is TransitionRule.COUNT_HALF:
            threshold = float(workload.rollout_total_tasks // 2)

            def fires(sample: DrainSample) -> bool:
                return sample.running_tasks <= threshold
        else:
            train_ms = self._train_ms(release.actor_dp_size, workload)
            threshold = workload.rollout_tokens_per_ms * survivors * train_ms

            def fires(sample: DrainSample) -> bool:
                return (
                    sample.remaining_tokens <= threshold
                    and sample.kv_tokens <= survivors * workload.kv_token_budget
                )

        for sample in workload.drain:
            if sample.total_tasks == workload.rollout_total_tasks and fires(sample):
                return TransitionDecision(
                    rule=rule,
                    step=sample.step,
                    running_tasks=sample.running_tasks,
                    remaining_tokens=sample.remaining_tokens,
                    threshold=threshold,
                )
        raise ValueError(
            f"no drain probe satisfies the {rule.value} rule at threshold "
            f"{threshold:.1f}; the last probe had "
            f"running_tasks={workload.drain[-1].running_tasks} and "
            f"remaining_tokens={workload.drain[-1].remaining_tokens}"
        )

    def plan_release(self, arm: Arm, workload: TransitionWorkload) -> ReleasePlan:
        """Decide how many rollout instances retire and where the actor lands.

        Both rules feed the same TP-aligned DP walk that
        ``find_release_instance_num_needed`` performs; only the floor on
        surviving instances differs.

        Args:
            arm: The arm being planned.
            workload: The step's instance reports and throughputs.

        Returns:
            The release plan.
        """
        self._check_workload(workload)
        rule = self.release_rule(arm)
        running_tasks = sum(report.running_tasks for report in workload.reports)
        request_floor = math.ceil(running_tasks / workload.max_running_requests)
        if rule is ReleaseRule.REQUEST_COUNT:
            min_instance_num = max(1, request_floor)
        else:
            min_instance_num = self._token_kv_floor(workload, request_floor)
        released_max = max(0, self.topology.rollout_instances - min_instance_num)
        released, actor_dp_size = self._tp_aligned_release(released_max)
        return ReleasePlan(
            rule=rule,
            min_instance_num=min_instance_num,
            released_instance_num=released,
            actor_dp_size=actor_dp_size,
            released_gpu_num=released * self.topology.rollout_mp_size,
        )

    def assign_migration(
        self, arm: Arm, workload: TransitionWorkload, release: ReleasePlan
    ) -> MigrationAssignment:
        """Spread the migrated sequence groups over the surviving instances.

        Args:
            arm: The arm being planned.
            workload: The step's instance reports and migrating groups.
            release: How many instances retired.

        Returns:
            The assignment, its per-instance loads, and its makespan.
        """
        migrate_in = workload.reports[release.released_instance_num :]
        if not migrate_in:
            raise ValueError(
                f"release retired every instance: {release.released_instance_num} "
                f"of {len(workload.reports)} reports"
            )
        algo = self.migration_algo(arm)
        if algo is MigrationAlgo.SEQUENTIAL:
            assigned = self._assign_sequential(migrate_in, workload)
        else:
            assigned = self._assign_lpt(migrate_in, workload)
        return MigrationAssignment(
            algo=algo,
            instance_ids=tuple(report.instance_id for report in migrate_in),
            assigned=assigned,
            loads=tuple(
                report.remaining_tokens
                + sum(group.remaining_tokens for group in groups)
                for report, groups in zip(migrate_in, assigned)
            ),
            task_loads=tuple(
                report.running_tasks + sum(group.num_aborted for group in groups)
                for report, groups in zip(migrate_in, assigned)
            ),
        )

    def plan(self, arm: Arm, workload: TransitionWorkload) -> TransitionPlan:
        """Plan one arm's whole handover.

        Args:
            arm: The arm to plan.
            workload: The step's rollout state and throughputs.

        Returns:
            The decisions, the per-phase clocks, and the step cost.
        """
        release = self.plan_release(arm, workload)
        decision = self.decide_transition(arm, workload, release)
        assignment = self.assign_migration(arm, workload, release)
        survivors = len(assignment.instance_ids)

        # Boost-clock phase durations. The tail is set by the slowest surviving
        # instance, which is where a balanced assignment pays off.
        tail_gpus = survivors * self.topology.rollout_mp_size
        tail_boost_ms = assignment.makespan_tokens / workload.rollout_tokens_per_ms
        train_gpus = release.actor_dp_size * self.topology.actor_mp_size
        train_boost_ms = self._train_ms(release.actor_dp_size, workload)
        migrate_gpus = self.topology.rollout_gpus
        migrate_boost_ms = workload.migrating_kv_tokens / workload.kv_tokens_per_ms

        phases = self._phase_plans(
            arm,
            migrate=(migrate_gpus, migrate_boost_ms),
            tail=(tail_gpus, tail_boost_ms),
            train=(train_gpus, train_boost_ms),
        )
        return TransitionPlan(
            arm=arm,
            decision=decision,
            release=release,
            assignment=assignment,
            phases=phases,
            switch_energy_j=self._switch_energy_j(phases),
            idle_j=self._idle_j(phases),
        )

    def controller(
        self, plan: TransitionPlan, *, warmup_steps: int
    ) -> ClosedLoopController | None:
        """Build the tail-slack controller an arm needs, if any.

        Args:
            plan: The plan the controller starts from.
            warmup_steps: Steps whose samples the controller must not act on.

        Returns:
            A controller for ``ClosedLoop``, otherwise ``None``.
        """
        if not plan.arm.capabilities.closed_loop:
            return None
        return ClosedLoopController(
            self.device, initial=plan.targets, warmup_steps=warmup_steps
        )

    def tail_sample(
        self, plan: TransitionPlan, *, step: int, phase: Phase
    ) -> StageSample:
        """Turn a plan's overlapped phases into one controller sample.

        Args:
            plan: The plan the step ran.
            step: Global step index.
            phase: Which window the step belongs to.

        Returns:
            The sample the tail-slack controller reads.
        """
        return StageSample(
            step=step,
            phase=phase,
            rollout_ms=plan.phase(TransitionPhase.ROLLOUT_TAIL).duration_ms,
            train_ms=plan.phase(TransitionPhase.TRAIN).duration_ms,
        )

    # ------------------------------------------------------------- internals

    def _train_ms(self, actor_dp_size: int, workload: TransitionWorkload) -> float:
        """Boost-clock duration of the training phase at one DP size."""
        gpus = actor_dp_size * self.topology.actor_mp_size
        return workload.train_tokens / (workload.train_tokens_per_ms * gpus)

    def _token_kv_floor(self, workload: TransitionWorkload, request_floor: int) -> int:
        """Smallest TP-aligned survivor count whose tail fits the train phase.

        The hardware floors still hold: an instance accepts at most
        ``max_running_requests`` sequences and holds at most ``kv_token_budget``
        KV tokens. On top of those, the tail must not outlast the training phase
        it overlaps, because any excess is time the released GPUs spend waiting.
        """
        kv = sum(report.kv_tokens for report in workload.reports)
        kv_floor = math.ceil(kv / workload.kv_token_budget)
        floor = max(1, request_floor, kv_floor)
        # Pool-wide remaining work, the same quantity a drain probe reports, so
        # the floor and the handover trigger agree. Holding the condition here
        # is what guarantees the token trigger fires by the last probe.
        remaining = (
            sum(report.remaining_tokens for report in workload.reports)
            + workload.migrating_tokens
        )
        for survivors in range(floor, self.topology.rollout_instances + 1):
            released = self.topology.rollout_instances - survivors
            _, actor_dp_size = self._tp_aligned_release(released)
            tail_ms = remaining / (workload.rollout_tokens_per_ms * survivors)
            if tail_ms <= self._train_ms(actor_dp_size, workload):
                return survivors
        return self.topology.rollout_instances

    def _tp_aligned_release(self, released_instance_num_max: int) -> tuple[int, int]:
        """Largest TP-aligned actor DP jump that fits in the freed GPUs.

        This is ``find_release_instance_num_needed``: walk the valid DP sizes
        above the current one and keep the last whose GPU need fits.
        """
        if released_instance_num_max <= 0:
            return 0, self.topology.actor_dp_size
        released_gpu_num_max = released_instance_num_max * self.topology.rollout_mp_size
        index = self.topology.actor_valid_dp_sizes.index(self.topology.actor_dp_size)
        actor_increment_gpu_num = 0
        actor_dp_size = self.topology.actor_dp_size
        for candidate in self.topology.actor_valid_dp_sizes[index + 1 :]:
            needed = (
                candidate - self.topology.actor_dp_size
            ) * self.topology.actor_mp_size
            if needed > released_gpu_num_max:
                break
            actor_increment_gpu_num = needed
            actor_dp_size = candidate
        released = math.ceil(actor_increment_gpu_num / self.topology.rollout_mp_size)
        return released, actor_dp_size

    def _assign_sequential(
        self,
        migrate_in: Sequence[RolloutInstanceReport],
        workload: TransitionWorkload,
    ) -> tuple[tuple[SeqGroupWork, ...], ...]:
        """Port of upstream ``_assign_sequences_sequential``.

        Each instance but the last is filled, in order, until its aborted-task
        count reaches ``running_tasks // n_instances``; the last takes whatever
        is left. Upstream returns a short list when the cursor runs out, which
        leaves the trailing instances with nothing, so the port pads with empty
        tuples rather than changing who receives what.
        """
        running_tasks = sum(report.running_tasks for report in workload.reports)
        expected = max(0, running_tasks // len(migrate_in))
        cursor = 0
        groups = workload.migrating
        assigned: list[tuple[SeqGroupWork, ...]] = []
        for report in migrate_in[:-1]:
            if report.running_tasks >= expected:
                assigned.append(())
                continue
            taken: list[SeqGroupWork] = []
            tasks = report.running_tasks
            while cursor < len(groups) and tasks < expected:
                taken.append(groups[cursor])
                tasks += groups[cursor].num_aborted
                cursor += 1
            assigned.append(tuple(taken))
        assigned.append(tuple(groups[cursor:]))
        while len(assigned) < len(migrate_in):
            assigned.append(())
        return tuple(assigned)

    def _assign_lpt(
        self,
        migrate_in: Sequence[RolloutInstanceReport],
        workload: TransitionWorkload,
    ) -> tuple[tuple[SeqGroupWork, ...], ...]:
        """Longest-processing-time-first placement on remaining decode tokens.

        Groups go from longest to shortest onto whichever instance owes the
        fewest tokens, counting what it already holds. Ties break on instance
        order, so the assignment is deterministic.
        """
        loads = [report.remaining_tokens for report in migrate_in]
        buckets: list[list[SeqGroupWork]] = [[] for _ in migrate_in]
        ordered = sorted(
            workload.migrating, key=lambda g: (-g.remaining_tokens, g.group_id)
        )
        for group in ordered:
            target = min(range(len(loads)), key=lambda i: (loads[i], i))
            buckets[target].append(group)
            loads[target] += group.remaining_tokens
        return tuple(tuple(bucket) for bucket in buckets)

    def _phase_plans(
        self,
        arm: Arm,
        *,
        migrate: tuple[int, float],
        tail: tuple[int, float],
        train: tuple[int, float],
    ) -> tuple[PhasePlan, ...]:
        """Pick each phase's clock and cost it."""
        locks = arm.capabilities.dvfs_locks
        migrate_gpus, migrate_boost_ms = migrate
        tail_gpus, tail_boost_ms = tail
        train_gpus, train_boost_ms = train

        # The serialized migrate phase is bandwidth-bound, so a small time
        # budget buys a large downclock.
        migrate_mhz = (
            self._lowest_within(
                TransitionPhase.MIGRATE,
                migrate_gpus,
                migrate_boost_ms * (1.0 + self.migrate_time_budget_frac),
                migrate_boost_ms,
            )
            if locks
            else 0
        )
        # The overlapped phases only spend slack they already have, so the
        # critical one keeps the boost clock and the step time is unchanged.
        tail_mhz = train_mhz = 0
        if locks:
            budget_ms = max(tail_boost_ms, train_boost_ms)
            if tail_boost_ms <= train_boost_ms:
                tail_mhz = self._lowest_within(
                    TransitionPhase.ROLLOUT_TAIL, tail_gpus, budget_ms, tail_boost_ms
                )
            else:
                train_mhz = self._lowest_within(
                    TransitionPhase.TRAIN, train_gpus, budget_ms, train_boost_ms
                )
        return (
            self._phase_plan(
                TransitionPhase.MIGRATE, migrate_gpus, migrate_boost_ms, migrate_mhz
            ),
            self._phase_plan(
                TransitionPhase.ROLLOUT_TAIL, tail_gpus, tail_boost_ms, tail_mhz
            ),
            self._phase_plan(
                TransitionPhase.TRAIN, train_gpus, train_boost_ms, train_mhz
            ),
        )

    def _phase_plan(
        self, phase: TransitionPhase, n_gpus: int, boost_ms: float, mhz: int
    ) -> PhasePlan:
        """Cost one phase at a chosen clock."""
        return PhasePlan(
            phase=phase,
            n_gpus=n_gpus,
            mhz=mhz,
            duration_ms=boost_ms * self.model.t_ratio(phase.stage, mhz),
            power_w=self.model.power_w(phase.stage, n_gpus, mhz),
        )

    def _lowest_within(
        self, phase: TransitionPhase, n_gpus: int, budget_ms: float, boost_ms: float
    ) -> int:
        """Lowest grid clock whose phase duration still fits a budget."""
        for mhz in reversed(self.device.lock_grid()):
            if boost_ms * self.model.t_ratio(phase.stage, mhz) <= budget_ms:
                return 0 if mhz >= self.device.boost_mhz else mhz
        return 0

    def _switch_energy_j(self, phases: Sequence[PhasePlan]) -> float:
        """Trapezoidal energy of the clock changes around the phases.

        The step enters at the boost clock, moves through each phase's clock,
        and leaves unlocked, so every boundary between two different clocks
        costs ``switch_s * (P(f0) + P(f1)) / 2``. The board keeps executing
        across a change, so there is no dead-spin term.
        """
        total = 0.0
        for entry in phases:
            if entry.mhz == 0:
                continue
            boost_w = self.model.power_w(entry.phase.stage, entry.n_gpus, 0)
            # Into the locked clock, and back out of it at the phase boundary.
            total += transition_energy_j(boost_w, entry.power_w, self.switch_ms)
            total += transition_energy_j(entry.power_w, boost_w, self.switch_ms)
        return total

    def _idle_j(self, phases: Sequence[PhasePlan]) -> float:
        """Energy the overlapped pool that finishes first draws while waiting."""
        tail = next(e for e in phases if e.phase is TransitionPhase.ROLLOUT_TAIL)
        train = next(e for e in phases if e.phase is TransitionPhase.TRAIN)
        waiting = tail if tail.duration_ms <= train.duration_ms else train
        slack_ms = abs(tail.duration_ms - train.duration_ms)
        return waiting.n_gpus * self.device.idle_w * slack_ms / 1000.0


def synthetic_workload(
    *,
    instances: int = 12,
    groups_per_instance: int = 2,
    skew: float = 0.0,
    total_migrating_tokens: int = 480_000,
    rollout_total_tasks: int = 256,
    max_running_requests: int = 32,
    kv_token_budget: int = 262_144,
    train_tokens: int = 450_000,
    rollout_tokens_per_ms: float = 2.4,
    train_tokens_per_ms: float = 0.9,
    kv_tokens_per_ms: float = 820.0,
) -> TransitionWorkload:
    """Build a deterministic handover fixture with a tunable tail skew.

    This is a synthetic fixture, not a hardware measurement. It exists so tests
    and dry runs have a reproducible workload; replace it with measured drain
    probes and instance reports before drawing any conclusion about hardware.

    ``skew`` reshapes how the remaining decode tokens are spread over the
    migrating groups while holding their total at ``total_migrating_tokens``, so
    a balanced tail and a heavy one can be compared at equal work. The heavy
    groups are interleaved rather than placed first, because a group's position
    in the migrate-out list says nothing about how much decoding it still owes.

    Args:
        instances: Rollout instances reporting in. Must match the topology the
            planner was built with.
        groups_per_instance: Migrating sequence groups per instance.
        skew: ``0.0`` spreads the remaining tokens evenly; larger values
            concentrate them on a few stragglers.
        total_migrating_tokens: Decode tokens the migrated groups owe together,
            held fixed across skews.
        rollout_total_tasks: ``group_size * rollout_batch_size`` for the step.
        max_running_requests: Concurrent sequences one instance accepts.
        kv_token_budget: KV-cache tokens one instance can hold.
        train_tokens: Tokens the training phase consumes.
        rollout_tokens_per_ms: Decode tokens one instance retires per ms.
        train_tokens_per_ms: Tokens one actor GPU trains on per ms.
        kv_tokens_per_ms: KV tokens the interconnect moves per ms.

    Returns:
        The fixture workload.

    Raises:
        ValueError: If ``skew`` is negative or a count is not positive.
    """
    if skew < 0.0:
        raise ValueError(f"skew must be non-negative, got {skew}")
    if instances < 2 or groups_per_instance < 1:
        raise ValueError(
            f"need at least 2 instances and 1 group each, got {instances} and "
            f"{groups_per_instance}"
        )
    if total_migrating_tokens < 1:
        raise ValueError(
            f"total_migrating_tokens must be positive, got {total_migrating_tokens}"
        )
    n_groups = instances * groups_per_instance
    # Geometric spread at a fixed total, then interleaved so the heavy groups do
    # not all sit at the head of the migrate-out list.
    weights = [math.exp(-skew * index) for index in range(n_groups)]
    scale = total_migrating_tokens / math.fsum(weights)
    stride = 5 if math.gcd(5, n_groups) == 1 else 1
    migrating = tuple(
        SeqGroupWork(
            group_id=index,
            num_aborted=1 + index % 3,
            remaining_tokens=max(
                1, round(weights[(index * stride) % n_groups] * scale)
            ),
            kv_tokens=1024 + 256 * (index % 5),
        )
        for index in range(n_groups)
    )
    reports = tuple(
        RolloutInstanceReport(
            instance_id=index,
            running_tasks=4 + index % 3,
            remaining_tokens=6_000 + 1_500 * (index % 4),
            kv_tokens=18_000 + 4_000 * (index % 3),
        )
        for index in range(instances)
    )
    settled_tasks = sum(report.running_tasks for report in reports)
    settled_tokens = sum(report.remaining_tokens for report in reports) + sum(
        group.remaining_tokens for group in migrating
    )
    kv_total = sum(report.kv_tokens for report in reports)
    # The drain probes fall monotonically onto the settled state the reports
    # describe, so both triggers see the same history.
    probes = 12
    drain = tuple(
        DrainSample(
            step=step,
            total_tasks=rollout_total_tasks,
            running_tasks=settled_tasks
            + round(
                (rollout_total_tasks - settled_tasks)
                * (probes - 1 - step)
                / (probes - 1)
            ),
            remaining_tokens=settled_tokens
            + round(4 * settled_tokens * (probes - 1 - step) / (probes - 1)),
            kv_tokens=kv_total,
        )
        for step in range(probes)
    )
    return TransitionWorkload(
        rollout_total_tasks=rollout_total_tasks,
        max_running_requests=max_running_requests,
        kv_token_budget=kv_token_budget,
        drain=drain,
        reports=reports,
        migrating=migrating,
        train_tokens=train_tokens,
        rollout_tokens_per_ms=rollout_tokens_per_ms,
        train_tokens_per_ms=train_tokens_per_ms,
        kv_tokens_per_ms=kv_tokens_per_ms,
    )


def default_topology(world_size: int = 16) -> SchedulerTopology:
    """Build a TP-aligned pool layout for a 7B-class policy.

    Rollout holds three quarters of the world at the start of a global step and
    the actor grows into what the handover frees. This is a synthetic fixture,
    not a hardware measurement.

    Args:
        world_size: GPUs to split between the rollout and actor pools.

    Returns:
        Single-GPU rollout instances and an actor pool whose valid DP sizes are
        the divisors of a three-times-world batch count, the shape
        ``get_valid_dp_sizes`` returns when the per-iteration batch divides by
        the group size.

    Raises:
        ValueError: If the world is not a multiple of four.
    """
    if world_size < 4 or world_size % 4 != 0:
        raise ValueError(f"world_size must be a multiple of 4, got {world_size}")
    actor_dp_size = world_size // 4
    batch_groups = 3 * world_size
    valid = tuple(size for size in range(1, world_size + 1) if batch_groups % size == 0)
    if actor_dp_size not in valid:
        raise ValueError(
            f"actor DP size {actor_dp_size} does not divide the batch count "
            f"{batch_groups}; pick another world size"
        )
    return SchedulerTopology(
        rollout_instances=world_size - actor_dp_size,
        rollout_mp_size=1,
        actor_mp_size=1,
        actor_dp_size=actor_dp_size,
        actor_valid_dp_sizes=valid,
    )
