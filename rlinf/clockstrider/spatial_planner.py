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

"""TP-aligned spatial partition and clock selection for the five benchmark arms.

``Native`` reproduces what RLinf does today: split the world between the rollout
and training pools using frequency-oblivious boost throughput anchors, and leave
every clock alone. The remaining arms select the partition from the
frequency-aware cost model and spend the leftover inter-pool slack by
downclocking whichever pool finishes first, so the critical path is unchanged
and the idle pool stops burning boost-clock power.

| Arm | Partition from | Clock locks |
|---|---|---|
| ``Native`` | boost anchors | none |
| ``L1`` | frequency-aware model | none |
| ``L2`` | boost anchors | slack-absorbing |
| ``L1+L2`` | frequency-aware model | slack-absorbing |
| ``ClosedLoop`` | frequency-aware model | slack-absorbing, then online |
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

from rlinf.clockstrider.async_dvfs import (
    ClockBackend,
    DeltaLatestAsyncClock,
    transition_energy_j,
    transition_overhead_j,
)
from rlinf.clockstrider.closed_loop import ClockTargets, ClosedLoopController
from rlinf.clockstrider.cost_model import (
    BoostAnchorCostModel,
    Calibration,
    FrequencyAwareCostModel,
    Stage,
    StageCostModel,
)


@dataclass(frozen=True)
class ArmCapabilities:
    """Which of the co-design levers an arm is allowed to pull.

    Attributes:
        frequency_aware: Reason with the fitted DVFS model instead of the
            unenhanced boost anchors.
        joint_partition: Choose the partition jointly with the clocks rather
            than inheriting the frequency-oblivious one.
        dvfs_locks: Emit non-zero MHz locks to absorb inter-pool slack.
        closed_loop: Keep retargeting online from measured slack.
    """

    frequency_aware: bool
    joint_partition: bool
    dvfs_locks: bool
    closed_loop: bool


class Arm(Enum):
    """The five benchmark arms, from the unenhanced baseline to the full design."""

    NATIVE = "Native"
    L1 = "L1"
    L2 = "L2"
    L1_L2 = "L1+L2"
    CLOSED_LOOP = "ClosedLoop"

    @classmethod
    def parse(cls, name: str) -> Arm:
        """Resolve an arm from its command-line name.

        Args:
            name: Arm name as written on the command line, for example
                ``"L1+L2"``.

        Returns:
            The matching arm.

        Raises:
            ValueError: If no arm carries that name.
        """
        for arm in cls:
            if arm.value == name:
                return arm
        raise ValueError(
            f"unknown arm {name!r}; expected one of {[arm.value for arm in cls]}"
        )

    @property
    def capabilities(self) -> ArmCapabilities:
        """Levers this arm may pull."""
        return _ARM_CAPABILITIES[self]


_ARM_CAPABILITIES: dict[Arm, ArmCapabilities] = {
    Arm.NATIVE: ArmCapabilities(False, False, False, False),
    Arm.L1: ArmCapabilities(True, True, False, False),
    Arm.L2: ArmCapabilities(True, False, True, False),
    Arm.L1_L2: ArmCapabilities(True, True, True, False),
    Arm.CLOSED_LOOP: ArmCapabilities(True, True, True, True),
}


@dataclass(frozen=True)
class TransitionCost:
    """Energy of moving a plan's pools onto their locked clocks.

    Attributes:
        energy_j: Joules drawn while the clocks ramp.
        overhead_j: Joules above what the same interval would have cost at the
            target clocks, because the ramp is still above them for part of the
            window. Half the power gap over one switch window, no more.
    """

    energy_j: float
    overhead_j: float


@dataclass(frozen=True)
class Partition:
    """A TP-aligned split of the world between the two pools.

    Attributes:
        n_rollout: Devices hosting the rollout pool.
        n_train: Devices hosting the training pool.
    """

    n_rollout: int
    n_train: int

    @property
    def world_size(self) -> int:
        """Total devices the partition covers."""
        return self.n_rollout + self.n_train

    def size_of(self, stage: Stage) -> int:
        """Return one pool's size.

        Args:
            stage: Rollout or training pool.

        Returns:
            Devices in that pool.
        """
        return self.n_rollout if stage is Stage.ROLLOUT else self.n_train


@dataclass(frozen=True)
class SpatialPlan:
    """What one arm decided, and what the cost model predicts it costs.

    Attributes:
        arm: The arm this plan belongs to.
        partition: The TP-aligned split it chose.
        targets: The SM clock locks it emits, ``0`` meaning unlocked.
        rollout_ms: Predicted rollout stage latency.
        train_ms: Predicted training stage latency.
        rollout_power_w: Predicted rollout pool power while it runs.
        train_power_w: Predicted training pool power while it runs.
        idle_w: Board power of one allocated but idle device.
    """

    arm: Arm
    partition: Partition
    targets: ClockTargets
    rollout_ms: float
    train_ms: float
    rollout_power_w: float
    train_power_w: float
    idle_w: float

    @property
    def critical_path_ms(self) -> float:
        """Step time, set by whichever pool finishes last."""
        return max(self.rollout_ms, self.train_ms)

    @property
    def stage_slack_ms(self) -> float:
        """Milliseconds the faster pool waits for the critical path."""
        return abs(self.rollout_ms - self.train_ms)

    @property
    def nonzero_lock_count(self) -> int:
        """How many pools the arm locks away from the boost clock."""
        return self.targets.nonzero_lock_count

    @property
    def step_energy_j(self) -> float:
        """Energy of one step, counting the faster pool's idle tail.

        Returns:
            Joules drawn by both pools over one critical path.
        """
        rollout_j = self.rollout_power_w * self.rollout_ms / 1000.0
        train_j = self.train_power_w * self.train_ms / 1000.0
        waiting = (
            self.partition.n_rollout
            if self.rollout_ms <= self.train_ms
            else self.partition.n_train
        )
        idle_j = waiting * self.idle_w * self.stage_slack_ms / 1000.0
        return rollout_j + train_j + idle_j

    def as_dict(self) -> dict[str, object]:
        """Return the plan as JSON-serializable fields.

        Returns:
            A mapping of the partition, the targets, and the predictions.
        """
        return {
            "arm": self.arm.value,
            "n_rollout": self.partition.n_rollout,
            "n_train": self.partition.n_train,
            "rollout_mhz": self.targets.rollout_mhz,
            "train_mhz": self.targets.train_mhz,
            "nonzero_lock_count": self.nonzero_lock_count,
            "forecast_rollout_ms": self.rollout_ms,
            "forecast_train_ms": self.train_ms,
            "forecast_critical_path_ms": self.critical_path_ms,
            "forecast_stage_slack_ms": self.stage_slack_ms,
            "forecast_step_energy_j": self.step_energy_j,
        }


class SpatialPlanner:
    """Selects ``(N_roll, N_train, f_roll, f_train)`` for every arm.

    The planner owns both cost models so one call site can compare the
    unenhanced baseline with the frequency-aware design on the same world.
    """

    def __init__(
        self,
        calibration: Calibration,
        *,
        world_size: int,
        tp_rollout: int = 1,
        tp_train: int = 1,
    ) -> None:
        """Bind a planner to one calibrated device family and world.

        Args:
            calibration: Anchors and curves of the family the pools run on.
            world_size: Devices to split between the two pools.
            tp_rollout: Tensor-parallel width of one rollout replica; the
                rollout pool size is a multiple of it.
            tp_train: Tensor-parallel width of one training replica.

        Raises:
            ValueError: If no TP-aligned partition fits the world.
        """
        self.calibration = calibration
        self.device = calibration.device
        self.world_size = world_size
        self.tp_rollout = tp_rollout
        self.tp_train = tp_train
        self.boost_model = BoostAnchorCostModel(calibration)
        self.frequency_model = FrequencyAwareCostModel(calibration)
        if not self.partitions():
            raise ValueError(
                f"no TP-aligned partition of {world_size} devices with "
                f"tp_rollout={tp_rollout} and tp_train={tp_train}; both pools "
                f"must be non-empty multiples of their TP width"
            )

    def partitions(self) -> tuple[Partition, ...]:
        """Enumerate every TP-aligned split of the world.

        Returns:
            Partitions with both pools non-empty, ordered by rollout size.
        """
        return tuple(self._iter_partitions())

    def _iter_partitions(self) -> Iterator[Partition]:
        """Yield TP-aligned splits with both pools non-empty."""
        for n_rollout in range(self.tp_rollout, self.world_size, self.tp_rollout):
            n_train = self.world_size - n_rollout
            if n_train % self.tp_train == 0:
                yield Partition(n_rollout, n_train)

    def planning_model_for(self, arm: Arm) -> StageCostModel:
        """Return the cost model an arm plans with.

        An arm is only as good as the model it decides from, so ``Native``
        plans from the unenhanced boost anchors and then runs on the same
        hardware as everyone else. Every forecast of what a configuration
        actually costs comes from :attr:`frequency_model`, never from the arm's
        own planning model.

        Args:
            arm: The arm being planned.

        Returns:
            The frequency-aware model, or the unenhanced boost baseline.
        """
        return (
            self.frequency_model
            if arm.capabilities.frequency_aware
            else self.boost_model
        )

    def plan(self, arm: Arm) -> SpatialPlan:
        """Select the partition and clock locks for one arm.

        Args:
            arm: The arm to plan.

        Returns:
            The chosen partition, locks, and the cost model's forecast.
        """
        capabilities = arm.capabilities
        # Partition: the frequency-oblivious baseline fixes it for L2, so the
        # DVFS-only ablation changes nothing but the clocks.
        partition = self._best_partition(
            self.planning_model_for(arm)
            if capabilities.joint_partition
            else self.boost_model
        )
        targets = ClockTargets()
        if capabilities.dvfs_locks:
            targets = self._absorb_slack(partition)
        return self._evaluate(arm, partition, targets)

    def controller(
        self, plan: SpatialPlan, *, warmup_steps: int
    ) -> ClosedLoopController | None:
        """Build the online controller an arm needs, if any.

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

    def open_clock(
        self, backend: ClockBackend, *, rank: int = 0
    ) -> DeltaLatestAsyncClock:
        """Open the off-path clock writer covering this planner's world.

        Args:
            backend: Where the writes go.
            rank: Rank index the writer belongs to.

        Returns:
            A writer for devices ``[0, world_size)``.
        """
        return DeltaLatestAsyncClock(
            backend, device_ids=range(self.world_size), rank=rank
        )

    def lock_transition_cost(
        self, plan: SpatialPlan, *, switch_ms: float
    ) -> TransitionCost:
        """Cost of applying a plan's locks from the boost clock.

        Args:
            plan: The plan whose locks are being applied.
            switch_ms: Acknowledged duration of one clock change.

        Returns:
            The energy drawn across both pools' transitions, and how much of it
            is on top of already running at the target clocks.
        """
        energy_j = 0.0
        overhead_j = 0.0
        for stage in Stage:
            mhz = plan.targets.of(stage)
            if mhz == 0:
                continue
            n_gpus = plan.partition.size_of(stage)
            from_w = self.frequency_model.power_w(stage, n_gpus, 0)
            to_w = self.frequency_model.power_w(stage, n_gpus, mhz)
            energy_j += transition_energy_j(from_w, to_w, switch_ms)
            overhead_j += transition_overhead_j(from_w, to_w, switch_ms)
        return TransitionCost(energy_j=energy_j, overhead_j=overhead_j)

    def _best_partition(self, model: StageCostModel) -> Partition:
        """Return the TP-aligned split with the shortest critical path."""
        return min(
            self._iter_partitions(),
            key=lambda part: (
                max(
                    model.latency_ms(Stage.ROLLOUT, part.n_rollout),
                    model.latency_ms(Stage.TRAIN, part.n_train),
                ),
                part.n_rollout,
            ),
        )

    def _absorb_slack(self, partition: Partition) -> ClockTargets:
        """Downclock the faster pool as far as the critical path allows."""
        rollout_ms = self.frequency_model.latency_ms(Stage.ROLLOUT, partition.n_rollout)
        train_ms = self.frequency_model.latency_ms(Stage.TRAIN, partition.n_train)
        faster = Stage.ROLLOUT if rollout_ms <= train_ms else Stage.TRAIN
        budget_ms = max(rollout_ms, train_ms)
        mhz = self.frequency_model.lowest_clock_within(
            faster, partition.size_of(faster), budget_ms
        )
        # A lock at the boost clock is not a lock: report it as unlocked so the
        # arm's non-zero lock count stays honest.
        if mhz >= self.device.boost_mhz:
            return ClockTargets()
        return ClockTargets().with_stage(faster, mhz)

    def _evaluate(
        self, arm: Arm, partition: Partition, targets: ClockTargets
    ) -> SpatialPlan:
        """Forecast a configuration on the hardware every arm shares.

        The forecast always comes from the frequency-aware model, so an arm
        that planned from the unenhanced boost anchors is scored on what its
        choice really costs rather than on what it assumed.
        """
        model = self.frequency_model
        return SpatialPlan(
            arm=arm,
            partition=partition,
            targets=targets,
            rollout_ms=model.latency_ms(
                Stage.ROLLOUT, partition.n_rollout, targets.rollout_mhz
            ),
            train_ms=model.latency_ms(
                Stage.TRAIN, partition.n_train, targets.train_mhz
            ),
            rollout_power_w=model.power_w(
                Stage.ROLLOUT, partition.n_rollout, targets.rollout_mhz
            ),
            train_power_w=model.power_w(
                Stage.TRAIN, partition.n_train, targets.train_mhz
            ),
            idle_w=self.device.idle_w,
        )

    def forecast(
        self, arm: Arm, partition: Partition, targets: ClockTargets
    ) -> SpatialPlan:
        """Forecast an externally chosen configuration, such as a retargeted one.

        Args:
            arm: The arm the configuration belongs to.
            partition: The split the pools run on.
            targets: SM clock locks to forecast.

        Returns:
            The cost model's forecast for that configuration.
        """
        return self._evaluate(arm, partition, targets)
