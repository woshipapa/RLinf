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

"""Online controller that retargets SM clocks from measured inter-stage slack.

The planner picks clocks from a calibration; the run then drifts. This
controller watches the slack between the rollout and training pools and moves
the faster pool's clock, one grid notch at a time, until the slack is spent. A
safety veto restores the boost clock the moment the pool it downclocked turns
into the critical path.

Every decision is a pure function of the samples seen so far, and warmup
samples are observed but never acted on, so an arm replays identically.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum

from rlinf.clockstrider.cost_model import DeviceFamily, Stage


class Phase(Enum):
    """Whether a step counts towards the measured window."""

    INIT = "init"
    PREWARM = "prewarm"
    WARMUP = "warmup"
    MEASURED = "measured"

    @property
    def is_measured(self) -> bool:
        """Whether a step in this phase enters timed and energy windows."""
        return self is Phase.MEASURED


class ControlAction(Enum):
    """What the controller decided for one measured sample."""

    HOLD = "hold"
    STEP_DOWN = "step_down"
    VETO = "veto"


@dataclass(frozen=True)
class ClockTargets:
    """SM clock locks for the two disaggregated pools.

    Attributes:
        rollout_mhz: Lock for the rollout pool, ``0`` meaning unlocked.
        train_mhz: Lock for the training pool, ``0`` meaning unlocked.
    """

    rollout_mhz: int = 0
    train_mhz: int = 0

    def of(self, stage: Stage) -> int:
        """Return one stage's lock.

        Args:
            stage: Rollout or training pool.

        Returns:
            SM clock in MHz, ``0`` meaning unlocked.
        """
        return self.rollout_mhz if stage is Stage.ROLLOUT else self.train_mhz

    def with_stage(self, stage: Stage, mhz: int) -> ClockTargets:
        """Return a copy with one stage's lock replaced.

        Args:
            stage: Rollout or training pool.
            mhz: New SM clock in MHz, ``0`` meaning unlocked.

        Returns:
            The updated targets.
        """
        if stage is Stage.ROLLOUT:
            return replace(self, rollout_mhz=mhz)
        return replace(self, train_mhz=mhz)

    @property
    def nonzero_lock_count(self) -> int:
        """How many pools carry an explicit, non-boost lock."""
        return sum(1 for mhz in (self.rollout_mhz, self.train_mhz) if mhz != 0)

    def rank_targets(self, n_rollout: int, n_train: int) -> dict[int, int]:
        """Expand the pool locks to per-device targets.

        Ranks ``[0, n_rollout)`` host the rollout pool and
        ``[n_rollout, n_rollout + n_train)`` the training pool, matching how the
        planner lays the pools out.

        Args:
            n_rollout: Rollout pool size.
            n_train: Training pool size.

        Returns:
            Device index to SM clock in MHz.
        """
        targets = dict.fromkeys(range(n_rollout), self.rollout_mhz)
        targets.update(
            dict.fromkeys(range(n_rollout, n_rollout + n_train), self.train_mhz)
        )
        return targets


@dataclass(frozen=True)
class StageSample:
    """One observed RL step, as the controller sees it.

    Attributes:
        step: Global step index, counted from the first init step.
        phase: Which window the step belongs to.
        rollout_ms: Measured rollout stage latency.
        train_ms: Measured training stage latency.
    """

    step: int
    phase: Phase
    rollout_ms: float
    train_ms: float

    def latency_of(self, stage: Stage) -> float:
        """Return one stage's measured latency.

        Args:
            stage: Rollout or training pool.

        Returns:
            Milliseconds.
        """
        return self.rollout_ms if stage is Stage.ROLLOUT else self.train_ms

    @property
    def critical_path_ms(self) -> float:
        """Latency of the slower pool, which sets the step time."""
        return max(self.rollout_ms, self.train_ms)

    @property
    def faster_stage(self) -> Stage:
        """The pool with slack. Ties resolve to rollout."""
        return Stage.ROLLOUT if self.rollout_ms <= self.train_ms else Stage.TRAIN

    @property
    def slack_ms(self) -> float:
        """Milliseconds the faster pool finishes ahead of the critical path."""
        return abs(self.rollout_ms - self.train_ms)


@dataclass(frozen=True)
class ControlEvent:
    """One target change the controller made.

    Attributes:
        step: Step the decision was taken on.
        action: Which transition fired.
        stage: Pool whose lock moved.
        from_mhz: Lock before the change, ``0`` meaning unlocked.
        to_mhz: Lock after the change, ``0`` meaning unlocked.
    """

    step: int
    action: ControlAction
    stage: Stage
    from_mhz: int
    to_mhz: int


@dataclass(frozen=True)
class ClosedLoopReport:
    """What the controller did over one arm.

    Attributes:
        feedback_evals: Measured samples the controller evaluated. Warmup,
            prewarm and init samples are excluded.
        applied_step_downs: Step-downs that moved a lock.
        applied_vetoes: Safety vetoes that restored a boost clock.
        targets_changed: Target changes in total, the sum of the two above.
        events: Every change, in the order it fired.
    """

    feedback_evals: int = 0
    applied_step_downs: int = 0
    applied_vetoes: int = 0
    targets_changed: int = 0
    events: tuple[ControlEvent, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """Return the report as JSON-serializable counters and events.

        Returns:
            A mapping with the four counters and a list of event records.
        """
        return {
            "feedback_evals": self.feedback_evals,
            "applied_step_downs": self.applied_step_downs,
            "applied_vetoes": self.applied_vetoes,
            "targets_changed": self.targets_changed,
            "events": [
                {
                    "step": event.step,
                    "action": event.action.value,
                    "stage": event.stage.value,
                    "from_mhz": event.from_mhz,
                    "to_mhz": event.to_mhz,
                }
                for event in self.events
            ],
        }


class ClosedLoopController:
    """Moves pool clocks from measured slack, with a boost-restoring veto.

    The controller owns the clock targets of one run. Feed it every step
    through :meth:`observe`; it returns new targets only when it changed them,
    so the caller can hand the change straight to the rank's async clock writer.
    """

    def __init__(
        self,
        device: DeviceFamily,
        *,
        initial: ClockTargets,
        warmup_steps: int,
        slack_guard_frac: float = 0.04,
        veto_margin_frac: float = 0.01,
        patience: int = 2,
        notches_per_step_down: int = 4,
    ) -> None:
        """Configure the control law for one device family.

        Args:
            device: Family whose lock grid the targets move on.
            initial: Targets the planner chose, the starting point.
            warmup_steps: Steps at the head of the run whose samples are
                observed but never acted on.
            slack_guard_frac: Slack, as a fraction of the critical path, that
                must persist before a step-down fires.
            veto_margin_frac: How close the controlled pool may come to the
                critical path before the veto restores boost.
            patience: Consecutive qualifying measured samples a step-down needs.
            notches_per_step_down: Lock-grid notches one step-down moves.

        Raises:
            ValueError: If a threshold or count is outside its valid range.
        """
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
        if patience < 1 or notches_per_step_down < 1:
            raise ValueError(
                f"patience and notches_per_step_down must be at least 1, got "
                f"{patience} and {notches_per_step_down}"
            )
        if not 0.0 < slack_guard_frac < 1.0 or not 0.0 <= veto_margin_frac < 1.0:
            raise ValueError(
                f"slack_guard_frac must be in (0, 1) and veto_margin_frac in "
                f"[0, 1), got {slack_guard_frac} and {veto_margin_frac}"
            )
        self.device = device
        self.warmup_steps = warmup_steps
        self.slack_guard_frac = slack_guard_frac
        self.veto_margin_frac = veto_margin_frac
        self.patience = patience
        self.notches_per_step_down = notches_per_step_down
        self._grid = device.lock_grid()
        self._targets = initial
        self._streak = 0
        self._feedback_evals = 0
        self._step_downs = 0
        self._vetoes = 0
        self._events: list[ControlEvent] = []

    @property
    def targets(self) -> ClockTargets:
        """Current clock targets."""
        return self._targets

    @property
    def report(self) -> ClosedLoopReport:
        """Counters and events accumulated so far."""
        return ClosedLoopReport(
            feedback_evals=self._feedback_evals,
            applied_step_downs=self._step_downs,
            applied_vetoes=self._vetoes,
            targets_changed=self._step_downs + self._vetoes,
            events=tuple(self._events),
        )

    def observe(self, sample: StageSample) -> ClockTargets | None:
        """Feed one step to the control law.

        Args:
            sample: The step's phase and measured stage latencies.

        Returns:
            New targets when the law changed them, otherwise ``None``.

        Raises:
            ValueError: If a measured sample carries a non-positive latency, or
                its phase disagrees with ``warmup_steps``.
        """
        # Warmup isolation: observed for bookkeeping, never evaluated, so the
        # measured window starts from exactly the planner's targets.
        if not sample.phase.is_measured:
            if sample.step >= self.warmup_steps:
                raise ValueError(
                    f"step {sample.step} is marked {sample.phase.value} but "
                    f"warmup_steps is {self.warmup_steps}; measured steps start "
                    f"at {self.warmup_steps}"
                )
            return None
        if sample.step < self.warmup_steps:
            raise ValueError(
                f"step {sample.step} is marked measured but the first "
                f"{self.warmup_steps} steps are warmup"
            )
        if sample.rollout_ms <= 0.0 or sample.train_ms <= 0.0:
            raise ValueError(
                f"measured step {sample.step} needs positive stage latencies, "
                f"got rollout={sample.rollout_ms} train={sample.train_ms}"
            )
        self._feedback_evals += 1

        # Safety first: a pool we downclocked that has become the critical path,
        # or come within the veto margin of it, goes back to boost immediately.
        veto = self._veto(sample)
        if veto is not None:
            return veto
        return self._step_down(sample)

    def _veto(self, sample: StageSample) -> ClockTargets | None:
        """Restore boost on a locked pool that has overtaken the other one.

        Absorbing slack deliberately parks the locked pool just under the
        critical path, so the veto fires only once that pool has passed its
        peer by more than the margin and become the bottleneck itself.
        """
        for stage in Stage:
            locked = self._targets.of(stage)
            if locked == 0:
                continue
            peer_ms = max(
                sample.latency_of(other) for other in Stage if other is not stage
            )
            if sample.latency_of(stage) > peer_ms * (1.0 + self.veto_margin_frac):
                self._targets = self._targets.with_stage(stage, 0)
                self._vetoes += 1
                self._streak = 0
                self._events.append(
                    ControlEvent(sample.step, ControlAction.VETO, stage, locked, 0)
                )
                return self._targets
        return None

    def _step_down(self, sample: StageSample) -> ClockTargets | None:
        """Drop the faster pool one move down the grid once slack persists."""
        if sample.slack_ms < sample.critical_path_ms * self.slack_guard_frac:
            self._streak = 0
            return None
        self._streak += 1
        if self._streak < self.patience:
            return None
        stage = sample.faster_stage
        current = self._targets.of(stage) or self.device.boost_mhz
        target = self._lower(current)
        if target == current:
            return None
        self._targets = self._targets.with_stage(stage, target)
        self._step_downs += 1
        self._streak = 0
        self._events.append(
            ControlEvent(
                sample.step,
                ControlAction.STEP_DOWN,
                stage,
                self._lock_of(current),
                target,
            )
        )
        return self._targets

    def _lower(self, mhz: int) -> int:
        """Return the clock ``notches_per_step_down`` grid points below ``mhz``."""
        index = self._grid.index(self.device.clamp(mhz))
        return self._grid[min(index + self.notches_per_step_down, len(self._grid) - 1)]

    def _lock_of(self, mhz: int) -> int:
        """Report an unlocked pool as ``0`` in an event, not as the boost clock."""
        return 0 if mhz == self.device.boost_mhz else mhz
