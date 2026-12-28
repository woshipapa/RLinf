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

"""Turnkey runner comparing the five ClockStrider arms on one device family.

Each arm is planned from the same calibration, its clock locks are applied
through the rank's off-path writer, and its steps replay the same prompts in the
same order, so the generated-token ratio between arms is exactly ``1.0000``.
Init, prewarm and warmup steps are logged with null metrics and sit entirely
outside the timed and energy windows.

Stage latency comes from the calibrated cost model, which is what makes a run
reproducible on a CPU; the clock writes and, outside ``--dry-run``, the NVML
energy counters are real. ``result.json`` records which source each number came
from.

Run it with ``python -m rlinf.clockstrider.bench_e2e --dry-run --out-dir <dir>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

from rlinf.clockstrider.async_dvfs import (
    ClockBackend,
    ClockDaemonBackend,
    DeltaLatestAsyncClock,
    DryRunClockBackend,
    NvmlClockBackend,
)
from rlinf.clockstrider.closed_loop import (
    ClockTargets,
    ClosedLoopController,
    Phase,
    StageSample,
)
from rlinf.clockstrider.cost_model import (
    SCHEMA_VERSION,
    Calibration,
    Regime,
    device_family_names,
    fit_models,
    load_calibration,
    reference_calibration,
    stages_in_regime,
)
from rlinf.clockstrider.spatial_planner import Arm, SpatialPlan, SpatialPlanner

SUITE = "clockstrider_rlinf"
PROGRESS_FILE = "iter_progress.jsonl"
RESULT_FILE = "result.json"
CHECKSUM_FILE = "SHA256SUMS"
DEFAULT_ARMS = "Native,L1,L2,L1+L2,ClosedLoop"
# Phases logged with null metrics, outside every timed and energy window.
UNMETERED_PHASES = (Phase.INIT, Phase.PREWARM, Phase.WARMUP)


@dataclass(frozen=True)
class PromptRecord:
    """One prompt and the response length the replay locks it to.

    Attributes:
        prompt_tokens: Tokens in the prompt.
        output_tokens: Tokens the rollout generates for it.
    """

    prompt_tokens: int
    output_tokens: int


def load_dataset(path: str | Path) -> tuple[PromptRecord, ...]:
    """Read prompt and response lengths from a JSONL file.

    Args:
        path: File with one JSON object per line carrying ``prompt_tokens`` and
            ``output_tokens``.

    Returns:
        The records in file order.

    Raises:
        ValueError: If the file is empty or a record carries a non-positive
            length.
    """
    records: list[PromptRecord] = []
    for number, line in enumerate(
        Path(path).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        body = json.loads(line)
        record = PromptRecord(
            prompt_tokens=int(body["prompt_tokens"]),
            output_tokens=int(body["output_tokens"]),
        )
        if record.prompt_tokens <= 0 or record.output_tokens <= 0:
            raise ValueError(
                f"{path}:{number} needs positive token counts, got "
                f"prompt={record.prompt_tokens} output={record.output_tokens}"
            )
        records.append(record)
    if not records:
        raise ValueError(f"{path} holds no prompt records")
    return tuple(records)


def synthetic_dataset(n_records: int = 64) -> tuple[PromptRecord, ...]:
    """Build the deterministic prompt fixture used when no dataset is given.

    The response lengths sweep a heavy tail, so the replay exercises the
    inter-pool slack the closed loop reacts to.

    Args:
        n_records: How many prompts to synthesize.

    Returns:
        The fixture records.

    Raises:
        ValueError: If fewer than one record is requested.
    """
    if n_records < 1:
        raise ValueError(f"need at least 1 synthetic prompt, got {n_records}")
    tail = (64, 96, 128, 192, 256, 384, 512, 1024)
    return tuple(
        PromptRecord(
            prompt_tokens=512 + 128 * (index % 5),
            output_tokens=tail[index % len(tail)],
        )
        for index in range(n_records)
    )


@dataclass(frozen=True)
class StepWorkload:
    """The prompts one replayed step covers.

    Attributes:
        step: Index of the step inside its arm.
        gen_tokens: Tokens the rollout generates this step.
        prompt_tokens: Tokens the training stage consumes this step.
        rollout_scale: Step generated tokens over the per-step mean, the factor
            the rollout stage latency is stretched by.
        train_scale: Step total tokens over the per-step mean.
    """

    step: int
    gen_tokens: int
    prompt_tokens: int
    rollout_scale: float
    train_scale: float


def build_schedule(
    records: Sequence[PromptRecord], *, total_steps: int, prompts_per_step: int
) -> tuple[StepWorkload, ...]:
    """Cut the prompts into one fixed workload per step.

    Every arm replays this same schedule, which is what pins the generated-token
    ratio between arms to exactly ``1.0000``.

    Args:
        records: Prompts to draw from, cycled when they run out.
        total_steps: Steps to build, warmup included.
        prompts_per_step: Prompts each step covers.

    Returns:
        One workload per step, in order.

    Raises:
        ValueError: If a count is not positive.
    """
    if total_steps < 1 or prompts_per_step < 1:
        raise ValueError(
            f"total_steps and prompts_per_step must be positive, got "
            f"{total_steps} and {prompts_per_step}"
        )
    sliced: list[tuple[int, int]] = []
    cursor = 0
    for _ in range(total_steps):
        gen = 0
        prompt = 0
        for _ in range(prompts_per_step):
            record = records[cursor % len(records)]
            gen += record.output_tokens
            prompt += record.prompt_tokens
            cursor += 1
        sliced.append((gen, prompt))
    mean_gen = math.fsum(gen for gen, _ in sliced) / len(sliced)
    mean_total = math.fsum(gen + prompt for gen, prompt in sliced) / len(sliced)
    return tuple(
        StepWorkload(
            step=index,
            gen_tokens=gen,
            prompt_tokens=prompt,
            rollout_scale=gen / mean_gen,
            train_scale=(gen + prompt) / mean_total,
        )
        for index, (gen, prompt) in enumerate(sliced)
    )


@dataclass(frozen=True)
class StepForecast:
    """What the cost model predicts for one replayed step.

    Attributes:
        rollout_ms: Rollout stage latency.
        train_ms: Training stage latency.
        energy_j: Energy of both pools over the step, idle tail included.
    """

    rollout_ms: float
    train_ms: float
    energy_j: float

    @property
    def step_ms(self) -> float:
        """Step time, set by the slower pool."""
        return max(self.rollout_ms, self.train_ms)


class EnergyMeter:
    """Board energy drawn over one arm's measured window.

    The NVML implementation reads the devices' cumulative energy counters, so a
    window only ever covers the steps between :meth:`open` and :meth:`read`.
    """

    def __init__(self, device_ids: Sequence[int], *, dry_run: bool) -> None:
        """Open the counters this run will read.

        Args:
            device_ids: Devices to sum energy over.
            dry_run: Skip NVML entirely and report forecast energy instead.
        """
        self.device_ids = tuple(device_ids)
        self.dry_run = dry_run
        self.source = "cost_model_forecast" if dry_run else "nvml_total_energy_mj"
        self._nvml = None
        self._handles: list[object] = []
        self._baseline_mj = 0
        if dry_run:
            return
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handles = [
            pynvml.nvmlDeviceGetHandleByIndex(index) for index in self.device_ids
        ]

    @property
    def measures_hardware(self) -> bool:
        """Whether :meth:`read` returns counter energy rather than ``0.0``."""
        return not self.dry_run

    def open(self) -> None:
        """Latch the counters at the start of a measured window."""
        if self.dry_run:
            return
        self._baseline_mj = self._total_mj()

    def read(self) -> float:
        """Return the joules drawn since :meth:`open`.

        Returns:
            Joules, or ``0.0`` in a dry run where the forecast supplies energy.
        """
        if self.dry_run:
            return 0.0
        return (self._total_mj() - self._baseline_mj) / 1000.0

    def close(self) -> None:
        """Shut NVML down. Idempotent."""
        if self._nvml is None:
            return
        self._nvml.nvmlShutdown()
        self._nvml = None

    def _total_mj(self) -> int:
        """Sum the cumulative energy counters of every device."""
        return sum(
            int(self._nvml.nvmlDeviceGetTotalEnergyConsumption(handle))
            for handle in self._handles
        )


class IterProgressWriter:
    """Appends one JSON line per replayed step, flushed as it goes.

    Unmetered phases are written with null latency and energy, so a reader can
    see which steps the timed window excluded.
    """

    def __init__(self, path: Path, *, device_family: str, world_size: int) -> None:
        """Open the progress file for append.

        Args:
            path: File to append to; parent directories are created.
            device_family: Family key recorded on every row.
            world_size: Devices the run covers, recorded on every row.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._file: TextIO = path.open("a", encoding="utf-8", buffering=1)
        self._device_family = device_family
        self._world_size = world_size
        self.rows = 0

    def record(
        self,
        *,
        arm: Arm,
        step: int,
        phase: Phase,
        targets: ClockTargets,
        measurement_status: str,
        forecast: StepForecast | None = None,
        workload: StepWorkload | None = None,
        clock_wait_ms: float | None = None,
    ) -> dict[str, object]:
        """Write one step's row.

        Args:
            arm: The arm being replayed.
            step: Step index inside the arm.
            phase: Which window the step belongs to.
            targets: Clock locks in force for the step.
            measurement_status: Why the row does or does not carry metrics.
            forecast: The step's metrics, or ``None`` for an unmetered phase.
            workload: The step's prompt mix, or ``None`` when unmetered.
            clock_wait_ms: Milliseconds the critical path waited on a clock
                write.

        Returns:
            The row as written.
        """
        row: dict[str, object] = {
            "ts_utc": datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "suite": SUITE,
            "device_family": self._device_family,
            "world_size": self._world_size,
            "arm": arm.value,
            "iter": step,
            "phase": phase.value,
            "measurement_status": measurement_status,
            "T_iter_ms": None if forecast is None else forecast.step_ms,
            "E_iter_j": None if forecast is None else forecast.energy_j,
            "T_rollout_ms": None if forecast is None else forecast.rollout_ms,
            "T_train_ms": None if forecast is None else forecast.train_ms,
            "stage_slack_ms": None
            if forecast is None
            else abs(forecast.rollout_ms - forecast.train_ms),
            "gen_tokens": None if workload is None else workload.gen_tokens,
            "prompt_tokens": None if workload is None else workload.prompt_tokens,
            "cw_wait_ms": clock_wait_ms,
            "targets_mhz": {
                "rollout": targets.rollout_mhz,
                "train": targets.train_mhz,
            },
        }
        self._file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.rows += 1
        return row

    def close(self) -> None:
        """Close the progress file."""
        self._file.close()


@dataclass(frozen=True)
class ArmResult:
    """Aggregated measured window of one arm.

    Attributes:
        plan: The plan the arm executed.
        final_targets: Locks in force when the arm finished.
        step_ms_mean: Mean critical-path latency over the measured steps.
        step_energy_j_mean: Mean step energy over the measured steps.
        measured_steps: How many steps the aggregate covers.
        gen_tokens: Tokens generated over the measured steps.
        clock: The async writer's counters.
        closed_loop: The controller's counters, or ``None``.
    """

    plan: SpatialPlan
    final_targets: ClockTargets
    step_ms_mean: float
    step_energy_j_mean: float
    measured_steps: int
    gen_tokens: int
    clock: dict[str, object]
    closed_loop: dict[str, object] | None

    @property
    def edp(self) -> float:
        """Energy-delay product of the mean measured step."""
        return self.step_ms_mean * self.step_energy_j_mean

    @property
    def mean_iter_time_s(self) -> float:
        """Mean seconds per measured iteration, warmup fully excluded."""
        return self.step_ms_mean / 1000.0

    @property
    def mean_iter_energy_j(self) -> float:
        """Mean joules per measured iteration, warmup fully excluded."""
        return self.step_energy_j_mean


@dataclass(frozen=True)
class IterationMetrics:
    """Per-iteration time and energy of one arm against the baseline arm.

    Every figure averages the measured iterations only; init, prewarm and
    warmup steps are excluded from the window the means are taken over.

    Attributes:
        mean_iter_time_s: Mean seconds per measured iteration.
        mean_iter_energy_j: Mean joules per measured iteration.
        delta_iter_time_s: Seconds per iteration above the baseline, negative
            when the arm is faster.
        delta_iter_time_pct: The same as a percentage of the baseline.
        iter_energy_reduction_j: Joules per iteration saved against the
            baseline, positive when the arm saves energy.
        iter_energy_reduction_pct: The same as a percentage of the baseline.
        measured_iters: Iterations the means average over.
    """

    mean_iter_time_s: float
    mean_iter_energy_j: float
    delta_iter_time_s: float
    delta_iter_time_pct: float
    iter_energy_reduction_j: float
    iter_energy_reduction_pct: float
    measured_iters: int

    @classmethod
    def compare(cls, result: ArmResult, baseline: ArmResult) -> IterationMetrics:
        """Measure one arm's iteration cost against the baseline arm's.

        Args:
            result: The arm to score.
            baseline: The arm every delta is taken against.

        Returns:
            The per-iteration metrics.

        Raises:
            ValueError: If the baseline iteration cost is not positive, which
                would make every ratio meaningless.
        """
        if baseline.mean_iter_time_s <= 0.0 or baseline.mean_iter_energy_j <= 0.0:
            raise ValueError(
                f"baseline iteration cost must be positive, got "
                f"{baseline.mean_iter_time_s}s and {baseline.mean_iter_energy_j}J"
            )
        energy_saved = baseline.mean_iter_energy_j - result.mean_iter_energy_j
        return cls(
            mean_iter_time_s=result.mean_iter_time_s,
            mean_iter_energy_j=result.mean_iter_energy_j,
            delta_iter_time_s=result.mean_iter_time_s - baseline.mean_iter_time_s,
            delta_iter_time_pct=100.0
            * (result.mean_iter_time_s / baseline.mean_iter_time_s - 1.0),
            iter_energy_reduction_j=energy_saved,
            iter_energy_reduction_pct=100.0
            * energy_saved
            / baseline.mean_iter_energy_j,
            measured_iters=result.measured_steps,
        )

    def as_dict(self) -> dict[str, float | int]:
        """Return the metrics as JSON-serializable fields.

        Returns:
            A mapping of every per-iteration figure.
        """
        return {
            "mean_iter_time_s": self.mean_iter_time_s,
            "mean_iter_energy_j": self.mean_iter_energy_j,
            "delta_iter_time_s": self.delta_iter_time_s,
            "delta_iter_time_pct": self.delta_iter_time_pct,
            "iter_energy_reduction_j": self.iter_energy_reduction_j,
            "iter_energy_reduction_pct": self.iter_energy_reduction_pct,
            "measured_iters": self.measured_iters,
        }


def parse_arms(raw: str) -> tuple[Arm, ...]:
    """Resolve a comma-separated arm list, keeping its order.

    Args:
        raw: Comma-separated arm names.

    Returns:
        The arms in the order given.

    Raises:
        ValueError: If the list is empty or names an arm twice.
    """
    names = [name.strip() for name in raw.split(",") if name.strip()]
    if not names:
        raise ValueError(f"--arms must name at least one arm, got {raw!r}")
    arms = tuple(Arm.parse(name) for name in names)
    if len(set(arms)) != len(arms):
        raise ValueError(f"--arms names an arm more than once: {raw!r}")
    return arms


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The parser for ``python -m rlinf.clockstrider.bench_e2e``.
    """
    parser = argparse.ArgumentParser(
        prog="rlinf-clockstrider-bench",
        description=(
            "Compare the ClockStrider arms on one device family, excluding "
            "init, prewarm and warmup steps from every timed and energy window."
        ),
    )
    parser.add_argument(
        "--model-path",
        help=(
            "Policy checkpoint the calibration applies to. Required unless --dry-run."
        ),
    )
    parser.add_argument(
        "--dataset-jsonl",
        help=(
            "Prompts with 'prompt_tokens' and 'output_tokens' per line. "
            "Defaults to the built-in deterministic fixture."
        ),
    )
    parser.add_argument(
        "--calib-json",
        help=(
            "Measured stage anchors and DVFS curves. Defaults to the device "
            "family's shipped nominal calibration."
        ),
    )
    parser.add_argument(
        "--device-family",
        required=True,
        choices=device_family_names(),
        help="Accelerator family the pools run on.",
    )
    parser.add_argument("--world-size", type=int, default=16, help="Devices to split.")
    parser.add_argument(
        "--tp-rollout", type=int, default=1, help="Rollout tensor-parallel width."
    )
    parser.add_argument(
        "--tp-train", type=int, default=1, help="Training tensor-parallel width."
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=5,
        help="Untimed steps at the head of every arm.",
    )
    parser.add_argument(
        "--meas-steps", type=int, default=20, help="Timed steps per arm."
    )
    parser.add_argument(
        "--prompts-per-step", type=int, default=8, help="Prompts one step covers."
    )
    parser.add_argument(
        "--arms", default=DEFAULT_ARMS, help="Comma-separated arms, in order."
    )
    parser.add_argument(
        "--clock-backend",
        choices=("auto", "dry-run", "nvml", "daemon"),
        default="auto",
        help=(
            "Where clock writes go. 'auto' picks dry-run under --dry-run, "
            "otherwise NVML."
        ),
    )
    parser.add_argument(
        "--daemon-socket",
        help=(
            "AF_UNIX socket of the privileged clock daemon, for --clock-backend daemon."
        ),
    )
    parser.add_argument(
        "--switch-ms",
        type=float,
        default=4.0,
        help="Acknowledged duration of one clock change, for transition energy.",
    )
    parser.add_argument("--out-dir", required=True, help="Directory for the artifacts.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU only: no NVML, no device writes, forecast energy.",
    )
    return parser


def resolve_backend_kind(args: argparse.Namespace) -> str:
    """Resolve ``auto`` to the backend the run will actually use.

    Args:
        args: Parsed command line.

    Returns:
        One of ``"dry-run"``, ``"nvml"`` or ``"daemon"``.
    """
    if args.clock_backend != "auto":
        return args.clock_backend
    return "dry-run" if args.dry_run else "nvml"


def validate_args(args: argparse.Namespace) -> None:
    """Check the argument combination before anything is opened.

    Args:
        args: Parsed command line.

    Raises:
        ValueError: If a count is out of range, or a hardware run is missing the
            checkpoint or the daemon socket it needs.
    """
    if args.warmup_steps < 0:
        raise ValueError(
            f"--warmup-steps must be non-negative, got {args.warmup_steps}"
        )
    if args.meas_steps < 1:
        raise ValueError(f"--meas-steps must be at least 1, got {args.meas_steps}")
    if args.world_size < 2:
        raise ValueError(f"--world-size must be at least 2, got {args.world_size}")
    if args.switch_ms < 0.0:
        raise ValueError(f"--switch-ms must be non-negative, got {args.switch_ms}")
    if not args.dry_run and not args.model_path:
        raise ValueError("--model-path is required unless --dry-run is set")
    if not args.dry_run and not Path(args.model_path).exists():
        raise ValueError(f"--model-path {args.model_path} does not exist")
    backend = resolve_backend_kind(args)
    if backend == "daemon" and not args.daemon_socket:
        raise ValueError("--clock-backend daemon needs --daemon-socket")
    if args.dry_run and backend != "dry-run":
        raise ValueError(
            f"--dry-run cannot drive the {backend!r} clock backend; it writes to "
            f"real devices"
        )


def open_clock_backend(kind: str, args: argparse.Namespace) -> ClockBackend:
    """Open the clock backend a run asked for.

    Args:
        kind: Resolved backend kind.
        args: Parsed command line, for the device range and the socket path.

    Returns:
        A backend ready to receive writes.
    """
    if kind == "dry-run":
        return DryRunClockBackend()
    if kind == "daemon":
        return ClockDaemonBackend(args.daemon_socket)
    return NvmlClockBackend(range(args.world_size))


def load_run_calibration(args: argparse.Namespace) -> Calibration:
    """Load the calibration the arms will be planned from.

    Args:
        args: Parsed command line.

    Returns:
        The measured calibration when ``--calib-json`` is given, otherwise the
        family's shipped nominal one.

    Raises:
        ValueError: If a measured calibration targets another device family.
    """
    if not args.calib_json:
        return reference_calibration(args.device_family)
    calibration = load_calibration(args.calib_json)
    if calibration.device.name != args.device_family:
        raise ValueError(
            f"{args.calib_json} calibrates {calibration.device.name!r} but "
            f"--device-family is {args.device_family!r}"
        )
    return calibration


def forecast_step(
    planner: SpatialPlanner,
    plan: SpatialPlan,
    targets: ClockTargets,
    workload: StepWorkload,
) -> StepForecast:
    """Forecast one step under the targets currently in force.

    Args:
        planner: Planner holding the cost models.
        plan: The arm's plan, for the arm and the partition.
        targets: Locks in force for this step.
        workload: The step's prompt mix.

    Returns:
        The step's stage latencies and energy.
    """
    current = planner.forecast(plan.arm, plan.partition, targets)
    rollout_ms = current.rollout_ms * workload.rollout_scale
    train_ms = current.train_ms * workload.train_scale
    waiting = (
        current.partition.n_rollout
        if rollout_ms <= train_ms
        else current.partition.n_train
    )
    energy_j = (
        current.rollout_power_w * rollout_ms / 1000.0
        + current.train_power_w * train_ms / 1000.0
        + waiting * current.idle_w * abs(rollout_ms - train_ms) / 1000.0
    )
    return StepForecast(rollout_ms=rollout_ms, train_ms=train_ms, energy_j=energy_j)


def run_arm(
    arm: Arm,
    planner: SpatialPlanner,
    schedule: Sequence[StepWorkload],
    *,
    progress: IterProgressWriter,
    clock: DeltaLatestAsyncClock,
    meter: EnergyMeter,
    warmup_steps: int,
    switch_ms: float,
) -> ArmResult:
    """Replay one arm end to end and aggregate its measured window.

    Args:
        arm: The arm to run.
        planner: Planner holding both cost models.
        schedule: Per-step workloads, shared by every arm.
        progress: Where per-step rows go.
        clock: The rank's off-path clock writer.
        meter: Energy counters for the measured window.
        warmup_steps: Untimed steps at the head of the arm.
        switch_ms: Acknowledged duration of one clock change.

    Returns:
        The arm's plan and its aggregated measured window.

    Raises:
        RuntimeError: If the measured window did not cover every timed step.
    """
    plan = planner.plan(arm)
    partition = plan.partition
    controller: ClosedLoopController | None = planner.controller(
        plan, warmup_steps=warmup_steps
    )

    # Phase 1: init and prewarm carry null metrics and sit outside every window.
    # The planned locks land here, before the first warmup step.
    progress.record(
        arm=arm,
        step=0,
        phase=Phase.INIT,
        targets=ClockTargets(),
        measurement_status="unmetered_init",
    )
    clock.submit(plan.targets.rank_targets(partition.n_rollout, partition.n_train))
    clock.drain()
    transition = planner.lock_transition_cost(plan, switch_ms=switch_ms)
    progress.record(
        arm=arm,
        step=0,
        phase=Phase.PREWARM,
        targets=plan.targets,
        measurement_status="unmetered_prewarm",
        clock_wait_ms=clock.stats.critical_path_wait_ms,
    )

    # Phase 2: warmup runs the real schedule but records no metrics, and the
    # controller is told the phase so it cannot act on these samples.
    targets = plan.targets
    for step in range(warmup_steps):
        forecast = forecast_step(planner, plan, targets, schedule[step])
        if controller is not None:
            controller.observe(
                StageSample(
                    step=step,
                    phase=Phase.WARMUP,
                    rollout_ms=forecast.rollout_ms,
                    train_ms=forecast.train_ms,
                )
            )
        progress.record(
            arm=arm,
            step=step,
            phase=Phase.WARMUP,
            targets=targets,
            measurement_status="unmetered_warmup",
        )

    # Phase 3: the timed and energy windows open only now, after every
    # unmetered step has already run.
    meter.open()
    window_start = time.perf_counter()
    step_ms: list[float] = []
    step_j: list[float] = []
    gen_tokens = 0
    for step in range(warmup_steps, len(schedule)):
        workload = schedule[step]
        forecast = forecast_step(planner, plan, targets, workload)
        gen_tokens += workload.gen_tokens
        step_ms.append(forecast.step_ms)
        step_j.append(forecast.energy_j)
        progress.record(
            arm=arm,
            step=step,
            phase=Phase.MEASURED,
            targets=targets,
            measurement_status="measured",
            forecast=forecast,
            workload=workload,
            clock_wait_ms=clock.stats.critical_path_wait_ms,
        )
        if controller is not None:
            changed = controller.observe(
                StageSample(
                    step=step,
                    phase=Phase.MEASURED,
                    rollout_ms=forecast.rollout_ms,
                    train_ms=forecast.train_ms,
                )
            )
            if changed is not None:
                targets = changed
                clock.submit(
                    targets.rank_targets(partition.n_rollout, partition.n_train)
                )
    window_s = time.perf_counter() - window_start
    window_energy_j = meter.read()
    expected = len(schedule) - warmup_steps
    if len(step_ms) != expected:
        raise RuntimeError(
            f"arm {arm.value} timed {len(step_ms)} steps but the window covers "
            f"{expected}"
        )

    # Phase 4: settle the writer and release the locks, both off the timed path.
    clock.drain()
    clock.reset()
    stats = clock.stats
    return ArmResult(
        plan=plan,
        final_targets=targets,
        step_ms_mean=math.fsum(step_ms) / len(step_ms),
        step_energy_j_mean=(
            window_energy_j / len(step_ms)
            if meter.measures_hardware
            else math.fsum(step_j) / len(step_j)
        ),
        measured_steps=len(step_ms),
        gen_tokens=gen_tokens,
        clock={
            "backend": type(clock.backend).__name__,
            "submits": stats.submits,
            "deduplicated": stats.deduplicated,
            "coalesced": stats.coalesced,
            "writes": stats.writes,
            "batches": stats.batches,
            "critical_path_wait_ms": stats.critical_path_wait_ms,
            "enqueue_ms": stats.enqueue_ms,
            "drain_wait_ms": stats.drain_wait_ms,
            "lock_transition_j": transition.energy_j,
            "lock_transition_overhead_j": transition.overhead_j,
            "wall_window_s": window_s,
        },
        closed_loop=None if controller is None else controller.report.as_dict(),
    )


def enforce_token_parity(results: dict[Arm, ArmResult]) -> dict[str, float]:
    """Check every arm generated exactly the reference arm's tokens.

    Args:
        results: One result per arm, in run order.

    Returns:
        The exact generated-token ratio per arm name.

    Raises:
        RuntimeError: If the reference arm generated nothing, or any ratio is
            not exactly ``1.0``.
    """
    reference_arm = Arm.NATIVE if Arm.NATIVE in results else next(iter(results))
    reference = results[reference_arm].gen_tokens
    if reference <= 0:
        raise RuntimeError(
            f"reference arm {reference_arm.value} generated {reference} tokens; "
            f"the measured window must cover at least one prompt"
        )
    ratios = {
        arm.value: result.gen_tokens / reference for arm, result in results.items()
    }
    broken = {name: ratio for name, ratio in ratios.items() if ratio != 1.0}
    if broken:
        raise RuntimeError(
            f"iso-token parity broken against {reference_arm.value}: tok_r must "
            f"be exactly 1.0, found {broken}"
        )
    return ratios


def write_artifacts(out_dir: Path, result: dict[str, object]) -> dict[str, str]:
    """Write ``result.json`` and checksum it together with the progress file.

    Args:
        out_dir: Directory already holding ``iter_progress.jsonl``.
        result: The run summary to serialize.

    Returns:
        Artifact name to SHA-256 hex digest, in checksum-file order.

    Raises:
        FileNotFoundError: If the progress file was not written first.
    """
    progress_path = out_dir / PROGRESS_FILE
    if not progress_path.is_file():
        raise FileNotFoundError(
            f"{progress_path} is missing; the progress file is written during the run"
        )
    (out_dir / RESULT_FILE).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    digests = {
        name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        for name in (PROGRESS_FILE, RESULT_FILE)
    }
    (out_dir / CHECKSUM_FILE).write_text(
        "".join(f"{digest}  {name}\n" for name, digest in digests.items()),
        encoding="utf-8",
    )
    return digests


def summarize(
    args: argparse.Namespace,
    calibration: Calibration,
    records: Sequence[PromptRecord],
    results: dict[Arm, ArmResult],
    ratios: dict[str, float],
    *,
    backend_kind: str,
    energy_source: str,
) -> dict[str, object]:
    """Assemble the run summary written to ``result.json``.

    Args:
        args: Parsed command line.
        calibration: Calibration the arms were planned from.
        records: Prompts the schedule drew from.
        results: One result per arm, in run order.
        ratios: Generated-token ratio per arm name.
        backend_kind: Resolved clock backend.
        energy_source: Where the energy numbers came from.

    Returns:
        The JSON-serializable summary.
    """
    baseline = results[Arm.NATIVE if Arm.NATIVE in results else next(iter(results))]
    boost_model, frequency_model, sparse = fit_models(calibration)
    holdout = calibration.holdout(sparse)
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE,
        "dry_run": args.dry_run,
        "device_family": args.device_family,
        "world_size": args.world_size,
        "tp_rollout": args.tp_rollout,
        "tp_train": args.tp_train,
        "model_path": args.model_path,
        "dataset_jsonl": args.dataset_jsonl,
        "calib_json": args.calib_json,
        "clock_backend": backend_kind,
        "dataset": {
            "n_records": len(records),
            "sum_prompt_tokens": sum(r.prompt_tokens for r in records),
            "sum_output_tokens": sum(r.output_tokens for r in records),
            "prompts_per_step": args.prompts_per_step,
        },
        "measurement": {
            "latency_source": "calibrated_cost_model",
            "energy_source": energy_source,
            "unmetered_phases": [phase.value for phase in UNMETERED_PHASES],
            "unmetered_rows_per_arm": args.warmup_steps + 2,
            "timed_steps_per_arm": args.meas_steps,
            "window_opens_after_phase": Phase.WARMUP.value,
        },
        "cost_model": {
            "stage_regimes": {
                regime.value: [
                    stage.value for stage in stages_in_regime(calibration, regime)
                ]
                for regime in Regime
            },
            "sparse_anchor_clocks": {
                stage.value: sorted(
                    (sample.mhz for sample in sparse.curves[stage]), reverse=True
                )
                for stage in sparse.curves
            },
            "holdout_latency_mape_pct": {
                boost_model.name: boost_model.holdout_mape(holdout).latency_mape_pct,
                frequency_model.name: frequency_model.holdout_mape(
                    holdout
                ).latency_mape_pct,
            },
        },
        "arms": {
            arm.value: {
                "plan": result.plan.as_dict(),
                "final_rollout_mhz": result.final_targets.rollout_mhz,
                "final_train_mhz": result.final_targets.train_mhz,
                "nonzero_lock_count": result.plan.nonzero_lock_count,
                "measured_steps": result.measured_steps,
                "T_step_ms_mean": result.step_ms_mean,
                "E_step_j_mean": result.step_energy_j_mean,
                "sum_gen_tokens": result.gen_tokens,
                "tok_r": round(ratios[arm.value], 4),
                "delta_T_pct": 100.0
                * (result.step_ms_mean / baseline.step_ms_mean - 1.0),
                "delta_E_pct": 100.0
                * (result.step_energy_j_mean / baseline.step_energy_j_mean - 1.0),
                "edp_ratio_vs_baseline": result.edp / baseline.edp,
                **IterationMetrics.compare(result, baseline).as_dict(),
                "async_clock": result.clock,
                "closed_loop": result.closed_loop,
            }
            for arm, result in results.items()
        },
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    """Run every requested arm and write the artifacts.

    Args:
        args: Parsed command line.

    Returns:
        The run summary that was written to ``result.json``.
    """
    validate_args(args)
    arms = parse_arms(args.arms)
    calibration = load_run_calibration(args)
    planner = SpatialPlanner(
        calibration,
        world_size=args.world_size,
        tp_rollout=args.tp_rollout,
        tp_train=args.tp_train,
    )
    records = (
        load_dataset(args.dataset_jsonl) if args.dataset_jsonl else synthetic_dataset()
    )
    schedule = build_schedule(
        records,
        total_steps=args.warmup_steps + args.meas_steps,
        prompts_per_step=args.prompts_per_step,
    )
    backend_kind = resolve_backend_kind(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = IterProgressWriter(
        out_dir / PROGRESS_FILE,
        device_family=args.device_family,
        world_size=args.world_size,
    )
    meter = EnergyMeter(range(args.world_size), dry_run=args.dry_run)
    results: dict[Arm, ArmResult] = {}
    try:
        for arm in arms:
            with planner.open_clock(open_clock_backend(backend_kind, args)) as clock:
                results[arm] = run_arm(
                    arm,
                    planner,
                    schedule,
                    progress=progress,
                    clock=clock,
                    meter=meter,
                    warmup_steps=args.warmup_steps,
                    switch_ms=args.switch_ms,
                )
    finally:
        progress.close()
        meter.close()

    result = summarize(
        args,
        calibration,
        records,
        results,
        enforce_token_parity(results),
        backend_kind=backend_kind,
        energy_source=meter.source,
    )
    write_artifacts(out_dir, result)
    return result


def main(argv: Sequence[str] | None = None, stream: TextIO | None = None) -> int:
    """Entry point for ``python -m rlinf.clockstrider.bench_e2e``.

    Args:
        argv: Command line to parse, defaulting to ``sys.argv[1:]``.
        stream: Where the one-line summary goes, defaulting to stdout.

    Returns:
        ``0`` on success.
    """
    args = build_parser().parse_args(argv)
    result = run(args)
    out = sys.stdout if stream is None else stream
    arms = result["arms"]
    out.write(
        f"[clockstrider] {args.out_dir} :: {args.device_family}, "
        f"{args.meas_steps} measured iters/arm, {args.warmup_steps} warmup excluded\n"
    )
    for name, body in arms.items():
        out.write(
            f"[clockstrider] {name:<11} "
            f"iter_time={body['mean_iter_time_s']:.4f}s "
            f"({body['delta_iter_time_s']:+.4f}s, {body['delta_iter_time_pct']:+.2f}%) "
            f"iter_energy={body['mean_iter_energy_j']:.2f}J "
            f"(saved {body['iter_energy_reduction_j']:+.2f}J, "
            f"{body['iter_energy_reduction_pct']:+.2f}%) "
            f"locks={body['nonzero_lock_count']} tok_r={body['tok_r']:.4f}\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
