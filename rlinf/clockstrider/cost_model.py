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

"""Stage throughput and power curves for disaggregated rollout and training pools.

Two models answer the same question from the same sparse calibration. The
unenhanced :class:`BoostAnchorCostModel` knows one nominal boost-clock
throughput anchor per stage and is frequency-oblivious. The
:class:`FrequencyAwareCostModel` fits a two-term roofline latency curve and a
DVFS power curve from a handful of locked-clock anchors, so it predicts
``T_roll(N_roll, f_roll)`` and ``T_train(N_train, f_train)`` anywhere inside the
calibrated clock range.

The shipped reference curves are nominal, normalized to each family's boost
clock, and exist so the planner has usable defaults. Replace them with measured
anchors through :func:`load_calibration`.
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

SCHEMA_VERSION = "1.0.0"


class Stage(Enum):
    """A disaggregated pool of one RL iteration."""

    ROLLOUT = "rollout"
    TRAIN = "train"


class Regime(Enum):
    """Which resource bounds a stage, and therefore how clock-sensitive it is."""

    BANDWIDTH = "bandwidth"
    POWER_CAP = "power_cap"


@dataclass(frozen=True)
class DeviceFamily:
    """Clock and power envelope of one accelerator family.

    Attributes:
        name: Lower-case family key used on the command line.
        boost_mhz: Nominal boost SM clock, and the normalization point of every
            calibration curve.
        min_lock_mhz: Lowest clock the curves are calibrated for. The models
            refuse to predict below it rather than extrapolate.
        step_mhz: Granularity of the hardware's locked-clock grid.
        tdp_w: Board power limit.
        idle_w: Board power of an allocated but idle device.
    """

    name: str
    boost_mhz: int
    min_lock_mhz: int
    step_mhz: int
    tdp_w: float
    idle_w: float

    def lock_grid(self) -> tuple[int, ...]:
        """Return the selectable locked clocks, highest first.

        Returns:
            Descending multiples of ``step_mhz`` inside
            ``[min_lock_mhz, boost_mhz]``, always including ``boost_mhz``.
        """
        top = self.boost_mhz - self.boost_mhz % self.step_mhz
        grid = [
            mhz
            for mhz in range(top, self.min_lock_mhz - 1, -self.step_mhz)
            if mhz >= self.min_lock_mhz
        ]
        if self.boost_mhz not in grid:
            grid.insert(0, self.boost_mhz)
        return tuple(grid)

    def clamp(self, mhz: int) -> int:
        """Snap a requested clock onto the lock grid, rounding down.

        Args:
            mhz: Requested SM clock in MHz.

        Returns:
            The highest grid point not above ``mhz``, or ``min_lock_mhz``.
        """
        for grid_mhz in self.lock_grid():
            if grid_mhz <= mhz:
                return grid_mhz
        return self.min_lock_mhz


DEVICE_FAMILIES: dict[str, DeviceFamily] = {
    "h100": DeviceFamily("h100", 1980, 750, 15, 700.0, 75.0),
    "5090": DeviceFamily("5090", 2550, 1100, 15, 575.0, 30.0),
    "h200": DeviceFamily("h200", 1980, 750, 15, 700.0, 80.0),
    "b300": DeviceFamily("b300", 1965, 900, 15, 1400.0, 150.0),
}


def get_device_family(name: str) -> DeviceFamily:
    """Look up a device family by its command-line key.

    Args:
        name: Family key, for example ``"h100"``.

    Returns:
        The matching :class:`DeviceFamily`.

    Raises:
        KeyError: If no family carries that key.
    """
    if name not in DEVICE_FAMILIES:
        raise KeyError(
            f"unknown device family {name!r}; expected one of {sorted(DEVICE_FAMILIES)}"
        )
    return DEVICE_FAMILIES[name]


@dataclass(frozen=True)
class CalibrationSample:
    """One locked-clock point of a stage's DVFS curve.

    Attributes:
        mhz: Locked SM clock the point was taken at.
        t_ratio: Stage latency divided by the latency at the boost clock.
        p_ratio: Board power divided by the power at the boost clock.
    """

    mhz: int
    t_ratio: float
    p_ratio: float


@dataclass(frozen=True)
class StageAnchor:
    """Absolute throughput and power of one stage at its reference pool size.

    ``boost_ms`` is what the stage measures at the boost clock, with the board's
    power cap already clipping it. ``power_cap_derate`` is how much faster a
    vendor-nominal boost anchor claims the same stage is, so
    ``boost_ms / power_cap_derate`` is what the unenhanced
    :class:`BoostAnchorCostModel` believes.

    Attributes:
        regime: Which resource bounds the stage.
        ref_gpus: Pool size ``boost_ms`` and ``boost_power_w`` were taken at.
        boost_ms: Measured per-step latency at the boost clock, in milliseconds.
        boost_power_w: Measured per-GPU board power at the boost clock.
        scaling_efficiency: Strong-scaling exponent, ``1.0`` being linear.
        power_cap_derate: Measured boost latency over vendor-nominal boost
            latency; ``1.0`` when the stage never hits the power cap.
    """

    regime: Regime
    ref_gpus: int
    boost_ms: float
    boost_power_w: float
    scaling_efficiency: float
    power_cap_derate: float

    @property
    def nominal_boost_ms(self) -> float:
        """Per-step latency a vendor-nominal boost anchor predicts."""
        return self.boost_ms / self.power_cap_derate


# Nominal curves, normalized to each family's boost clock. Rollout decode is
# bandwidth-bound and barely tracks the SM clock; the training step is
# compute-bound and runs into the board power cap at boost.
REFERENCE_CURVES: dict[str, dict[Stage, tuple[CalibrationSample, ...]]] = {
    "h100": {
        Stage.ROLLOUT: (
            CalibrationSample(1980, 1.000, 1.000),
            CalibrationSample(1755, 1.021, 0.905),
            CalibrationSample(1500, 1.058, 0.800),
            CalibrationSample(1350, 1.089, 0.742),
            CalibrationSample(1200, 1.131, 0.687),
            CalibrationSample(1050, 1.191, 0.636),
            CalibrationSample(900, 1.274, 0.589),
            CalibrationSample(750, 1.398, 0.546),
        ),
        Stage.TRAIN: (
            CalibrationSample(1980, 1.000, 1.000),
            CalibrationSample(1755, 1.085, 0.880),
            CalibrationSample(1500, 1.213, 0.751),
            CalibrationSample(1350, 1.312, 0.683),
            CalibrationSample(1200, 1.437, 0.619),
            CalibrationSample(1050, 1.606, 0.560),
            CalibrationSample(900, 1.840, 0.505),
            CalibrationSample(750, 2.180, 0.455),
        ),
    },
    "5090": {
        Stage.ROLLOUT: (
            CalibrationSample(2550, 1.000, 1.000),
            CalibrationSample(2300, 1.028, 0.898),
            CalibrationSample(2100, 1.056, 0.825),
            CalibrationSample(1900, 1.090, 0.757),
            CalibrationSample(1700, 1.132, 0.692),
            CalibrationSample(1500, 1.187, 0.631),
            CalibrationSample(1300, 1.262, 0.574),
            CalibrationSample(1100, 1.367, 0.521),
        ),
        Stage.TRAIN: (
            CalibrationSample(2550, 1.000, 1.000),
            CalibrationSample(2300, 1.089, 0.866),
            CalibrationSample(2100, 1.172, 0.769),
            CalibrationSample(1900, 1.272, 0.681),
            CalibrationSample(1700, 1.395, 0.599),
            CalibrationSample(1500, 1.552, 0.524),
            CalibrationSample(1300, 1.761, 0.456),
            CalibrationSample(1100, 2.053, 0.394),
        ),
    },
    "h200": {
        Stage.ROLLOUT: (
            CalibrationSample(1980, 1.000, 1.000),
            CalibrationSample(1755, 1.014, 0.912),
            CalibrationSample(1500, 1.039, 0.812),
            CalibrationSample(1350, 1.061, 0.757),
            CalibrationSample(1200, 1.092, 0.704),
            CalibrationSample(1050, 1.137, 0.654),
            CalibrationSample(900, 1.199, 0.608),
            CalibrationSample(750, 1.292, 0.566),
        ),
        Stage.TRAIN: (
            CalibrationSample(1980, 1.000, 1.000),
            CalibrationSample(1755, 1.079, 0.884),
            CalibrationSample(1500, 1.199, 0.758),
            CalibrationSample(1350, 1.291, 0.691),
            CalibrationSample(1200, 1.408, 0.628),
            CalibrationSample(1050, 1.566, 0.569),
            CalibrationSample(900, 1.785, 0.514),
            CalibrationSample(750, 2.105, 0.464),
        ),
    },
    "b300": {
        Stage.ROLLOUT: (
            CalibrationSample(1965, 1.000, 1.000),
            CalibrationSample(1800, 1.018, 0.922),
            CalibrationSample(1650, 1.040, 0.853),
            CalibrationSample(1500, 1.067, 0.789),
            CalibrationSample(1350, 1.101, 0.729),
            CalibrationSample(1200, 1.146, 0.673),
            CalibrationSample(1050, 1.209, 0.621),
            CalibrationSample(900, 1.298, 0.573),
        ),
        Stage.TRAIN: (
            CalibrationSample(1965, 1.000, 1.000),
            CalibrationSample(1800, 1.062, 0.898),
            CalibrationSample(1650, 1.132, 0.806),
            CalibrationSample(1500, 1.215, 0.721),
            CalibrationSample(1350, 1.317, 0.643),
            CalibrationSample(1200, 1.443, 0.572),
            CalibrationSample(1050, 1.607, 0.508),
            CalibrationSample(900, 1.827, 0.451),
        ),
    },
}

# Nominal per-stage anchors for a 7B-class policy on an eight-GPU pool. The
# training step carries the power-cap derate; rollout decode does not hit it.
REFERENCE_ANCHORS: dict[str, dict[Stage, StageAnchor]] = {
    "h100": {
        Stage.ROLLOUT: StageAnchor(Regime.BANDWIDTH, 8, 8400.0, 520.0, 0.90, 1.000),
        Stage.TRAIN: StageAnchor(Regime.POWER_CAP, 8, 9800.0, 610.0, 0.85, 1.085),
    },
    "5090": {
        Stage.ROLLOUT: StageAnchor(Regime.BANDWIDTH, 8, 11900.0, 430.0, 0.90, 1.000),
        Stage.TRAIN: StageAnchor(Regime.POWER_CAP, 8, 13900.0, 510.0, 0.85, 1.085),
    },
    "h200": {
        Stage.ROLLOUT: StageAnchor(Regime.BANDWIDTH, 8, 7200.0, 540.0, 0.90, 1.000),
        Stage.TRAIN: StageAnchor(Regime.POWER_CAP, 8, 8400.0, 640.0, 0.85, 1.085),
    },
    "b300": {
        Stage.ROLLOUT: StageAnchor(Regime.BANDWIDTH, 8, 4500.0, 1000.0, 0.90, 1.000),
        Stage.TRAIN: StageAnchor(Regime.POWER_CAP, 8, 5250.0, 1180.0, 0.85, 1.085),
    },
}


@dataclass(frozen=True)
class Calibration:
    """Everything a cost model needs for one device family.

    Attributes:
        device: The family the curves and anchors were taken on.
        anchors: Absolute throughput and power per stage.
        curves: DVFS curve samples per stage, boost point first.
    """

    device: DeviceFamily
    anchors: Mapping[Stage, StageAnchor]
    curves: Mapping[Stage, tuple[CalibrationSample, ...]]

    def sparse(self, n_anchors: int = 2) -> Calibration:
        """Keep only the boost point and the lowest points of every curve.

        Args:
            n_anchors: How many curve points to keep per stage, at least two.

        Returns:
            A calibration whose curves hold ``n_anchors`` points each, so a
            model fitted on it has seen the sparse end of the clock range only.

        Raises:
            ValueError: If fewer than two points are requested.
        """
        if n_anchors < 2:
            raise ValueError(f"need at least 2 anchors to fit a curve, got {n_anchors}")
        sparse_curves = {}
        for stage, curve in self.curves.items():
            ordered = sorted(curve, key=lambda s: s.mhz, reverse=True)
            kept = [ordered[0], *ordered[-(n_anchors - 1) :]]
            sparse_curves[stage] = tuple(
                sorted({s.mhz: s for s in kept}.values(), key=lambda s: -s.mhz)
            )
        return Calibration(self.device, dict(self.anchors), sparse_curves)

    def holdout(
        self, fitted: Calibration
    ) -> dict[Stage, tuple[CalibrationSample, ...]]:
        """Return the curve points that ``fitted`` was not given.

        Args:
            fitted: The sparse calibration a model was fitted on.

        Returns:
            Per stage, the samples of this calibration whose clocks are absent
            from ``fitted``.
        """
        return {
            stage: tuple(
                s
                for s in curve
                if s.mhz not in {f.mhz for f in fitted.curves.get(stage, ())}
            )
            for stage, curve in self.curves.items()
        }


def reference_calibration(family: str) -> Calibration:
    """Build the shipped nominal calibration of a device family.

    Args:
        family: Family key, for example ``"b300"``.

    Returns:
        A :class:`Calibration` holding the family's reference anchors and curves.
    """
    device = get_device_family(family)
    return Calibration(
        device=device,
        anchors=dict(REFERENCE_ANCHORS[family]),
        curves=dict(REFERENCE_CURVES[family]),
    )


def load_calibration(path: str | Path) -> Calibration:
    """Read measured anchors and curves from a calibration JSON file.

    Args:
        path: File written in the schema documented on
            :data:`SCHEMA_VERSION`: ``device_family`` plus a ``stages`` object
            carrying ``regime``, ``ref_gpus``, ``boost_ms``, ``boost_power_w``,
            ``scaling_efficiency``, ``power_cap_derate`` and a ``curve`` list of
            ``{mhz, t_ratio, p_ratio}`` points.

    Returns:
        The calibration described by the file.

    Raises:
        ValueError: If the schema version or a stage key is not recognized, or
            a curve is missing its boost point.
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    version = doc.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"calibration schema_version must be {SCHEMA_VERSION!r}, found {version!r}"
        )
    device = get_device_family(doc["device_family"])
    anchors: dict[Stage, StageAnchor] = {}
    curves: dict[Stage, tuple[CalibrationSample, ...]] = {}
    for key, body in doc["stages"].items():
        stage = Stage(key)
        anchors[stage] = StageAnchor(
            regime=Regime(body["regime"]),
            ref_gpus=int(body["ref_gpus"]),
            boost_ms=float(body["boost_ms"]),
            boost_power_w=float(body["boost_power_w"]),
            scaling_efficiency=float(body["scaling_efficiency"]),
            power_cap_derate=float(body["power_cap_derate"]),
        )
        curve = tuple(
            CalibrationSample(
                int(point["mhz"]), float(point["t_ratio"]), float(point["p_ratio"])
            )
            for point in body["curve"]
        )
        if not any(point.mhz == device.boost_mhz for point in curve):
            raise ValueError(
                f"stage {key!r} curve must include the boost point "
                f"{device.boost_mhz} MHz, found {sorted(p.mhz for p in curve)}"
            )
        curves[stage] = curve
    missing = {stage.value for stage in Stage} - {stage.value for stage in anchors}
    if missing:
        raise ValueError(f"calibration is missing stages {sorted(missing)}")
    return Calibration(device=device, anchors=anchors, curves=curves)


@dataclass(frozen=True)
class MapeReport:
    """Holdout accuracy of a cost model on curve points it was not fitted on.

    Attributes:
        latency_mape_pct: Mean absolute percentage error of ``t_ratio``.
        power_mape_pct: Mean absolute percentage error of ``p_ratio``.
        n_samples: How many holdout points the errors average over.
    """

    latency_mape_pct: float
    power_mape_pct: float
    n_samples: int


class StageCostModel(ABC):
    """Latency and power of a disaggregated stage as a function of pool and clock.

    Subclasses differ only in how they read the DVFS curve: the unenhanced
    baseline ignores it, the frequency-aware model fits it.
    """

    name: str

    def __init__(self, calibration: Calibration) -> None:
        """Bind a model to one device family's calibration.

        Args:
            calibration: Anchors and curves to predict from.
        """
        self.calibration = calibration
        self.device = calibration.device
        self.anchors = calibration.anchors

    @abstractmethod
    def t_ratio(self, stage: Stage, mhz: int) -> float:
        """Latency at ``mhz`` divided by latency at the boost clock."""

    @abstractmethod
    def p_ratio(self, stage: Stage, mhz: int) -> float:
        """Board power at ``mhz`` divided by power at the boost clock."""

    @abstractmethod
    def boost_latency_ms(self, stage: Stage) -> float:
        """Per-step latency this model believes the stage hits at boost."""

    def effective_mhz(self, mhz: int) -> int:
        """Resolve an unlocked target to the boost clock.

        Args:
            mhz: Locked SM clock, or ``0`` for unlocked.

        Returns:
            ``mhz``, or the family's boost clock when ``mhz`` is ``0``.

        Raises:
            ValueError: If ``mhz`` falls outside the calibrated clock range.
        """
        if mhz == 0:
            return self.device.boost_mhz
        if not self.device.min_lock_mhz <= mhz <= self.device.boost_mhz:
            raise ValueError(
                f"{mhz} MHz is outside the calibrated range "
                f"[{self.device.min_lock_mhz}, {self.device.boost_mhz}] of "
                f"{self.device.name}"
            )
        return mhz

    def latency_ms(self, stage: Stage, n_gpus: int, mhz: int = 0) -> float:
        """Per-step stage latency, the ``T_roll`` and ``T_train`` of the planner.

        Args:
            stage: Rollout or training pool.
            n_gpus: Size of that pool.
            mhz: Locked SM clock, or ``0`` for unlocked.

        Returns:
            Milliseconds per step.

        Raises:
            ValueError: If ``n_gpus`` is not positive.
        """
        if n_gpus <= 0:
            raise ValueError(f"pool size must be positive, got {n_gpus}")
        anchor = self.anchors[stage]
        scale = (anchor.ref_gpus / n_gpus) ** anchor.scaling_efficiency
        return self.boost_latency_ms(stage) * scale * self.t_ratio(stage, mhz)

    def power_w(self, stage: Stage, n_gpus: int, mhz: int = 0) -> float:
        """Pool board power while the stage runs.

        Args:
            stage: Rollout or training pool.
            n_gpus: Size of that pool.
            mhz: Locked SM clock, or ``0`` for unlocked.

        Returns:
            Watts drawn by all ``n_gpus`` devices together.

        Raises:
            ValueError: If ``n_gpus`` is not positive.
        """
        if n_gpus <= 0:
            raise ValueError(f"pool size must be positive, got {n_gpus}")
        anchor = self.anchors[stage]
        return n_gpus * anchor.boost_power_w * self.p_ratio(stage, mhz)

    def holdout_mape(
        self, holdout: Mapping[Stage, Sequence[CalibrationSample]]
    ) -> MapeReport:
        """Score the model against curve points it was not fitted on.

        Args:
            holdout: Per stage, the withheld calibration samples.

        Returns:
            Mean absolute percentage error for latency and power.

        Raises:
            ValueError: If no holdout sample was supplied.
        """
        t_errors: list[float] = []
        p_errors: list[float] = []
        for stage, samples in holdout.items():
            for sample in samples:
                t_errors.append(
                    abs(self.t_ratio(stage, sample.mhz) - sample.t_ratio)
                    / sample.t_ratio
                )
                p_errors.append(
                    abs(self.p_ratio(stage, sample.mhz) - sample.p_ratio)
                    / sample.p_ratio
                )
        if not t_errors:
            raise ValueError("holdout_mape needs at least one withheld sample, got 0")
        return MapeReport(
            latency_mape_pct=100.0 * math.fsum(t_errors) / len(t_errors),
            power_mape_pct=100.0 * math.fsum(p_errors) / len(p_errors),
            n_samples=len(t_errors),
        )


class BoostAnchorCostModel(StageCostModel):
    """Unenhanced baseline: one nominal boost throughput anchor, no clock term.

    This is what RLinf's placement reasons with today. It reads a stage's
    vendor-nominal boost throughput, so it neither sees the board power cap
    clipping the training step nor predicts anything about a locked clock.
    """

    name = "boost_anchor"

    def t_ratio(self, stage: Stage, mhz: int) -> float:
        """Always ``1.0``: the baseline has no clock term.

        Args:
            stage: Rollout or training pool.
            mhz: Locked SM clock, validated but otherwise unused.

        Returns:
            ``1.0``.
        """
        self.effective_mhz(mhz)
        return 1.0

    def p_ratio(self, stage: Stage, mhz: int) -> float:
        """Always ``1.0``: the baseline has no DVFS power curve.

        Args:
            stage: Rollout or training pool.
            mhz: Locked SM clock, validated but otherwise unused.

        Returns:
            ``1.0``.
        """
        self.effective_mhz(mhz)
        return 1.0

    def boost_latency_ms(self, stage: Stage) -> float:
        """Vendor-nominal boost latency, before the power cap clips it.

        Args:
            stage: Rollout or training pool.

        Returns:
            Milliseconds per step at the reference pool size.
        """
        return self.anchors[stage].nominal_boost_ms


class FrequencyAwareCostModel(StageCostModel):
    """Roofline latency and DVFS power fitted from sparse locked-clock anchors.

    Latency splits into a clock-insensitive share ``a`` (HBM and network) and a
    share that scales with the inverse clock:
    ``t_ratio(f) = a + (1 - a) * f_boost / f``. Power rises from the idle floor
    with a fitted exponent: ``p_ratio(f) = i + (1 - i) * (f / f_boost) ** g``.
    Both forms pass through the boost point by construction, so one extra anchor
    per stage pins each parameter.
    """

    name = "frequency_aware"

    def __init__(self, calibration: Calibration) -> None:
        """Fit the per-stage curve parameters from the calibration anchors.

        Args:
            calibration: Anchors and curves to fit. Curves may be sparse; the
                boost point plus one lower point per stage is enough.
        """
        super().__init__(calibration)
        self._idle_frac = calibration.device.idle_w / calibration.device.tdp_w
        self._insensitive: dict[Stage, float] = {}
        self._power_exponent: dict[Stage, float] = {}
        for stage, curve in calibration.curves.items():
            self._insensitive[stage] = self._fit_insensitive_share(curve)
            self._power_exponent[stage] = self._fit_power_exponent(curve)

    def _lower_anchors(
        self, curve: Sequence[CalibrationSample]
    ) -> tuple[CalibrationSample, ...]:
        """Return the curve points below the boost clock, highest first."""
        boost = self.device.boost_mhz
        below = tuple(sorted((s for s in curve if s.mhz < boost), key=lambda s: -s.mhz))
        if not below:
            raise ValueError(
                f"fitting a DVFS curve needs a point below {boost} MHz, "
                f"found only {sorted(s.mhz for s in curve)}"
            )
        return below

    def _fit_insensitive_share(self, curve: Sequence[CalibrationSample]) -> float:
        """Least-squares fit of the clock-insensitive latency share."""
        boost = self.device.boost_mhz
        # t_ratio - x = a * (1 - x) with x = f_boost / f, so a is a one-parameter
        # least-squares fit through the boost point.
        numerator = 0.0
        denominator = 0.0
        for sample in self._lower_anchors(curve):
            x = boost / sample.mhz
            numerator += (sample.t_ratio - x) * (1.0 - x)
            denominator += (1.0 - x) ** 2
        return min(max(numerator / denominator, 0.0), 1.0)

    def _fit_power_exponent(self, curve: Sequence[CalibrationSample]) -> float:
        """Least-squares fit of the DVFS power exponent above the idle floor."""
        boost = self.device.boost_mhz
        numerator = 0.0
        denominator = 0.0
        for sample in self._lower_anchors(curve):
            dynamic = (sample.p_ratio - self._idle_frac) / (1.0 - self._idle_frac)
            if dynamic <= 0.0:
                raise ValueError(
                    f"power ratio {sample.p_ratio} at {sample.mhz} MHz sits at or "
                    f"below the idle floor {self._idle_frac:.3f}; recalibrate"
                )
            log_clock = math.log(sample.mhz / boost)
            numerator += math.log(dynamic) * log_clock
            denominator += log_clock**2
        return numerator / denominator

    def t_ratio(self, stage: Stage, mhz: int) -> float:
        """Fitted latency ratio at a locked clock.

        Args:
            stage: Rollout or training pool.
            mhz: Locked SM clock, or ``0`` for unlocked.

        Returns:
            Latency at ``mhz`` over latency at boost, at least ``1.0``.
        """
        clock = self.effective_mhz(mhz)
        share = self._insensitive[stage]
        return share + (1.0 - share) * self.device.boost_mhz / clock

    def p_ratio(self, stage: Stage, mhz: int) -> float:
        """Fitted board-power ratio at a locked clock.

        Args:
            stage: Rollout or training pool.
            mhz: Locked SM clock, or ``0`` for unlocked.

        Returns:
            Power at ``mhz`` over power at boost.
        """
        clock = self.effective_mhz(mhz)
        dynamic = (clock / self.device.boost_mhz) ** self._power_exponent[stage]
        return self._idle_frac + (1.0 - self._idle_frac) * dynamic

    def boost_latency_ms(self, stage: Stage) -> float:
        """Measured boost latency, with the board power cap already clipping it.

        Args:
            stage: Rollout or training pool.

        Returns:
            Milliseconds per step at the reference pool size.
        """
        return self.anchors[stage].boost_ms

    def lowest_clock_within(self, stage: Stage, n_gpus: int, budget_ms: float) -> int:
        """Lowest grid clock whose stage latency still fits a latency budget.

        This is how the planner spends inter-pool slack: the faster pool drops
        as far as it can without becoming the critical path.

        Args:
            stage: Rollout or training pool.
            n_gpus: Size of that pool.
            budget_ms: Latency the stage must stay at or under.

        Returns:
            The lowest calibrated grid clock meeting the budget, or ``0`` when
            even the boost clock misses it.
        """
        for mhz in reversed(self.device.lock_grid()):
            if self.latency_ms(stage, n_gpus, mhz) <= budget_ms:
                return mhz
        return 0


def fit_models(
    calibration: Calibration, *, n_anchors: int = 2
) -> tuple[BoostAnchorCostModel, FrequencyAwareCostModel, Calibration]:
    """Fit both models on the same sparse slice of one calibration.

    Args:
        calibration: Dense calibration to slice.
        n_anchors: Curve points per stage the models may see.

    Returns:
        The unenhanced baseline, the frequency-aware model, and the sparse
        calibration both were fitted on.
    """
    sparse = calibration.sparse(n_anchors)
    return BoostAnchorCostModel(sparse), FrequencyAwareCostModel(sparse), sparse


def stages_in_regime(calibration: Calibration, regime: Regime) -> tuple[Stage, ...]:
    """List the stages a calibration places in one bounding regime.

    Args:
        calibration: Calibration to inspect.
        regime: Bounding resource to select on.

    Returns:
        The matching stages, in :class:`Stage` declaration order.
    """
    return tuple(
        stage
        for stage in Stage
        if stage in calibration.anchors and calibration.anchors[stage].regime is regime
    )


def device_family_names() -> tuple[str, ...]:
    """Return every supported device family key.

    Returns:
        Family keys in declaration order.
    """
    return tuple(DEVICE_FAMILIES)
