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

"""Frequency-aware co-design of RLinf's disaggregated rollout and training pools.

The package splits the world between the two pools and picks an SM clock for
each, so the pool that would otherwise idle at the boost clock spends the
inter-pool slack instead of burning it. Nothing here imports ``torch`` or
``ray``: the planner, the clock writer and the benchmark runner all work on a
CPU, and the benchmark's ``--dry-run`` mode touches no device at all.
"""

from rlinf.clockstrider.async_dvfs import (
    AsyncClockStats,
    ClockBackend,
    ClockDaemonBackend,
    DeltaLatestAsyncClock,
    DryRunClockBackend,
    NvmlClockBackend,
    transition_energy_j,
    transition_overhead_j,
)
from rlinf.clockstrider.closed_loop import (
    ClockTargets,
    ClosedLoopController,
    ClosedLoopReport,
    ControlAction,
    ControlEvent,
    Phase,
    StageSample,
)
from rlinf.clockstrider.cost_model import (
    BoostAnchorCostModel,
    Calibration,
    CalibrationSample,
    DeviceFamily,
    FrequencyAwareCostModel,
    MapeReport,
    Regime,
    Stage,
    StageAnchor,
    StageCostModel,
    device_family_names,
    fit_models,
    get_device_family,
    load_calibration,
    reference_calibration,
)
from rlinf.clockstrider.dynamic_transition import (
    DrainSample,
    DynamicTransitionPlanner,
    MigrationAlgo,
    MigrationAssignment,
    PhasePlan,
    ReleasePlan,
    ReleaseRule,
    RolloutInstanceReport,
    SchedulerTopology,
    SeqGroupWork,
    TransitionDecision,
    TransitionPhase,
    TransitionPlan,
    TransitionRule,
    TransitionWorkload,
    default_topology,
    synthetic_workload,
)
from rlinf.clockstrider.spatial_planner import (
    Arm,
    ArmCapabilities,
    Partition,
    SpatialPlan,
    SpatialPlanner,
)

__all__ = [
    "Arm",
    "ArmCapabilities",
    "AsyncClockStats",
    "BoostAnchorCostModel",
    "Calibration",
    "CalibrationSample",
    "ClockBackend",
    "ClockDaemonBackend",
    "ClockTargets",
    "ClosedLoopController",
    "ClosedLoopReport",
    "ControlAction",
    "ControlEvent",
    "DeltaLatestAsyncClock",
    "DeviceFamily",
    "DrainSample",
    "DryRunClockBackend",
    "DynamicTransitionPlanner",
    "FrequencyAwareCostModel",
    "MapeReport",
    "MigrationAlgo",
    "MigrationAssignment",
    "NvmlClockBackend",
    "Partition",
    "Phase",
    "PhasePlan",
    "Regime",
    "ReleasePlan",
    "ReleaseRule",
    "RolloutInstanceReport",
    "SchedulerTopology",
    "SeqGroupWork",
    "SpatialPlan",
    "SpatialPlanner",
    "Stage",
    "StageAnchor",
    "StageCostModel",
    "StageSample",
    "TransitionDecision",
    "TransitionPhase",
    "TransitionPlan",
    "TransitionRule",
    "TransitionWorkload",
    "default_topology",
    "device_family_names",
    "fit_models",
    "get_device_family",
    "load_calibration",
    "reference_calibration",
    "synthetic_workload",
    "transition_energy_j",
    "transition_overhead_j",
]
