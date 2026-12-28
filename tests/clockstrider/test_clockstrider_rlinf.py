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

"""Contract tests for the ClockStrider frequency-aware co-design package."""

import hashlib
import io
import json
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from rlinf.clockstrider.async_dvfs import (
    DeltaLatestAsyncClock,
    DryRunClockBackend,
    transition_energy_j,
    transition_overhead_j,
)
from rlinf.clockstrider.bench_e2e import (
    CHECKSUM_FILE,
    PROGRESS_FILE,
    RESULT_FILE,
    main,
)
from rlinf.clockstrider.closed_loop import (
    ClockTargets,
    ClosedLoopController,
    ControlAction,
    Phase,
    StageSample,
)
from rlinf.clockstrider.cost_model import (
    SCHEMA_VERSION,
    Regime,
    Stage,
    device_family_names,
    fit_models,
    get_device_family,
    load_calibration,
    reference_calibration,
    stages_in_regime,
)
from rlinf.clockstrider.dynamic_transition import (
    DynamicTransitionPlanner,
    MigrationAlgo,
    ReleaseRule,
    TransitionPhase,
    TransitionRule,
    default_topology,
    synthetic_workload,
)
from rlinf.clockstrider.spatial_planner import Arm, SpatialPlanner

PACKAGE_DIR = Path(__file__).resolve().parents[2] / "rlinf" / "clockstrider"
TEST_DIR = Path(__file__).resolve().parent
NO_LOCK_ARMS = (Arm.NATIVE, Arm.L1)
LOCKED_ARMS = (Arm.L2, Arm.L1_L2, Arm.CLOSED_LOOP)


class GatedClockBackend(DryRunClockBackend):
    """Holds the writer at the device edge so a burst is certain to coalesce.

    The real device is the one thing a unit test cannot drive, so the fake
    stands exactly there: it records the writes a backend would make and lets a
    test decide when the first of them completes.
    """

    def __init__(self):
        super().__init__()
        self.entered = threading.Event()
        self.release = threading.Event()

    def apply(self, targets):
        self.entered.set()
        if not self.release.wait(timeout=30.0):
            raise TimeoutError("gated clock backend was never released")
        super().apply(targets)


def sparse_models(family):
    """Fit both cost models on two anchors and return them with the holdout."""
    calibration = reference_calibration(family)
    boost, frequency, sparse = fit_models(calibration, n_anchors=2)
    return boost, frequency, calibration.holdout(sparse), calibration


# (a) The frequency-aware curve beats the frequency-oblivious boost anchor.


@pytest.mark.parametrize("family", device_family_names())
@pytest.mark.parametrize("regime", list(Regime))
def test_frequency_aware_cost_model_beats_boost_anchor_on_holdout(family, regime):
    boost, frequency, holdout, calibration = sparse_models(family)
    stages = stages_in_regime(calibration, regime)
    assert stages, f"{family} declares no stage in the {regime.value} regime"
    regime_holdout = {stage: holdout[stage] for stage in stages}

    boost_report = boost.holdout_mape(regime_holdout)
    frequency_report = frequency.holdout_mape(regime_holdout)

    assert frequency_report.n_samples == boost_report.n_samples
    assert frequency_report.n_samples >= 6
    assert frequency_report.latency_mape_pct < boost_report.latency_mape_pct
    assert frequency_report.power_mape_pct < boost_report.power_mape_pct


@pytest.mark.parametrize("family", device_family_names())
def test_boost_anchor_model_is_frequency_oblivious(family):
    boost, frequency, _, _ = sparse_models(family)
    device = get_device_family(family)

    for stage in Stage:
        boost_ms = boost.latency_ms(stage, 8, device.boost_mhz)
        low_ms = boost.latency_ms(stage, 8, device.min_lock_mhz)
        assert boost_ms == low_ms
        assert frequency.latency_ms(
            stage, 8, device.min_lock_mhz
        ) > frequency.latency_ms(stage, 8, device.boost_mhz)
        assert frequency.power_w(stage, 8, device.min_lock_mhz) < frequency.power_w(
            stage, 8, device.boost_mhz
        )


# (b) Only the DVFS arms emit non-zero MHz locks.


@pytest.mark.parametrize("family", device_family_names())
def test_arms_emit_the_locks_their_capabilities_allow(family):
    planner = SpatialPlanner(reference_calibration(family), world_size=16)

    for arm in NO_LOCK_ARMS:
        plan = planner.plan(arm)
        assert plan.nonzero_lock_count == 0
        assert (plan.targets.rollout_mhz, plan.targets.train_mhz) == (0, 0)
    for arm in LOCKED_ARMS:
        plan = planner.plan(arm)
        assert plan.nonzero_lock_count > 0
        locked = [
            mhz for mhz in (plan.targets.rollout_mhz, plan.targets.train_mhz) if mhz
        ]
        assert all(0 < mhz < planner.device.boost_mhz for mhz in locked)


@pytest.mark.parametrize("family", device_family_names())
def test_locks_absorb_slack_without_extending_the_critical_path(family):
    planner = SpatialPlanner(reference_calibration(family), world_size=16)
    native = planner.plan(Arm.NATIVE)

    for arm in LOCKED_ARMS:
        plan = planner.plan(arm)
        unlocked = planner.forecast(arm, plan.partition, ClockTargets())
        assert plan.critical_path_ms == pytest.approx(unlocked.critical_path_ms)
        assert plan.stage_slack_ms < unlocked.stage_slack_ms
        assert plan.step_energy_j < unlocked.step_energy_j
        assert plan.critical_path_ms <= native.critical_path_ms

        # Applying the locks costs one continuous ramp, not a dead-spin window:
        # the marginal energy over the target clocks is a small positive share
        # of the ramp, far under two switch windows at full TDP.
        cost = planner.lock_transition_cost(plan, switch_ms=4.0)
        locked_pools = plan.nonzero_lock_count
        assert 0.0 < cost.overhead_j < cost.energy_j
        assert cost.energy_j < 2.0 * 4.0 / 1000.0 * planner.device.tdp_w * (
            16 * locked_pools
        )


@pytest.mark.parametrize("family", device_family_names())
def test_partitions_stay_tp_aligned(family):
    planner = SpatialPlanner(
        reference_calibration(family), world_size=16, tp_rollout=4, tp_train=2
    )

    for arm in Arm:
        plan = planner.plan(arm)
        assert plan.partition.n_rollout % 4 == 0
        assert plan.partition.n_train % 2 == 0
        assert plan.partition.world_size == 16


# (c) The async clock coalesces bursts with no critical-path blocking wait.


def test_delta_latest_async_clock_coalesces_a_burst_without_blocking():
    backend = GatedClockBackend()
    clock = DeltaLatestAsyncClock(backend, device_ids=range(4), rank=0)
    try:
        clock.submit({0: 1500})
        assert backend.entered.wait(timeout=30.0)

        # Every target submitted while the device write is in flight lands in
        # the single pending slot, so only the newest one survives.
        for mhz in (1455, 1410, 1365, 1320):
            clock.submit({0: mhz})
        mid = clock.stats
        assert mid.submits == 5
        assert mid.coalesced == 3
        assert mid.critical_path_wait_ms == 0.0
    finally:
        backend.release.set()
    clock.drain(timeout_s=30.0)

    stats = clock.stats
    assert stats.critical_path_wait_ms == 0.0
    assert stats.batches == 2
    assert stats.writes == 2
    assert stats.writes < stats.submits
    assert backend.writes == [{0: 1500}, {0: 1320}]
    assert clock.desired[0] == 1320
    # Closing releases every lock, and delta-only keeps the release to the one
    # device that still held one.
    clock.close(timeout_s=30.0)
    assert backend.writes[-1] == {0: 0}
    assert clock.desired == dict.fromkeys(range(4), 0)


def test_delta_latest_async_clock_skips_targets_already_desired():
    backend = DryRunClockBackend()
    with DeltaLatestAsyncClock(backend, device_ids=range(2), rank=3) as clock:
        clock.submit({0: 1500, 1: 1500})
        clock.drain(timeout_s=30.0)
        clock.submit({0: 1500, 1: 1500})
        clock.drain(timeout_s=30.0)

        stats = clock.stats
        assert stats.deduplicated == 2
        assert stats.writes == 2
        assert stats.critical_path_wait_ms == 0.0
    assert backend.writes[0] == {0: 1500, 1: 1500}


def test_unknown_device_is_rejected_at_the_submit_boundary():
    backend = DryRunClockBackend()
    with DeltaLatestAsyncClock(backend, device_ids=range(2)) as clock:
        with pytest.raises(KeyError, match="device 7 was not declared"):
            clock.submit({7: 1500})


def test_transition_energy_integrates_the_ramp_without_a_dead_spin_penalty():
    device = get_device_family("h100")
    from_w, to_w, switch_ms = 610.0, 420.0, 4.0

    energy_j = transition_energy_j(from_w, to_w, switch_ms)
    assert energy_j == pytest.approx(0.5 * (from_w + to_w) * switch_ms / 1000.0)
    # The fictitious dead-spin model charges two switch windows at full TDP.
    assert energy_j < 2.0 * switch_ms / 1000.0 * device.tdp_w

    # A downclock costs less than staying at the target clock would have.
    assert transition_overhead_j(from_w, to_w, switch_ms) == pytest.approx(
        0.5 * (from_w - to_w) * switch_ms / 1000.0
    )
    assert transition_overhead_j(to_w, from_w, switch_ms) < 0.0
    assert transition_energy_j(from_w, to_w, 0.0) == 0.0


# (d) Closed-loop transitions are deterministic and isolated from warmup.


def control_samples(warmup_steps=3):
    """Warmup with wide slack, then a step-down, a veto, and a second step-down."""
    warmup = [
        StageSample(step, Phase.WARMUP, rollout_ms=9000.0, train_ms=6000.0)
        for step in range(warmup_steps)
    ]
    measured = [
        StageSample(3, Phase.MEASURED, rollout_ms=10000.0, train_ms=9000.0),
        StageSample(4, Phase.MEASURED, rollout_ms=10000.0, train_ms=9000.0),
        StageSample(5, Phase.MEASURED, rollout_ms=9000.0, train_ms=9500.0),
        StageSample(6, Phase.MEASURED, rollout_ms=10000.0, train_ms=9000.0),
        StageSample(7, Phase.MEASURED, rollout_ms=10000.0, train_ms=9000.0),
    ]
    return warmup + measured


def make_controller(warmup_steps=3):
    """Build the controller the determinism tests replay."""
    return ClosedLoopController(
        get_device_family("h100"),
        initial=ClockTargets(train_mhz=1815),
        warmup_steps=warmup_steps,
    )


def test_closed_loop_step_down_and_veto_are_deterministic():
    samples = control_samples()

    reports = []
    for _ in range(3):
        controller = make_controller()
        for sample in samples:
            controller.observe(sample)
        reports.append(controller.report)

    assert reports[0] == reports[1] == reports[2]
    report = reports[0]
    assert report.feedback_evals == 5
    assert report.applied_step_downs == 2
    assert report.applied_vetoes == 1
    assert report.targets_changed == 3
    assert [
        (event.step, event.action, event.stage, event.from_mhz, event.to_mhz)
        for event in report.events
    ] == [
        (4, ControlAction.STEP_DOWN, Stage.TRAIN, 1815, 1755),
        (5, ControlAction.VETO, Stage.TRAIN, 1755, 0),
        (7, ControlAction.STEP_DOWN, Stage.TRAIN, 0, 1920),
    ]


def test_closed_loop_ignores_warmup_samples_entirely():
    controller = make_controller()
    initial = controller.targets

    for sample in control_samples():
        if sample.phase is Phase.MEASURED:
            break
        assert controller.observe(sample) is None

    assert controller.targets == initial
    assert controller.report == type(controller.report)()


def test_closed_loop_rejects_a_phase_that_disagrees_with_warmup():
    controller = make_controller()

    with pytest.raises(ValueError, match="marked warmup"):
        controller.observe(StageSample(9, Phase.WARMUP, rollout_ms=1.0, train_ms=1.0))
    with pytest.raises(ValueError, match="marked measured"):
        controller.observe(StageSample(1, Phase.MEASURED, rollout_ms=1.0, train_ms=1.0))


def test_closed_loop_holds_when_the_slack_is_already_spent():
    controller = make_controller()
    initial = controller.targets

    for step in range(3, 12):
        assert (
            controller.observe(
                StageSample(step, Phase.MEASURED, rollout_ms=9000.0, train_ms=8980.0)
            )
            is None
        )

    assert controller.targets == initial
    assert controller.report.targets_changed == 0
    assert controller.report.feedback_evals == 9


# (e) The benchmark runs on a CPU and writes the three artifacts.


def write_dataset(path):
    """Write a small prompt file with a heavy response tail."""
    path.write_text(
        "".join(
            json.dumps({"prompt_tokens": 512 + 64 * (i % 4), "output_tokens": length})
            + "\n"
            for i, length in enumerate((128, 256, 96, 512, 192, 1024, 64, 384))
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("family", device_family_names())
def test_bench_e2e_dry_run_writes_valid_artifacts(tmp_path, family):
    out_dir = tmp_path / family
    dataset = write_dataset(tmp_path / "prompts.jsonl")
    stream = io.StringIO()

    code = main(
        [
            "--device-family",
            family,
            "--dataset-jsonl",
            str(dataset),
            "--warmup-steps",
            "5",
            "--meas-steps",
            "20",
            "--arms",
            "Native,L1,L2,L1+L2,ClosedLoop",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ],
        stream=stream,
    )

    assert code == 0
    assert "clockstrider" in stream.getvalue()
    for name in (PROGRESS_FILE, RESULT_FILE, CHECKSUM_FILE):
        assert (out_dir / name).is_file()

    # SHA256SUMS covers both artifacts, in the format sha256sum -c reads.
    digests = dict(
        reversed(line.split("  ", 1))
        for line in (out_dir / CHECKSUM_FILE).read_text(encoding="utf-8").splitlines()
    )
    assert set(digests) == {PROGRESS_FILE, RESULT_FILE}
    for name, digest in digests.items():
        assert hashlib.sha256((out_dir / name).read_bytes()).hexdigest() == digest

    rows = [
        json.loads(line)
        for line in (out_dir / PROGRESS_FILE).read_text(encoding="utf-8").splitlines()
    ]
    result = json.loads((out_dir / RESULT_FILE).read_text(encoding="utf-8"))
    assert result["dry_run"] is True
    assert result["device_family"] == family
    assert result["clock_backend"] == "dry-run"
    assert result["measurement"]["energy_source"] == "cost_model_forecast"
    assert set(result["arms"]) == {arm.value for arm in Arm}

    for arm in Arm:
        body = result["arms"][arm.value]
        assert body["tok_r"] == 1.0
        assert body["measured_steps"] == 20
        assert body["async_clock"]["critical_path_wait_ms"] == 0.0
        assert body["async_clock"]["backend"] == "DryRunClockBackend"
        expected_locks = 0 if arm in NO_LOCK_ARMS else 1
        assert body["nonzero_lock_count"] == expected_locks

        arm_rows = [row for row in rows if row["arm"] == arm.value]
        measured = [row for row in arm_rows if row["phase"] == "measured"]
        unmetered = [row for row in arm_rows if row["phase"] != "measured"]
        assert len(measured) == 20
        assert len(unmetered) == result["measurement"]["unmetered_rows_per_arm"]
        # Init, prewarm and warmup steps carry no latency, energy or tokens.
        assert all(
            row["T_iter_ms"] is None
            and row["E_iter_j"] is None
            and row["gen_tokens"] is None
            and row["prompt_tokens"] is None
            for row in unmetered
        )
        assert all(
            row["T_iter_ms"] > 0 and row["E_iter_j"] > 0 and row["gen_tokens"] > 0
            for row in measured
        )
        assert sum(row["gen_tokens"] for row in measured) == body["sum_gen_tokens"]

    closed_loop = result["arms"][Arm.CLOSED_LOOP.value]["closed_loop"]
    assert closed_loop["feedback_evals"] == 20
    assert closed_loop["targets_changed"] == (
        closed_loop["applied_step_downs"] + closed_loop["applied_vetoes"]
    )
    assert result["arms"][Arm.NATIVE.value]["closed_loop"] is None


def test_bench_e2e_dry_run_is_reproducible(tmp_path):
    runs = []
    for index in range(2):
        out_dir = tmp_path / f"run{index}"
        main(
            [
                "--device-family",
                "h100",
                "--meas-steps",
                "6",
                "--out-dir",
                str(out_dir),
                "--dry-run",
            ],
            stream=io.StringIO(),
        )
        body = json.loads((out_dir / RESULT_FILE).read_text(encoding="utf-8"))["arms"]
        runs.append(
            {
                name: (arm["T_step_ms_mean"], arm["E_step_j_mean"], arm["plan"])
                for name, arm in body.items()
            }
        )

    assert runs[0] == runs[1]


def write_calibration(path, family):
    """Write a family's shipped calibration out in the --calib-json schema."""
    calibration = reference_calibration(family)
    path.write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "device_family": family,
                "stages": {
                    stage.value: {
                        "regime": anchor.regime.value,
                        "ref_gpus": anchor.ref_gpus,
                        "boost_ms": anchor.boost_ms,
                        "boost_power_w": anchor.boost_power_w,
                        "scaling_efficiency": anchor.scaling_efficiency,
                        "power_cap_derate": anchor.power_cap_derate,
                        "curve": [
                            {
                                "mhz": sample.mhz,
                                "t_ratio": sample.t_ratio,
                                "p_ratio": sample.p_ratio,
                            }
                            for sample in calibration.curves[stage]
                        ],
                    }
                    for stage, anchor in calibration.anchors.items()
                },
            }
        ),
        encoding="utf-8",
    )
    return path


def test_measured_calibration_round_trips_through_the_cli(tmp_path):
    calib = write_calibration(tmp_path / "calib.json", "b300")

    loaded = load_calibration(calib)
    assert loaded.device == get_device_family("b300")
    assert loaded.anchors == reference_calibration("b300").anchors
    assert loaded.curves == reference_calibration("b300").curves

    out_dir = tmp_path / "out"
    main(
        [
            "--device-family",
            "b300",
            "--calib-json",
            str(calib),
            "--meas-steps",
            "4",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ],
        stream=io.StringIO(),
    )
    result = json.loads((out_dir / RESULT_FILE).read_text(encoding="utf-8"))
    assert result["calib_json"] == str(calib)
    assert result["cost_model"]["stage_regimes"] == {
        Regime.BANDWIDTH.value: [Stage.ROLLOUT.value],
        Regime.POWER_CAP.value: [Stage.TRAIN.value],
    }


def test_calibration_for_another_family_is_rejected(tmp_path):
    calib = write_calibration(tmp_path / "calib.json", "h100")

    with pytest.raises(ValueError, match="calibrates 'h100'"):
        main(
            [
                "--device-family",
                "h200",
                "--calib-json",
                str(calib),
                "--out-dir",
                str(tmp_path / "out"),
                "--dry-run",
            ],
            stream=io.StringIO(),
        )


def test_package_imports_without_torch_or_ray():
    probe = (
        "import sys;"
        "import rlinf.clockstrider as cs;"
        "import rlinf.clockstrider.bench_e2e;"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'torch', 'ray', 'vllm', 'sglang', 'transformers'});"
        "print(heavy)"
    )

    probe_result = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=PACKAGE_DIR.parents[1],
        capture_output=True,
        text=True,
        check=True,
    )

    assert probe_result.stdout.strip() == "[]", probe_result.stdout


def test_bench_e2e_requires_a_checkpoint_outside_dry_run(tmp_path):
    with pytest.raises(ValueError, match="--model-path is required"):
        main(
            [
                "--device-family",
                "h100",
                "--out-dir",
                str(tmp_path / "out"),
                "--clock-backend",
                "dry-run",
            ],
            stream=io.StringIO(),
        )


# (f) No private hostname, address, path or secret reaches either tree.


def sanitization_patterns():
    """Build the forbidden-content patterns without embedding any literal.

    Each pattern is assembled from fragments so the test file itself carries no
    private name, address or key material for a later scan to trip over.
    """
    home_roots = ("Users", "home", "mnt", "scratch", "workspace")
    return {
        "absolute home or mount path": re.compile(
            "/(?:" + "|".join(home_roots) + ")/[A-Za-z0-9._-]{2,}"
        ),
        "ipv4 literal": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "private hostname": re.compile(
            r"\b(?:" + "|".join(("gpu", "node", "host", "srv", "rack")) + r")-?\d{2,}\b"
        ),
        "ssh or scp target": re.compile(r"\b[a-z][a-z0-9._-]{2,}@[a-z0-9.-]{3,}:"),
        "private key block": re.compile(r"-{5}BEGIN(?: [A-Z]+)* PRIVATE KEY-{5}"),
        "cloud access key": re.compile("AKI" + r"A[0-9A-Z]{16}"),
        "bearer or api token": re.compile(
            r"\b(?:" + "|".join(("sk", "ghp", "gho", "xoxb")) + r")[-_][A-Za-z0-9]{20,}"
        ),
        "inline credential": re.compile(
            r"(?i)\b(?:pass" + r"word|secret|api[_-]?key|token)\s*[:=]\s*['\"][^'\"]+"
        ),
    }


ALLOWED_IPV4 = frozenset({"0.0.0.0", "127.0.0.1", "255.255.255.255"})


def scanned_files():
    """Every file shipped in the package and in this test directory."""
    files = sorted(
        path
        for root in (PACKAGE_DIR, TEST_DIR)
        for path in root.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    assert files, f"found no files under {PACKAGE_DIR} and {TEST_DIR}"
    return files


def test_no_private_hosts_paths_or_secrets_are_committed():
    patterns = sanitization_patterns()
    findings = []
    scanned = scanned_files()
    # Every module the package ships has to be in the scan, including the ones
    # added after it was written.
    assert {path.name for path in scanned} >= {
        path.name for path in PACKAGE_DIR.glob("*.py")
    }

    for path in scanned:
        text = path.read_text(encoding="utf-8")
        for number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in patterns.items():
                for match in pattern.finditer(line):
                    if label == "ipv4 literal" and match.group(0) in ALLOWED_IPV4:
                        continue
                    findings.append(f"{path.name}:{number} {label}: {match.group(0)!r}")

    assert not findings, "private content found:\n" + "\n".join(findings)


def test_sanitization_scan_catches_a_planted_violation(tmp_path):
    patterns = sanitization_patterns()
    planted = tmp_path / "planted.txt"
    planted.write_text(
        "\n".join(
            (
                "/" + "Users/someone/checkpoints",
                "10." + "1.2.3",
                "g" + "pu042",
                "AKI" + "A" + "Z" * 16,
            )
        ),
        encoding="utf-8",
    )

    hits = {
        label
        for label, pattern in patterns.items()
        if pattern.search(planted.read_text(encoding="utf-8"))
    }

    assert hits == {
        "absolute home or mount path",
        "ipv4 literal",
        "private hostname",
        "cloud access key",
    }


# (g) Upstream count-based migration against the LPT balanced one.
#
# Every workload below comes from `synthetic_workload`, a deterministic fixture.
# These are NOT hardware measurements: they exercise the decision rules, not the
# machine. Replace the fixture with measured drain probes and instance reports
# before reading any number here as a hardware result.

HEAVY_TAIL_SKEW = 0.15
BALANCED_SKEW = 0.0


def transition_fixture(family="h100", *, skew, **kwargs):
    """Build a planner and a synthetic handover workload for one family.

    The workload is a fixture, not a hardware measurement.
    """
    topology = default_topology(16)
    planner = DynamicTransitionPlanner(reference_calibration(family), topology)
    workload = synthetic_workload(
        instances=topology.rollout_instances,
        groups_per_instance=4,
        skew=skew,
        **kwargs,
    )
    return planner, workload


@pytest.mark.parametrize("family", device_family_names())
def test_lpt_migration_beats_upstream_sequential_on_a_skewed_tail(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)
    # Hold the release plan fixed so only the assignment rule differs.
    release = planner.plan_release(Arm.NATIVE, workload)

    sequential = planner.assign_migration(Arm.NATIVE, workload, release)
    lpt = planner.assign_migration(Arm.L1, workload, release)

    assert sequential.algo is MigrationAlgo.SEQUENTIAL
    assert lpt.algo is MigrationAlgo.LPT
    # Both rules must move exactly the same groups; only where differs.
    assert sequential.assigned_group_ids == lpt.assigned_group_ids
    assert sequential.assigned_group_ids == {
        group.group_id for group in workload.migrating
    }
    assert sum(sequential.loads) == sum(lpt.loads)

    # Counting aborted sequences ignores how much decoding each group owes, so
    # the upstream fill leaves one instance with the tail.
    assert lpt.makespan_tokens < sequential.makespan_tokens
    assert lpt.imbalance_pct < sequential.imbalance_pct
    assert lpt.imbalance_pct < 25.0
    assert sequential.imbalance_pct > 100.0


@pytest.mark.parametrize("family", device_family_names())
def test_release_rules_differ_on_the_instance_floor_they_derive(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)

    native = planner.plan_release(Arm.NATIVE, workload)
    aware = planner.plan_release(Arm.L1, workload)

    assert native.rule is ReleaseRule.REQUEST_COUNT
    assert aware.rule is ReleaseRule.TOKEN_KV_MAKESPAN
    # The request-count floor counts requests only, so it frees more GPUs than
    # the tail can absorb and leaves fewer instances decoding it.
    assert native.min_instance_num < aware.min_instance_num
    assert native.released_instance_num > aware.released_instance_num
    # Both stay on the TP-aligned DP grid the actor is allowed to jump to.
    for plan in (native, aware):
        assert plan.actor_dp_size in planner.topology.actor_valid_dp_sizes
        assert plan.actor_dp_size >= planner.topology.actor_dp_size
        assert plan.released_gpu_num % planner.topology.rollout_mp_size == 0


@pytest.mark.parametrize("family", device_family_names())
def test_transition_triggers_differ_between_count_and_token_rules(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)

    native = planner.plan(Arm.NATIVE, workload)
    aware = planner.plan(Arm.L1, workload)

    assert native.decision.rule is TransitionRule.COUNT_HALF
    assert native.decision.threshold == workload.rollout_total_tasks // 2
    assert aware.decision.rule is TransitionRule.TOKEN_KV_AWARE
    # The token rule reasons about remaining decode work, not request counts.
    assert aware.decision.remaining_tokens <= aware.decision.threshold
    assert aware.decision.step != native.decision.step


# (h) Lock budget per arm, for the dynamic handover too.


@pytest.mark.parametrize("family", device_family_names())
def test_transition_arms_emit_the_locks_their_capabilities_allow(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)
    boost = planner.device.boost_mhz

    for arm in NO_LOCK_ARMS:
        plan = planner.plan(arm, workload)
        assert plan.nonzero_lock_count == 0
        assert all(phase.mhz == 0 for phase in plan.phases)
    # Each locked arm is compared with the unlocked arm that makes the same
    # partition and migration decisions, so only the clocks differ.
    unlocked_twin = {Arm.L2: Arm.NATIVE, Arm.L1_L2: Arm.L1, Arm.CLOSED_LOOP: Arm.L1}
    for arm in LOCKED_ARMS:
        plan = planner.plan(arm, workload)
        assert plan.nonzero_lock_count > 0
        assert all(0 < phase.mhz < boost for phase in plan.phases if phase.mhz)
        # Absorbing slack must not push the locked phase past the critical one,
        # so the overlapped window is exactly as long as without the locks.
        twin = planner.plan(unlocked_twin[arm], workload)
        assert plan.concurrent_ms == pytest.approx(twin.concurrent_ms, rel=1e-9)
        assert plan.tail_slack_ms < twin.tail_slack_ms


@pytest.mark.parametrize("family", device_family_names())
def test_switch_energy_is_the_trapezoid_of_the_power_ramp(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)
    plan = planner.plan(Arm.L1_L2, workload)
    switch_s = planner.switch_ms / 1000.0

    expected = 0.0
    for phase in plan.phases:
        if phase.mhz == 0:
            continue
        boost_w = planner.model.power_w(phase.phase.stage, phase.n_gpus, 0)
        # Into the lock and back out of it, each a continuous ramp.
        expected += 2.0 * switch_s * (boost_w + phase.power_w) / 2.0

    assert plan.switch_energy_j == pytest.approx(expected, rel=1e-12)
    # A dead-spin model would charge two switch windows at full TDP per phase.
    locked_gpus = sum(phase.n_gpus for phase in plan.phases if phase.mhz)
    assert plan.switch_energy_j < 2.0 * switch_s * planner.device.tdp_w * locked_gpus


# (i) Dual-win trend on a skewed tail, energy-dominated on a balanced one.


@pytest.mark.parametrize("family", device_family_names())
def test_skewed_tail_yields_a_dual_win_for_the_workload_aware_arms(family):
    """Dual win in the tail-dominated regime of a synthetic fixture.

    The fixture's training phase is shorter than the upstream plan's rollout
    tail, so shortening that tail shortens the whole iteration. This is a
    synthetic fixture, not a hardware measurement, and the dual win is a
    property of this regime rather than of every workload; the train-dominated
    and single-straggler regimes are covered below.
    """
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)
    native = planner.plan(Arm.NATIVE, workload)
    assert (
        native.phase(TransitionPhase.ROLLOUT_TAIL).duration_ms
        > native.phase(TransitionPhase.TRAIN).duration_ms
    ), "the fixture must be tail-dominated for a time win to be reachable"

    for arm in (Arm.L1, Arm.L1_L2, Arm.CLOSED_LOOP):
        plan = planner.plan(arm, workload)
        delta_t_pct = 100.0 * (plan.iter_time_ms / native.iter_time_ms - 1.0)
        delta_e_pct = 100.0 * (plan.iter_energy_j / native.iter_energy_j - 1.0)
        assert delta_t_pct < 0.0, f"{arm.value} did not shorten the iteration"
        assert delta_e_pct < 0.0, f"{arm.value} did not cut the iteration energy"


@pytest.mark.parametrize("family", device_family_names())
def test_train_dominated_step_turns_the_win_energy_only(family):
    """Where the dual win stops: a synthetic fixture, not a measurement.

    When the training phase already outlasts the upstream rollout tail, no
    assignment can shorten the iteration, so the workload-aware arms keep the
    step time and win on energy alone. Asserting the boundary keeps the
    dual-win claim above from being read as universal.
    """
    planner, workload = transition_fixture(
        family, skew=HEAVY_TAIL_SKEW, train_tokens=1_400_000
    )
    native = planner.plan(Arm.NATIVE, workload)
    assert (
        native.phase(TransitionPhase.TRAIN).duration_ms
        > native.phase(TransitionPhase.ROLLOUT_TAIL).duration_ms
    )

    # Rebalancing buys no time at all here, so L1 matches upstream exactly and
    # the locked arms differ only by the migrate phase's time budget.
    assert planner.plan(Arm.L1, workload).iter_time_ms == pytest.approx(
        native.iter_time_ms, rel=1e-12
    )
    for arm in (Arm.L1, Arm.L1_L2, Arm.CLOSED_LOOP):
        plan = planner.plan(arm, workload)
        assert (
            native.iter_time_ms
            <= plan.iter_time_ms
            <= native.iter_time_ms * (1.0 + planner.migrate_time_budget_frac)
        )
        assert plan.iter_energy_j < native.iter_energy_j


@pytest.mark.parametrize("family", device_family_names())
def test_dvfs_only_arm_is_energy_dominated_on_a_balanced_tail(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=BALANCED_SKEW)
    native = planner.plan(Arm.NATIVE, workload)
    plan = planner.plan(Arm.L2, workload)

    delta_t_pct = 100.0 * (plan.iter_time_ms / native.iter_time_ms - 1.0)
    delta_e_pct = 100.0 * (plan.iter_energy_j / native.iter_energy_j - 1.0)

    # L2 keeps the upstream partition and migration, so only the clocks move:
    # the overlapped slack is spent, and the serialized migrate phase pays at
    # most its configured time budget.
    assert 0.0 <= delta_t_pct <= 100.0 * planner.migrate_time_budget_frac
    assert delta_e_pct < 0.0
    assert abs(delta_e_pct) > abs(delta_t_pct)


def test_one_dominant_straggler_bounds_what_balancing_can_buy():
    """Where balancing stops: a synthetic fixture, not a measurement.

    A single group that owes most of the remaining tokens cannot be split, so
    it floors the makespan no matter how the rest is spread. Pinning that bound
    keeps the balanced-assignment claim from being read as unconditional.
    """
    planner, workload = transition_fixture(skew=2.5)
    release = planner.plan_release(Arm.NATIVE, workload)
    heaviest = max(group.remaining_tokens for group in workload.migrating)
    assert heaviest > workload.migrating_tokens / 2

    lpt = planner.assign_migration(Arm.L1, workload, release)
    sequential = planner.assign_migration(Arm.NATIVE, workload, release)

    assert lpt.makespan_tokens >= heaviest
    assert lpt.makespan_tokens <= sequential.makespan_tokens
    # The straggler alone accounts for nearly the whole makespan, so balancing
    # the remainder changes little.
    assert lpt.makespan_tokens < heaviest * 1.5


@pytest.mark.parametrize("family", device_family_names())
def test_no_arm_lengthens_the_iteration_against_upstream(family):
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(family, skew=HEAVY_TAIL_SKEW)
    native = planner.plan(Arm.NATIVE, workload)

    for arm in Arm:
        plan = planner.plan(arm, workload)
        assert plan.iter_time_ms <= native.iter_time_ms * (
            1.0 + planner.migrate_time_budget_frac
        )
        assert plan.iter_time_ms == pytest.approx(
            plan.phase(TransitionPhase.MIGRATE).duration_ms + plan.concurrent_ms
        )


def test_transition_closed_loop_is_warmup_isolated_and_deterministic():
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(skew=HEAVY_TAIL_SKEW)
    plan = planner.plan(Arm.CLOSED_LOOP, workload)
    assert planner.controller(planner.plan(Arm.L1, workload), warmup_steps=3) is None

    reports = []
    for _ in range(3):
        controller = planner.controller(plan, warmup_steps=3)
        for step in range(3):
            assert (
                controller.observe(
                    planner.tail_sample(plan, step=step, phase=Phase.WARMUP)
                )
                is None
            )
        assert controller.report.feedback_evals == 0
        assert controller.targets == plan.targets
        for step in range(3, 12):
            controller.observe(
                StageSample(
                    step=step,
                    phase=Phase.MEASURED,
                    rollout_ms=plan.phase(TransitionPhase.ROLLOUT_TAIL).duration_ms
                    * (1.6 if step % 4 == 3 else 0.55),
                    train_ms=plan.phase(TransitionPhase.TRAIN).duration_ms,
                )
            )
        reports.append(controller.report)

    assert reports[0] == reports[1] == reports[2]
    report = reports[0]
    assert report.feedback_evals == 9
    assert report.applied_vetoes > 0, "an overrunning tail must roll back to boost"
    assert report.applied_step_downs > 0, "persistent tail slack must step down"
    assert report.targets_changed == (report.applied_step_downs + report.applied_vetoes)


def test_transition_plan_serializes_every_decision():
    """Synthetic fixture, not a hardware measurement."""
    planner, workload = transition_fixture(skew=HEAVY_TAIL_SKEW)
    body = planner.plan(Arm.L1_L2, workload).as_dict()

    assert json.loads(json.dumps(body))["arm"] == Arm.L1_L2.value
    assert body["transition_rule"] == TransitionRule.TOKEN_KV_AWARE.value
    assert body["release_rule"] == ReleaseRule.TOKEN_KV_MAKESPAN.value
    assert body["migration_algo"] == MigrationAlgo.LPT.value
    assert [entry["phase"] for entry in body["phases"]] == [
        phase.value for phase in TransitionPhase
    ]


def test_workload_must_describe_the_planner_topology():
    planner, _ = transition_fixture(skew=BALANCED_SKEW)

    with pytest.raises(ValueError, match="rollout instances but"):
        planner.plan(Arm.NATIVE, synthetic_workload(instances=4, groups_per_instance=4))


# (j) Exact per-iteration metric formulas.


def iter_metric_arms(tmp_path, family="h100"):
    """Run a short dry run and return its per-arm result bodies."""
    out_dir = tmp_path / "iter"
    main(
        [
            "--device-family",
            family,
            "--warmup-steps",
            "5",
            "--meas-steps",
            "8",
            "--out-dir",
            str(out_dir),
            "--dry-run",
        ],
        stream=io.StringIO(),
    )
    return json.loads((out_dir / RESULT_FILE).read_text(encoding="utf-8"))


def test_per_iteration_metrics_follow_their_formulas(tmp_path):
    result = iter_metric_arms(tmp_path)
    arms = result["arms"]
    baseline = arms[Arm.NATIVE.value]

    for name, body in arms.items():
        assert body["measured_iters"] == 8
        assert body["measured_iters"] == body["measured_steps"]
        # The per-iteration means restate the step means in seconds and joules.
        assert body["mean_iter_time_s"] == pytest.approx(
            body["T_step_ms_mean"] / 1000.0, rel=1e-12
        )
        assert body["mean_iter_energy_j"] == pytest.approx(
            body["E_step_j_mean"], rel=1e-12
        )
        assert body["delta_iter_time_s"] == pytest.approx(
            body["mean_iter_time_s"] - baseline["mean_iter_time_s"], rel=1e-12
        )
        assert body["delta_iter_time_pct"] == pytest.approx(
            100.0 * (body["mean_iter_time_s"] / baseline["mean_iter_time_s"] - 1.0),
            rel=1e-12,
        )
        # Energy reduction is positive when the arm saves energy, so it is the
        # sign-flipped counterpart of the legacy delta.
        assert body["iter_energy_reduction_j"] == pytest.approx(
            baseline["mean_iter_energy_j"] - body["mean_iter_energy_j"], rel=1e-12
        )
        assert body["iter_energy_reduction_pct"] == pytest.approx(
            100.0 * body["iter_energy_reduction_j"] / baseline["mean_iter_energy_j"],
            rel=1e-12,
        )
        assert body["iter_energy_reduction_pct"] == pytest.approx(
            -body["delta_E_pct"], rel=1e-9
        ), name
        assert body["delta_iter_time_pct"] == pytest.approx(
            body["delta_T_pct"], rel=1e-12
        )

    assert baseline["delta_iter_time_s"] == 0.0
    assert baseline["iter_energy_reduction_j"] == 0.0
    assert baseline["iter_energy_reduction_pct"] == 0.0


def test_per_iteration_metrics_exclude_every_warmup_iteration(tmp_path):
    result = iter_metric_arms(tmp_path)
    rows = [
        json.loads(line)
        for line in (tmp_path / "iter" / PROGRESS_FILE)
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    for name, body in result["arms"].items():
        measured = [
            row for row in rows if row["arm"] == name and row["phase"] == "measured"
        ]
        assert len(measured) == body["measured_iters"]
        # The mean covers exactly the measured rows and nothing else.
        assert body["mean_iter_time_s"] == pytest.approx(
            sum(row["T_iter_ms"] for row in measured) / len(measured) / 1000.0,
            rel=1e-9,
        )
        assert body["mean_iter_energy_j"] == pytest.approx(
            sum(row["E_iter_j"] for row in measured) / len(measured), rel=1e-9
        )


def test_cli_reports_per_iteration_time_and_energy(tmp_path):
    stream = io.StringIO()
    main(
        [
            "--device-family",
            "h200",
            "--meas-steps",
            "4",
            "--out-dir",
            str(tmp_path / "cli"),
            "--dry-run",
        ],
        stream=stream,
    )
    text = stream.getvalue()

    assert "measured iters/arm" in text
    assert "warmup excluded" in text
    for arm in Arm:
        line = next(row for row in text.splitlines() if f" {arm.value:<11} " in row)
        assert "iter_time=" in line
        assert "iter_energy=" in line
        assert "saved " in line
