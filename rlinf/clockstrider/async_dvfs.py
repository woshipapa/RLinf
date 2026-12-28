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

"""Off-critical-path SM clock writer for one rank, and DVFS transition energy.

:class:`DeltaLatestAsyncClock` owns one background writer thread per rank. A
submission is deduplicated against the clocks already desired (delta-only) and
then dropped into a single pending slot that a later submission overwrites
(Latest-Wins), so a burst of retargets collapses into one write and the
submitting thread never blocks on the clock backend.

The backend is pluggable: NVML in-process, a privileged Unix-socket daemon, or
a dry-run recorder for CPU-only runs.
"""

from __future__ import annotations

import json
import logging
import socket
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

logger = logging.getLogger(__name__)

UNLOCKED_MHZ = 0


class ClockBackend(ABC):
    """Applies and releases per-device SM clock locks.

    An implementation owns whatever session it needs (an NVML handle table, a
    socket) and releases it in :meth:`close`.
    """

    @abstractmethod
    def apply(self, targets: Mapping[int, int]) -> None:
        """Lock each device to its target SM clock.

        Args:
            targets: Device index to SM clock in MHz. ``0`` releases the lock.
        """

    @abstractmethod
    def close(self) -> None:
        """Release the backend's session. Idempotent."""


class DryRunClockBackend(ClockBackend):
    """Records what would have been written, touching no device.

    Used by CPU-only runs and by tests that need to see the coalesced write
    sequence the async clock produced.
    """

    def __init__(self) -> None:
        """Start with an empty write log."""
        self.writes: list[dict[int, int]] = []
        self._closed = False

    def apply(self, targets: Mapping[int, int]) -> None:
        """Append the batch to the write log.

        Args:
            targets: Device index to SM clock in MHz.

        Raises:
            RuntimeError: If the backend was already closed.
        """
        if self._closed:
            raise RuntimeError("dry-run clock backend received a write after close")
        self.writes.append(dict(targets))

    def close(self) -> None:
        """Mark the recorder closed."""
        self._closed = True


class NvmlClockBackend(ClockBackend):
    """Writes locked SM clocks through NVML in this process.

    Needs the NVML privilege that ``nvidia-smi -lgc`` needs. Prefer
    :class:`ClockDaemonBackend` when the training process is unprivileged.
    """

    def __init__(self, device_ids: Iterable[int]) -> None:
        """Open NVML and resolve a handle for every device this rank drives.

        Args:
            device_ids: Device indices this backend may write.
        """
        import pynvml

        self._nvml = pynvml
        pynvml.nvmlInit()
        self._handles = {
            index: pynvml.nvmlDeviceGetHandleByIndex(index) for index in device_ids
        }
        self._closed = False

    def apply(self, targets: Mapping[int, int]) -> None:
        """Lock or release each target device.

        Args:
            targets: Device index to SM clock in MHz. ``0`` releases the lock.

        Raises:
            KeyError: If a device index was not declared at construction.
        """
        for index, mhz in targets.items():
            if index not in self._handles:
                raise KeyError(
                    f"device {index} was not declared for this backend; "
                    f"declared {sorted(self._handles)}"
                )
            handle = self._handles[index]
            if mhz == UNLOCKED_MHZ:
                self._nvml.nvmlDeviceResetGpuLockedClocks(handle)
            else:
                self._nvml.nvmlDeviceSetGpuLockedClocks(handle, mhz, mhz)

    def close(self) -> None:
        """Release every lock and shut NVML down."""
        if self._closed:
            return
        self._closed = True
        for handle in self._handles.values():
            self._nvml.nvmlDeviceResetGpuLockedClocks(handle)
        self._nvml.nvmlShutdown()


class ClockDaemonBackend(ClockBackend):
    """Writes locked SM clocks through a privileged Unix-socket daemon.

    The wire format is one JSON object per line in each direction. A request is
    ``{"op": "set", "targets": {"<device>": <mhz>}}`` and the reply is
    ``{"ok": true}`` or ``{"ok": false, "error": "..."}``.
    """

    def __init__(self, socket_path: str | Path, *, timeout_s: float | None = None):
        """Connect to the daemon.

        Args:
            socket_path: Filesystem path of the daemon's ``AF_UNIX`` socket.
            timeout_s: Socket timeout, or ``None`` to wait as long as the
                daemon takes.
        """
        self.socket_path = str(socket_path)
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.settimeout(timeout_s)
        self._sock.connect(self.socket_path)
        self._reader = self._sock.makefile("r", encoding="utf-8")
        self._closed = False

    def apply(self, targets: Mapping[int, int]) -> None:
        """Send one ``set`` request and wait for the daemon's acknowledgement.

        Args:
            targets: Device index to SM clock in MHz. ``0`` releases the lock.

        Raises:
            RuntimeError: If the daemon closed the connection or refused the
                request.
        """
        request = {"op": "set", "targets": {str(k): v for k, v in targets.items()}}
        self._sock.sendall((json.dumps(request) + "\n").encode("utf-8"))
        line = self._reader.readline()
        if not line:
            raise RuntimeError(
                f"clock daemon at {self.socket_path} closed the connection while "
                f"applying {dict(targets)}"
            )
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(
                f"clock daemon refused {dict(targets)}: {reply.get('error')!r}"
            )

    def close(self) -> None:
        """Release every lock this connection set and close the socket."""
        if self._closed:
            return
        self._closed = True
        self._reader.close()
        self._sock.close()


@dataclass(frozen=True)
class AsyncClockStats:
    """What one rank's clock writer did over a run.

    Attributes:
        submits: Calls to :meth:`DeltaLatestAsyncClock.submit`.
        deduplicated: Per-device targets dropped because the device was already
            heading there.
        coalesced: Per-device targets a later submission overwrote in the
            pending slot before the writer picked them up.
        writes: Per-device targets the backend actually received.
        batches: Backend calls the writer made.
        critical_path_wait_ms: Milliseconds the submitting thread spent waiting
            for a clock write to be acknowledged. Latest-Wins never joins the
            writer from :meth:`DeltaLatestAsyncClock.submit`, so this stays
            ``0.0``; only :meth:`DeltaLatestAsyncClock.drain`, which belongs
            between measured windows, waits at all.
        enqueue_ms: Milliseconds spent inside :meth:`submit` itself, holding the
            slot lock. This is the whole cost the critical path pays.
        drain_wait_ms: Milliseconds spent in off-path drains.
    """

    submits: int
    deduplicated: int
    coalesced: int
    writes: int
    batches: int
    critical_path_wait_ms: float
    enqueue_ms: float
    drain_wait_ms: float


class DeltaLatestAsyncClock:
    """One rank's delta-only, Latest-Wins background SM clock writer.

    The owner submits desired clocks from the critical path and keeps going. A
    single writer thread drains the pending slot, so bursts coalesce and the
    backend sees one write per settled target instead of one per submission.
    """

    def __init__(
        self,
        backend: ClockBackend,
        *,
        device_ids: Iterable[int],
        rank: int = 0,
    ) -> None:
        """Start the writer thread for one rank.

        Args:
            backend: Where the writes go.
            device_ids: Devices this rank drives, all starting unlocked.
            rank: Rank index, used in log lines and the thread name.
        """
        self._backend = backend
        self._rank = rank
        self._devices = tuple(device_ids)
        # Clocks the devices are heading to; the dedup reference, not the
        # acknowledged state, so a burst never re-sends a target twice.
        self._desired: dict[int, int] = dict.fromkeys(self._devices, UNLOCKED_MHZ)
        self._pending: dict[int, int] = {}
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._idle = threading.Condition(self._lock)
        self._writing = False
        self._stop = False
        self._error: BaseException | None = None
        self._submits = 0
        self._deduplicated = 0
        self._coalesced = 0
        self._writes = 0
        self._batches = 0
        self._critical_path_wait_ms = 0.0
        self._enqueue_ms = 0.0
        self._drain_wait_ms = 0.0
        self._thread = threading.Thread(
            target=self._run, name=f"clockstrider-dvfs-r{rank}", daemon=True
        )
        self._thread.start()

    @property
    def backend(self) -> ClockBackend:
        """The backend every write goes to."""
        return self._backend

    @property
    def desired(self) -> dict[int, int]:
        """Clocks the devices are heading to, as last submitted."""
        with self._lock:
            return dict(self._desired)

    @property
    def stats(self) -> AsyncClockStats:
        """Counters and timings accumulated so far."""
        with self._lock:
            return AsyncClockStats(
                submits=self._submits,
                deduplicated=self._deduplicated,
                coalesced=self._coalesced,
                writes=self._writes,
                batches=self._batches,
                critical_path_wait_ms=self._critical_path_wait_ms,
                enqueue_ms=self._enqueue_ms,
                drain_wait_ms=self._drain_wait_ms,
            )

    def submit(self, targets: Mapping[int, int]) -> None:
        """Ask for new SM clocks without waiting for them.

        Args:
            targets: Device index to SM clock in MHz. ``0`` releases the lock.

        Raises:
            KeyError: If a device index was not declared at construction.
            RuntimeError: If an earlier backend write failed, or the writer was
                already closed.
        """
        start = time.perf_counter()
        with self._lock:
            # Fail on the next submission rather than silently dropping writes.
            self._raise_pending_error()
            if self._stop:
                raise RuntimeError(
                    f"rank {self._rank} clock writer is closed; no further submits"
                )
            self._submits += 1
            # Delta-only: skip devices already heading to the requested clock.
            for index, mhz in targets.items():
                if index not in self._desired:
                    raise KeyError(
                        f"device {index} was not declared for rank {self._rank}; "
                        f"declared {sorted(self._desired)}"
                    )
                if self._desired[index] == mhz:
                    self._deduplicated += 1
                    continue
                # Latest-Wins: a target still sitting in the slot is replaced,
                # never queued behind, so the writer only ever applies the
                # newest decision for a device.
                if index in self._pending:
                    self._coalesced += 1
                self._desired[index] = mhz
                self._pending[index] = mhz
            if self._pending:
                self._wake.notify()
        self._enqueue_ms += (time.perf_counter() - start) * 1000.0

    def drain(self, timeout_s: float | None = None) -> float:
        """Wait until the writer has applied everything submitted so far.

        Belongs between measured windows, never inside one.

        Args:
            timeout_s: Seconds to wait, or ``None`` to wait indefinitely.

        Returns:
            Milliseconds waited.

        Raises:
            RuntimeError: If a backend write failed, or the writer did not
                settle within ``timeout_s``.
        """
        start = time.perf_counter()
        with self._lock:
            settled = self._idle.wait_for(
                lambda: not self._pending and not self._writing, timeout_s
            )
            waited_ms = (time.perf_counter() - start) * 1000.0
            self._drain_wait_ms += waited_ms
            if not settled:
                raise RuntimeError(
                    f"rank {self._rank} clock writer did not settle within "
                    f"{timeout_s}s; {len(self._pending)} target(s) still pending"
                )
            self._raise_pending_error()
        return waited_ms

    def reset(self, timeout_s: float | None = None) -> None:
        """Release every lock this rank holds and wait for it to land.

        Args:
            timeout_s: Seconds to wait for the release, or ``None``.
        """
        self.submit(dict.fromkeys(self._devices, UNLOCKED_MHZ))
        self.drain(timeout_s)

    def close(self, timeout_s: float | None = None) -> None:
        """Release the locks, stop the writer thread, and close the backend.

        Idempotent. A backend write that failed earlier surfaces here as a
        ``RuntimeError`` rather than being swallowed by teardown.

        Args:
            timeout_s: Seconds to wait for the final release and the thread to
                exit, or ``None``.
        """
        if self._stop:
            return
        self.reset(timeout_s)
        with self._lock:
            self._stop = True
            self._wake.notify()
        self._thread.join(timeout_s)
        self._backend.close()
        with self._lock:
            self._raise_pending_error()

    def __enter__(self) -> DeltaLatestAsyncClock:
        """Return the writer so it can be used as a context manager."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the writer, letting any in-flight exception propagate."""
        self.close()

    def _raise_pending_error(self) -> None:
        """Re-raise the writer thread's failure on the owning thread."""
        if self._error is None:
            return
        error = self._error
        self._error = None
        raise RuntimeError(f"rank {self._rank} clock write failed: {error}") from error

    def _run(self) -> None:
        """Drain the pending slot until closed, one coalesced batch at a time."""
        while True:
            # Phase 1: take the whole slot under the lock, then release it so a
            # submission during the backend write is never blocked by it.
            with self._lock:
                self._wake.wait_for(lambda: bool(self._pending) or self._stop)
                if not self._pending:
                    self._idle.notify_all()
                    return
                batch = self._pending
                self._pending = {}
                self._writing = True
            # Phase 2: write outside the lock. A failure is parked and raised on
            # the owner's next submit, drain, or close.
            try:
                self._backend.apply(batch)
            except BaseException as failure:  # noqa: BLE001 - reported to owner
                with self._lock:
                    self._error = failure
                    self._writing = False
                    self._idle.notify_all()
                logger.error(f"rank {self._rank} clock write {batch} failed: {failure}")
                return
            # Phase 3: publish progress and wake anyone draining.
            with self._lock:
                self._writes += len(batch)
                self._batches += 1
                self._writing = False
                self._idle.notify_all()


def transition_energy_j(
    from_power_w: float, to_power_w: float, switch_ms: float
) -> float:
    """Energy drawn while an SM clock ramps from one operating point to another.

    The device keeps executing across a DVFS transition, so board power moves
    continuously between the two operating points and the energy is the integral
    of that ramp. There is no dead-spin interval, and in particular no
    ``2 * switch_ms * TDP`` penalty: the board never leaves its power envelope,
    let alone sits at TDP doing nothing.

    Args:
        from_power_w: Board power at the clock being left.
        to_power_w: Board power at the clock being entered.
        switch_ms: Acknowledged duration of the clock change.

    Returns:
        Joules drawn over the transition.

    Raises:
        ValueError: If a power is negative or the duration is negative.
    """
    if from_power_w < 0.0 or to_power_w < 0.0:
        raise ValueError(
            f"board power must be non-negative, got from={from_power_w} to={to_power_w}"
        )
    if switch_ms < 0.0:
        raise ValueError(f"switch duration must be non-negative, got {switch_ms} ms")
    return 0.5 * (from_power_w + to_power_w) * (switch_ms / 1000.0)


def transition_overhead_j(
    from_power_w: float, to_power_w: float, switch_ms: float
) -> float:
    """Extra energy a transition costs over already running at the target clock.

    A downclock pays a small positive amount, because the ramp is still above
    the target for part of the window. An upclock is negative for the mirror
    reason. Either way it is half the power gap over one switch window, not the
    whole board envelope.

    Args:
        from_power_w: Board power at the clock being left.
        to_power_w: Board power at the clock being entered.
        switch_ms: Acknowledged duration of the clock change.

    Returns:
        Joules above (positive) or below (negative) the target steady state.
    """
    steady_j = to_power_w * (switch_ms / 1000.0)
    return transition_energy_j(from_power_w, to_power_w, switch_ms) - steady_j
