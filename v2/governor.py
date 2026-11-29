"""Cooperative resource governance: yield the machine to whoever else is using it.

A v2 worker is a polite house guest. It has work to do, but the volunteer's
machine is *theirs* first: if a game, a browser, a video export or another
inference server wants the GPU, the worker should slow down rather than
compete for it. This module is the policy and the pacing primitive; the probes
in the same file read the host without importing torch, ROCm libraries or any
third-party package.

The rule that makes this hard is attribution. Total GPU utilisation is ~100%
whether the load is ours or theirs, so a governor that keys on utilisation
alone throttles itself forever. Three layered signals resolve it:

1. **Exact per-process accounting** where the platform offers it. NVIDIA's
   ``pmon -c 1`` reports per-PID ``sm`` percentage (measured: 40 ms a call,
   86% for a foreign llama-server), so a foreign process that is actually
   computing is unambiguous.
2. **Process presence**. ``nvidia-smi --query-compute-apps`` (21 ms) and
   ``rocm-smi --showpids --json`` (110 ms) list the PIDs holding the device,
   with their memory. Presence is weaker than activity but it is immediate and
   it survives the attribution problem: a compute process that is resident is
   a reason to be courteous even before it saturates anything.
3. **Utilisation read while we are idle**, for graphics workloads (a game never
   appears in a compute-process list). This only means anything if the sample
   is taken when *we* are not the one loading the GPU, so ``Sample.attributed``
   records whether the platform's average had time to forget our own work.

Signal 3 is where the two GPU families genuinely differ, and the difference is
measured rather than assumed: AMD's ``gpu_busy_percent`` ramps from 0% to 99%
over about five seconds and decays over three, while NVIDIA's utilisation
reflects roughly the last second. ``Probe.busy_trust_idle_s`` carries that: a
busy reading is only attributed to somebody else once we have been idle long
enough for the platform's average to have forgotten us. A short listen window
is enough on NVIDIA and pointless on AMD, so on AMD the trigger has to come
from presence or CPU instead.

Policy is a duty cycle: the share of wall time the worker is allowed to
compute. Three tiers, yield fast and recover slowly, with hysteresis and dwell
so it cannot oscillate around a threshold:

===========  ==========================================  =================
tier         meaning                                     target duty
===========  ==========================================  =================
0 ``free``   nobody else is using the machine             1.0
1 ``policy`` a foreign compute process is resident,         0.5
             or the CPU is moderately loaded
2 ``defer``  a foreign process is actively computing,      0.15
             or the utilisation is higher than our own
             duty can explain
===========  ==========================================  =================

``duty_min`` is a floor, never zero, so a throttled worker still makes
progress: a round that takes an hour at full speed takes about seven at the
floor rather than never finishing.

Throttling changes *when* work happens and never *what* it computes. The
governor is consulted between units of work, so the units, their order and
their arithmetic are untouched; ``test_governor`` pins that by running the same
workload at full speed and at the floor and comparing the output hashes.

Every probe may fail, and failing is not an error condition: a missing
``nvidia-smi``, a container without ``/proc``, a driver that answers garbage or
a command that hangs all produce a ``Sample`` that says what could not be read,
and the governor keeps its current duty rather than guessing. Capability, not
assumption, decides which signals are trusted.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

__all__ = [
    "AmdProbe",
    "CompositeProbe",
    "CpuProbe",
    "ForeignProcess",
    "Governor",
    "GovernorError",
    "NvidiaProbe",
    "NullProbe",
    "Probe",
    "Sample",
    "TIERS",
]

TIERS = ("free", "policy", "defer")

_MIB = 1024 * 1024  # nvidia-smi reports MiB; every byte field here is bytes
_INT = re.compile(r"^-?\d+$")
_FLOAT = re.compile(r"^-?\d+(?:\.\d+)?$")


class GovernorError(ValueError):
    """The governor was configured with something it cannot honour."""


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


def _number(text: str) -> Optional[float]:
    """Parse a vendor field, tolerating the placeholders vendors actually emit.

    ``"[N/A]"``, ``"-"``, ``"N/A"``, an empty field and ``"0.5 W"`` all appear
    in real output. Anything unparseable becomes ``None`` rather than a guess.
    """
    token = text.strip().strip("[]").strip()
    if not token or token.upper() in {"N/A", "NA", "UNKNOWN", "NOT SUPPORTED", "-"}:
        return None
    head = token.split()[0].rstrip("%")
    if _FLOAT.match(head):
        return float(head)
    return None


@dataclass(frozen=True)
class ForeignProcess:
    """A process on the device that is not us or one of our children."""

    pid: int
    name: str = ""
    mem_bytes: Optional[int] = None
    sm_pct: Optional[float] = None

    def as_dict(self) -> dict:
        return {"pid": self.pid, "name": self.name,
                "memBytes": self.mem_bytes, "smPct": self.sm_pct}


@dataclass(frozen=True)
class Sample:
    """One reading of the host. Every field is optional because no platform
    exposes all of them, and ``errors`` says which parts were unavailable."""

    at: float
    probe: str
    gpu_busy_pct: Optional[float] = None
    gpu_mem_used: Optional[int] = None
    gpu_mem_total: Optional[int] = None
    foreign: tuple = ()
    cpu_load_per_core: Optional[float] = None
    cpu_pressure: Optional[float] = None
    mem_available_frac: Optional[float] = None
    # Seconds since the last keyboard or pointer event, where the platform can
    # say. A person at the machine is a reason to be polite even when nothing
    # is loaded: a worker that only yields to load still takes frames and fan.
    idle_seconds: Optional[float] = None
    # Laptop running on battery, and how much is left. Spending a volunteer's
    # battery on this round is a choice they did not make.
    on_battery: Optional[bool] = None
    battery_pct: Optional[int] = None
    # True when the busy reading was taken after we had been idle long enough
    # for the platform's averaging window to forget our own work.
    attributed: bool = False
    errors: tuple = ()

    @property
    def foreign_mem_frac(self) -> Optional[float]:
        used = sum(p.mem_bytes for p in self.foreign if p.mem_bytes)
        if not self.gpu_mem_total or not used:
            return None
        return _clamp(used / float(self.gpu_mem_total), 0.0, 1.0)

    @property
    def foreign_sm_pct(self) -> Optional[float]:
        values = [p.sm_pct for p in self.foreign if p.sm_pct is not None]
        return max(values) if values else None

    def as_dict(self) -> dict:
        return {
            "at": self.at, "probe": self.probe,
            "gpuBusyPct": self.gpu_busy_pct,
            "gpuMemUsed": self.gpu_mem_used,
            "gpuMemTotal": self.gpu_mem_total,
            "foreign": [p.as_dict() for p in self.foreign],
            "foreignMemFrac": self.foreign_mem_frac,
            "foreignSmPct": self.foreign_sm_pct,
            "cpuLoadPerCore": self.cpu_load_per_core,
            "cpuPressure": self.cpu_pressure,
            "memAvailableFrac": self.mem_available_frac,
            "idleSeconds": self.idle_seconds,
            "onBattery": self.on_battery,
            "batteryPct": self.battery_pct,
            "attributed": self.attributed,
            "errors": list(self.errors),
        }


class Probe:
    """A source of host facts. ``sample`` must never raise; failures are data."""

    name = "probe"
    # How long we must have been idle before a busy reading can be blamed on
    # somebody else. Measured, not guessed: see the module docstring.
    busy_trust_idle_s = 1.0

    def available(self) -> bool:
        return True

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        raise NotImplementedError


def _run(argv: Sequence[str], *, timeout: float) -> tuple:
    """Run a probe command. Returns ``(stdout, error)`` and never raises.

    A hung vendor tool must not hang the worker, so the timeout is mandatory
    and its expiry becomes an error string like any other failure.
    """
    try:
        proc = subprocess.run(list(argv), capture_output=True, text=True,
                              timeout=timeout)
    except FileNotFoundError:
        return "", "not installed"
    except subprocess.TimeoutExpired:
        return "", f"timed out after {timeout:g}s"
    except OSError as exc:
        return "", f"could not run: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return "", f"exit {proc.returncode}" + (f": {detail[0]}" if detail else "")
    return proc.stdout, ""


def _parent_pid(pid: int) -> Optional[int]:
    """Parent of ``pid`` from /proc, or None when unreadable."""
    try:
        with open(f"/proc/{int(pid)}/stat", "r") as handle:
            raw = handle.read()
    except (OSError, ValueError):
        return None
    # comm may contain spaces and parentheses, so split after the last ')'.
    tail = raw.rsplit(")", 1)[-1].split()
    try:
        return int(tail[1])
    except (IndexError, ValueError):
        return None


class _SelfTree:
    """Our pid and its descendants, which are not foreign to us."""

    def __init__(self, root: Optional[int] = None) -> None:
        self.root = os.getpid() if root is None else int(root)

    def contains(self, pid: int) -> bool:
        if pid == self.root:
            return True
        current = pid
        for _ in range(64):
            parent = _parent_pid(current)
            if parent is None or parent <= 1:
                return False
            if parent == self.root:
                return True
            current = parent
        return False


class CpuProbe(Probe):
    """Load average, memory headroom and Linux pressure-stall information.

    This is the one probe that is always available on Linux and never needs a
    GPU tool, so it is also the fallback when every vendor tool is missing. A
    game also competes for CPU and for memory bandwidth, and PSI reports actual
    stalls rather than queue length, so this signal catches contention that
    never touches the GPU at all.
    """

    name = "cpu"
    busy_trust_idle_s = 0.0  # load average is someone else's by construction

    def __init__(self) -> None:
        self._cores = max(1, os.cpu_count() or 1)
        self._have_proc = os.path.isdir("/proc")

    def available(self) -> bool:
        return self._have_proc

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        errors = []
        load_per_core = pressure = mem_frac = None
        try:
            with open("/proc/loadavg", "r") as handle:
                load_per_core = float(handle.read().split()[0]) / self._cores
        except (OSError, ValueError, IndexError):
            errors.append("no loadavg")
        try:
            with open("/proc/pressure/cpu", "r") as handle:
                match = re.search(r"some avg10=([\d.]+)", handle.read())
            if match:
                pressure = float(match.group(1))
        except (OSError, ValueError):
            errors.append("no cpu pressure")
        try:
            with open("/proc/meminfo", "r") as handle:
                info = dict(
                    (line.split(":", 1)[0], line.split(":", 1)[1].strip())
                    for line in handle if ":" in line
                )
            avail = float(info["MemAvailable"].split()[0])
            total = float(info["MemTotal"].split()[0])
            mem_frac = _clamp(avail / total, 0.0, 1.0)
        except (OSError, KeyError, ValueError, IndexError):
            errors.append("no meminfo")
        return Sample(at=now, probe=self.name, cpu_load_per_core=load_per_core,
                      cpu_pressure=pressure, mem_available_frac=mem_frac,
                      attributed=True, errors=tuple(errors))


class NvidiaProbe(Probe):
    """NVIDIA: device utilisation, compute-process list, and per-PID activity.

    ``pmon`` is the only signal on either family that says *which* process is
    executing kernels, so it is worth its 40 ms. It is rate limited by the
    governor's sample interval, and its absence (older driver, MIG, permission)
    degrades to presence-only rather than failing.
    """

    name = "nvidia"
    busy_trust_idle_s = 0.3

    def __init__(self, *, timeout: float = 5.0, pmon: bool = True,
                 pmon_ttl_s: float = 10.0,
                 executable: str = "nvidia-smi") -> None:
        self.timeout = float(timeout)
        self.pmon = bool(pmon)
        # Measured at 40 ms a call, so it is refreshed on a schedule rather
        # than every sample: presence and memory already say enough to back
        # off, and per-process activity only refines the reason.
        self.pmon_ttl_s = float(pmon_ttl_s)
        self._pmon_at: Optional[float] = None
        self._pmon_activity: dict = {}
        self.executable = executable
        self._tree = _SelfTree()
        self._available: Optional[bool] = None

    def available(self) -> bool:
        if self._available is None:
            out, err = _run([self.executable, "--query-gpu=index",
                             "--format=csv,noheader"], timeout=self.timeout)
            self._available = not err and bool(out.strip())
        return self._available

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        errors = []
        busy = mem_used = mem_total = None
        out, err = _run([self.executable,
                         "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                         "--format=csv,noheader,nounits"], timeout=self.timeout)
        if err:
            errors.append(f"query-gpu: {err}")
        else:
            for line in out.strip().splitlines():
                cells = [cell.strip() for cell in line.split(",")]
                if len(cells) < 4:
                    continue
                util = _number(cells[1])
                used, total = _number(cells[2]), _number(cells[3])
                # Several cards: the busiest one is the one to be polite to.
                if util is not None:
                    busy = util if busy is None else max(busy, util)
                if used is not None and total:
                    if mem_total is None or total > mem_total:
                        mem_used, mem_total = int(used) * _MIB, int(total) * _MIB
        foreign: list = []
        apps, err = _run([self.executable,
                          "--query-compute-apps=pid,process_name,used_memory",
                          "--format=csv,noheader,nounits"], timeout=self.timeout)
        if err:
            errors.append(f"compute-apps: {err}")
        else:
            for line in apps.strip().splitlines():
                cells = [cell.strip() for cell in line.split(",")]
                if len(cells) < 2 or not _INT.match(cells[0]):
                    continue
                pid = int(cells[0])
                if self._tree.contains(pid):
                    continue
                mem = _number(cells[2]) if len(cells) > 2 else None
                foreign.append(ForeignProcess(
                    pid=pid, name=cells[1],
                    mem_bytes=int(mem) * _MIB if mem is not None else None))
        if self.pmon and foreign:
            # Only worth the call when somebody else is already on the device.
            due = (self._pmon_at is None
                   or now - self._pmon_at >= self.pmon_ttl_s)
            if due:
                out, err = _run([self.executable, "pmon", "-c", "1"],
                                timeout=self.timeout)
                if err:
                    errors.append(f"pmon: {err}")
                else:
                    activity = {}
                    for line in out.splitlines():
                        cells = line.split()
                        if not cells or cells[0].startswith("#") or len(cells) < 4:
                            continue
                        if not _INT.match(cells[1]):
                            continue
                        activity[int(cells[1])] = _number(cells[3])
                    self._pmon_activity = activity
                    self._pmon_at = now
            activity = self._pmon_activity
            foreign = [
                ForeignProcess(pid=p.pid, name=p.name, mem_bytes=p.mem_bytes,
                               sm_pct=activity.get(p.pid))
                for p in foreign
            ]
        return Sample(at=now, probe=self.name,
                      gpu_busy_pct=_clamp(busy, 0.0, 100.0) if busy is not None else None,
                      gpu_mem_used=mem_used, gpu_mem_total=mem_total,
                      foreign=tuple(foreign), attributed=attributed,
                      errors=tuple(errors))


class AmdProbe(Probe):
    """AMD: sysfs utilisation and VRAM, plus ``rocm-smi`` for the process list.

    ``gpu_busy_percent`` is a long average (measured: ~5 s to climb, ~3 s to
    decay), so it is only attributed to foreign work after that much idle
    time; ``busy_trust_idle_s`` says so and the governor honours it. The
    process list comes from ``rocm-smi --showpids --json``, whose exact value
    layout varies between releases, so the VRAM figure is taken as the largest
    plain integer field rather than by column position.
    """

    name = "amd"
    busy_trust_idle_s = 3.5

    def __init__(self, *, card: int = 0, timeout: float = 5.0,
                 processes: bool = True,
                 executable: str = "rocm-smi",
                 sysfs_root: str = "/sys/class/drm") -> None:
        self.card = int(card)
        self.timeout = float(timeout)
        self.processes = bool(processes)
        self.executable = executable
        self.device = os.path.join(sysfs_root, f"card{self.card}", "device")
        self._tree = _SelfTree()
        self._available: Optional[bool] = None

    def available(self) -> bool:
        if self._available is None:
            self._available = os.path.exists(
                os.path.join(self.device, "gpu_busy_percent"))
        return self._available

    def _read_int(self, name: str) -> Optional[int]:
        try:
            with open(os.path.join(self.device, name), "r") as handle:
                return int(handle.read().strip())
        except (OSError, ValueError):
            return None

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        errors = []
        busy = self._read_int("gpu_busy_percent")
        if busy is None:
            errors.append("no gpu_busy_percent")
        mem_used = self._read_int("mem_info_vram_used")
        mem_total = self._read_int("mem_info_vram_total")
        foreign: list = []
        if self.processes:
            out, err = _run([self.executable, "--showpids", "--json"],
                            timeout=self.timeout)
            if err:
                errors.append(f"showpids: {err}")
            else:
                foreign = self._parse_pids(out, errors)
        return Sample(at=now, probe=self.name,
                      gpu_busy_pct=_clamp(busy, 0.0, 100.0) if busy is not None else None,
                      gpu_mem_used=mem_used, gpu_mem_total=mem_total,
                      foreign=tuple(foreign), attributed=attributed,
                      errors=tuple(errors))

    def _parse_pids(self, out: str, errors: list) -> list:
        # Measured: rocm-smi prints nothing at all (exit 0) when the GPU has no
        # process attached, so empty output means "nobody", not "unreadable".
        if not out.strip():
            return []
        try:
            payload = json.loads(out)
        except ValueError as exc:
            errors.append(f"showpids: unreadable json ({exc})")
            return []
        system = payload.get("system") if isinstance(payload, dict) else None
        if not isinstance(system, dict):
            errors.append("showpids: no system table")
            return []
        found = []
        for key, value in system.items():
            match = re.match(r"^PID(\d+)$", str(key))
            if not match:
                continue
            pid = int(match.group(1))
            if self._tree.contains(pid):
                continue
            fields = [cell.strip() for cell in str(value).split(",")]
            mem = None
            for cell in fields:
                if _INT.match(cell) and int(cell) >= 1024:
                    mem = int(cell) if mem is None else max(mem, int(cell))
            found.append(ForeignProcess(pid=pid,
                                        name=fields[0] if fields else "",
                                        mem_bytes=mem))
        return found


class CompositeProbe(Probe):
    """Run several probes and merge what they could read.

    Failures are isolated per probe, so a broken vendor tool degrades the
    picture instead of blinding the governor. Merging takes the strictest
    reading of each fact: the busiest card, the largest foreign footprint.
    """

    name = "composite"

    def __init__(self, probes: Sequence[Probe]) -> None:
        self.probes = tuple(probes)
        if not self.probes:
            raise GovernorError("CompositeProbe needs at least one probe")

    @property
    def busy_trust_idle_s(self) -> float:
        return max(p.busy_trust_idle_s for p in self.probes)

    def available(self) -> bool:
        return any(p.available() for p in self.probes)

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        samples = []
        errors: list = []
        for probe in self.probes:
            try:
                if not probe.available():
                    errors.append(f"{probe.name}: unavailable")
                    continue
                samples.append(probe.sample(now=now, attributed=attributed))
            except Exception as exc:  # a probe must never take the loop down
                errors.append(f"{probe.name}: {type(exc).__name__}: {exc}")
        samples = [s for s in samples if s is not None]
        if not samples:
            return Sample(at=now, probe=self.name, attributed=attributed,
                          errors=tuple(errors) or ("no probe answered",))
        busy = [s.gpu_busy_pct for s in samples if s.gpu_busy_pct is not None]
        loads = [s.cpu_load_per_core for s in samples
                 if s.cpu_load_per_core is not None]
        pressures = [s.cpu_pressure for s in samples if s.cpu_pressure is not None]
        mems = [s.mem_available_frac for s in samples
                if s.mem_available_frac is not None]
        foreign: dict = {}
        for sample in samples:
            for proc in sample.foreign:
                foreign.setdefault(proc.pid, proc)
        idles = [s.idle_seconds for s in samples if s.idle_seconds is not None]
        batteries = [s.battery_pct for s in samples if s.battery_pct is not None]
        power = [s.on_battery for s in samples if s.on_battery is not None]
        used = [s.gpu_mem_used for s in samples if s.gpu_mem_used]
        total = [s.gpu_mem_total for s in samples if s.gpu_mem_total]
        return Sample(
            at=now, probe="+".join(s.probe for s in samples),
            gpu_busy_pct=max(busy) if busy else None,
            gpu_mem_used=max(used) if used else None,
            gpu_mem_total=max(total) if total else None,
            foreign=tuple(foreign.values()),
            cpu_load_per_core=max(loads) if loads else None,
            cpu_pressure=max(pressures) if pressures else None,
            mem_available_frac=min(mems) if mems else None,
            # The shortest idle time is the strictest reading: if any probe
            # saw the user move, the user moved.
            idle_seconds=min(idles) if idles else None,
            on_battery=(True if any(power) else False) if power else None,
            battery_pct=min(batteries) if batteries else None,
            attributed=any(s.attributed for s in samples),
            errors=tuple(errors) + tuple(e for s in samples for e in s.errors),
        )


class NullProbe(Probe):
    """Says nothing, so the governor behaves as if the host were idle."""

    name = "null"
    busy_trust_idle_s = 0.0

    def available(self) -> bool:
        return True

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        return Sample(at=now, probe=self.name, attributed=True)


class Governor:
    """Decide how much of the wall clock the worker may use, then pace it.

    ``mode`` is ``"active"`` (pace), ``"monitor"`` (sample and record, never
    sleep — for a first deployment where the operator wants to see what the
    policy *would* do) or ``"off"`` (do not even sample).

    ``workload`` says whether this worker uses the GPU at all. ``"gpu"`` (the
    default) subtracts our own duty from a utilisation reading before blaming
    the difference on anybody else, so a worker that legitimately saturates the
    card is never throttled by its own load. ``"cpu"`` is for a numpy worker
    that never touches the GPU: then the whole reading is somebody else's and
    no idle window is needed to attribute it, which is the only reliable
    attribution available on a platform without per-process counters.

    The governor is single-threaded by design: one worker loop owns one
    governor. It holds no locks and never blocks on anything but its own
    pacing sleep.
    """

    def __init__(self, probe: Optional[Probe] = None, *,
                 mode: str = "active",
                 workload: str = "gpu",
                 active_idle_s: float = 30.0,
                 respect_battery: bool = True,
                 duty_max: float = 1.0,
                 duty_present: float = 0.5,
                 duty_min: float = 0.15,
                 busy_threshold: float = 50.0,
                 foreign_sm_threshold: float = 20.0,
                 foreign_mem_threshold: float = 0.25,
                 cpu_load_threshold: float = 0.6,
                 cpu_pressure_threshold: float = 25.0,
                 hysteresis: float = 8.0,
                 dwell_samples: int = 2,
                 recover_step: float = 0.25,
                 sample_interval_s: float = 2.0,
                 listen_interval_s: float = 5.0,
                 listen_window_s: float = 0.25,
                 listen_cap_s: float = 0.5,
                 deep_listen_interval_s: float = 30.0,
                 deep_listen_window_s: Optional[float] = None,
                 idle_grace_s: float = 0.2,
                 max_sleep_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if mode not in {"active", "monitor", "off"}:
            raise GovernorError("mode must be 'active', 'monitor' or 'off'")
        if workload not in {"gpu", "cpu"}:
            raise GovernorError("workload must be 'gpu' or 'cpu'")
        if active_idle_s < 0:
            raise GovernorError("active_idle_s must not be negative")
        if not 0.0 < duty_min <= duty_present <= duty_max <= 1.0:
            raise GovernorError(
                "duty levels must satisfy 0 < min <= present <= max <= 1")
        for label, value in (("busy_threshold", busy_threshold),
                             ("foreign_sm_threshold", foreign_sm_threshold),
                             ("cpu_load_threshold", cpu_load_threshold),
                             ("cpu_pressure_threshold", cpu_pressure_threshold)):
            if value <= 0:
                raise GovernorError(f"{label} must be positive")
        if not 0.0 <= foreign_mem_threshold <= 1.0:
            raise GovernorError("foreign_mem_threshold must be in [0, 1]")
        if hysteresis < 0:
            raise GovernorError("hysteresis must not be negative")
        if dwell_samples < 1:
            raise GovernorError("dwell_samples must be at least 1")
        if not 0.0 < recover_step <= 1.0:
            raise GovernorError("recover_step must be in (0, 1]")
        if sample_interval_s <= 0 or listen_interval_s < 0 or listen_window_s < 0:
            raise GovernorError("sampling windows must be non-negative")
        if listen_cap_s < 0 or deep_listen_interval_s < 0:
            raise GovernorError("listen schedule must be non-negative")
        if idle_grace_s < 0 or max_sleep_s <= 0:
            raise GovernorError("idle_grace_s and max_sleep_s are out of range")
        self.probe = probe if probe is not None else NullProbe()
        self.mode = mode
        self.workload = workload
        self.active_idle_s = float(active_idle_s)
        self.respect_battery = bool(respect_battery)
        self.duty_max = float(duty_max)
        self.duty_present = float(duty_present)
        self.duty_min = float(duty_min)
        self.busy_threshold = float(busy_threshold)
        self.foreign_sm_threshold = float(foreign_sm_threshold)
        self.foreign_mem_threshold = float(foreign_mem_threshold)
        self.cpu_load_threshold = float(cpu_load_threshold)
        self.cpu_pressure_threshold = float(cpu_pressure_threshold)
        self.hysteresis = float(hysteresis)
        self.dwell_samples = int(dwell_samples)
        self.recover_step = float(recover_step)
        self.sample_interval_s = float(sample_interval_s)
        self.listen_interval_s = float(listen_interval_s)
        self.listen_window_s = float(listen_window_s)
        self.listen_cap_s = float(listen_cap_s)
        self.deep_listen_interval_s = float(deep_listen_interval_s)
        self.deep_listen_window_s = (None if deep_listen_window_s is None
                                     else float(deep_listen_window_s))
        self.idle_grace_s = float(idle_grace_s)
        self.max_sleep_s = float(max_sleep_s)
        self._clock = clock
        self._sleep = sleep

        self.duty = self.duty_max
        self.tier = 0
        self.reason = "no sample yet"
        self.samples = 0
        self.last_sample: Optional[Sample] = None
        self.units = 0
        self.work_s = 0.0
        self.idle_s = 0.0
        self.slept_s = 0.0
        self.errors: list = []
        self._free_run = 0
        self._t0: Optional[float] = None
        self._last_sample_at: Optional[float] = None
        self._last_listen_at: Optional[float] = None
        self._last_deep_at: Optional[float] = None
        self._idle_run_s = 0.0

    def stats(self) -> dict:
        return {
            "mode": self.mode,
            "probe": self.probe.name,
            "tier": self.tier,
            "tierName": TIERS[self.tier],
            "reason": self.reason,
            "duty": round(self.duty, 4),
            "samples": self.samples,
            "units": self.units,
            "workSeconds": round(self.work_s, 4),
            "idleSeconds": round(self.idle_s, 4),
            "sleptSeconds": round(self.slept_s, 4),
            "foreign": [p.as_dict() for p in (self.last_sample.foreign
                                              if self.last_sample else ())],
            "errors": list(self.errors[-8:]),
        }

    # -- policy -----------------------------------------------------------
    def classify(self, sample: Sample) -> tuple:
        """Return ``(tier, reason)`` for one sample.

        Rules are ordered by how much they can be trusted. Exact per-process
        activity wins; presence is next; a utilisation reading is only
        believed when it cannot be our own work (``attributed``, or a caller
        that declared it never touches the GPU); CPU pressure is a proxy but it
        is never wrong about the machine being busy. Two facts that Linux does
        not report can only raise the tier: a person at the keyboard, and a
        laptop running on battery.
        """
        high = self.hysteresis / 2.0
        sm = sample.foreign_sm_pct
        mem = sample.foreign_mem_frac
        busy = sample.gpu_busy_pct
        # What share of the wall clock is somebody else's GPU work? When we
        # were idle the whole reading is theirs; when we were computing, our
        # own contribution is at most our duty, so the remainder is a lower
        # bound on theirs. A CPU-only workload never touches the GPU at all,
        # which makes the whole reading theirs — this is what lets a numpy
        # worker notice a game on a platform with no per-process counters.
        share = None
        if busy is not None:
            if self.workload == "cpu" or sample.attributed:
                share = busy / 100.0
            else:
                share = max(0.0, busy / 100.0 - self.duty)

        tier, reason = 0, "no foreign load"
        load = sample.cpu_load_per_core
        pressure = sample.cpu_pressure
        if sm is not None and sm >= self.foreign_sm_threshold:
            tier, reason = 2, f"foreign process at {sm:.0f}% sm"
        elif (mem is not None and mem >= self.foreign_mem_threshold
              and busy is not None and busy >= self.busy_threshold - high):
            tier, reason = 2, f"foreign process holds {mem:.0%} of VRAM, GPU {busy:.0f}%"
        elif sample.foreign:
            names = ", ".join(sorted({p.name or str(p.pid) for p in sample.foreign}))
            tier, reason = 1, f"{len(sample.foreign)} foreign process(es): {names}"
        elif share is not None and share >= self.busy_threshold / 100.0:
            tier, reason = 2, f"GPU {busy:.0f}% is not ours ({share:.0%} foreign)"
        elif load is not None and load >= self.cpu_load_threshold + high / 100.0:
            tier, reason = 2, f"CPU load {load:.2f}/core"
        elif pressure is not None and pressure >= self.cpu_pressure_threshold:
            tier, reason = 2, f"CPU pressure {pressure:.0f}%"
        elif load is not None and load >= self.cpu_load_threshold / 2.0:
            tier, reason = 1, f"CPU load {load:.2f}/core"

        # A person at the machine owns it, whether or not anything is loaded.
        # With foreign work as well, step aside rather than half-compete.
        if (self.active_idle_s > 0 and sample.idle_seconds is not None
                and sample.idle_seconds < self.active_idle_s):
            active = f"user active {sample.idle_seconds:.0f}s ago"
            if tier >= 1 or (share is not None and share >= 0.2):
                tier = 2
                reason = f"{active}; {reason}"
            else:
                tier = 1
                reason = active
        if self.respect_battery and sample.on_battery:
            if tier == 0:
                tier, reason = 1, "on battery"
            else:
                reason = f"{reason} (on battery)"
        return tier, reason

    def observe(self, sample: Sample) -> None:
        """Apply one sample to the duty cycle."""
        tier, reason = self.classify(sample)
        self.samples += 1
        self.last_sample = sample
        self.tier = tier
        self.reason = reason
        if sample.errors:
            self.errors.extend(sample.errors)
            del self.errors[:-16]
        if tier == 2:
            # Yield immediately: a frame dropped by the game is worse than a
            # round finished a little later.
            self.duty = self.duty_min
            self._free_run = 0
        elif tier == 1:
            self.duty = min(self.duty, self.duty_present)
            self._free_run = 0
        else:
            # Recover slowly, so a gap between two frames is not read as an
            # idle machine and the duty does not sawtooth.
            self._free_run += 1
            if self._free_run >= self.dwell_samples:
                self.duty = min(self.duty_max, self.duty + self.recover_step)

    # -- pacing -----------------------------------------------------------
    def begin(self) -> None:
        """Mark the start of one unit of work."""
        if self.mode == "off":
            return
        now = self._clock()
        # Sample first and start the clock afterwards: the probe's own cost is
        # not this unit's compute, and charging it as work would under-sleep.
        self._maybe_sample(now, idle_run_s=self._idle_run_s)
        self._t0 = self._clock()

    def end(self) -> float:
        """Mark the end of one unit of work, then sleep as the duty requires.

        Returns the seconds slept. The sleep is computed from the *measured*
        duration of the unit, so a unit that took longer than expected is not
        over-slept and a unit that returned instantly does not stall.
        """
        if self.mode == "off":
            self._t0 = None
            return 0.0
        now = self._clock()
        elapsed = 0.0 if self._t0 is None else max(0.0, now - self._t0)
        self._t0 = None
        self.units += 1
        self.work_s += elapsed
        self._idle_run_s = 0.0
        if self.mode == "monitor":
            self._maybe_sample(now, idle_run_s=0.0)
            return 0.0
        target = self.duty if self.duty > 0 else self.duty_min
        sleep_s = elapsed * (1.0 - target) / target
        if sleep_s > 0:
            sleep_s = min(sleep_s, self.max_sleep_s)
            if sleep_s >= 1e-3:
                self._sleep(sleep_s)
                self.idle_s += sleep_s
                self.slept_s += sleep_s
                now = self._clock()
                self._idle_run_s = sleep_s
                self._maybe_sample(now, idle_run_s=self._idle_run_s)
        self._listen(now)
        self._deep_listen(now)
        return sleep_s

    def _listen(self, now: float) -> None:
        """Stand still long enough to hear, but only where hearing is possible.

        A cheap window is useful only when the platform's averaging constant
        is short (NVIDIA, ~1 s). On AMD the constant is ~5 s up and ~3 s down,
        so a 0.25 s window reads back our own work and tells us nothing; the
        governor declines to spend that 5% and relies on presence and CPU
        signals instead.
        """
        if self.listen_interval_s <= 0 or self.listen_window_s <= 0:
            return
        if self.probe.busy_trust_idle_s > self.listen_cap_s:
            return
        # Schedule from the previous listen, not from the previous sample: a
        # sample taken at the top of this unit says nothing about whether we
        # have stood still long enough to hear anyone else.
        last = self._last_listen_at
        if last is None:
            self._last_listen_at = now
            return
        if now - last < self.listen_interval_s:
            return
        window = min(max(self.listen_window_s, self.probe.busy_trust_idle_s),
                     self.max_sleep_s)
        self._sleep(window)
        self.idle_s += window
        self.slept_s += window
        self._last_listen_at = self._clock()
        self._maybe_sample(self._clock(),
                           idle_run_s=self._idle_run_s + window)

    def _deep_listen(self, now: float) -> None:
        """Resolve "the GPU is busy and we do not know whose work it is".

        On a platform with a long averaging window the short listen cannot
        answer that, so when the device looks busy but the reading cannot be
        attributed to anyone, the governor occasionally pays for a long window
        — sized by the platform's own decay constant — and then knows. On
        NVIDIA the cheap listen has already attributed the load, so this path
        never fires there.
        """
        if self.deep_listen_interval_s <= 0:
            return
        sample = self.last_sample
        if sample is None or sample.attributed:
            return
        if sample.gpu_busy_pct is None or sample.gpu_busy_pct < self.busy_threshold:
            return
        if self._last_deep_at is None:
            # Baseline the schedule; otherwise "time since the last deep
            # listen" never advances and the path can never fire.
            self._last_deep_at = now
            return
        if now - self._last_deep_at < self.deep_listen_interval_s:
            return
        window = self.deep_listen_window_s
        if window is None:
            window = self.probe.busy_trust_idle_s
        if window <= 0:
            return
        window = min(window, self.max_sleep_s)
        self._sleep(window)
        self.idle_s += window
        self.slept_s += window
        self._last_deep_at = self._clock()
        self._maybe_sample(self._clock(),
                           idle_run_s=self._idle_run_s + window)

    def _maybe_sample(self, now: float, *, idle_run_s: float) -> None:
        last = self._last_sample_at
        if last is not None and now - last < self.sample_interval_s:
            return
        attributed = idle_run_s >= self.probe.busy_trust_idle_s
        started = self._clock()
        try:
            sample = self.probe.sample(now=now, attributed=attributed)
        except Exception as exc:  # defence in depth: a probe must not kill us
            self.errors.append(f"{self.probe.name}: {type(exc).__name__}: {exc}")
            self._last_sample_at = now
            return
        spent = self._clock() - started
        # Probe cost is not our compute; charging it as work would make the
        # duty look higher than it is and under-sleep.
        self.idle_s += spent
        self._last_sample_at = now
        self.observe(sample)

    def pace(self):
        """Context manager: ``with gov.pace(): do_one_unit()``."""
        return _Pacing(self)


class _Pacing:
    def __init__(self, governor: Governor) -> None:
        self.governor = governor

    def __enter__(self) -> Governor:
        self.governor.begin()
        return self.governor

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.governor.end()
        return False
