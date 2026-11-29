"""GPU contention signals for the two platforms the Linux probes cannot see.

The governor's policy is platform-neutral; only the probes are not. This module
holds the macOS and Windows probes plus the pure parsers they depend on, so the
parts that can be checked on any machine are checked on every machine.

**Windows.** The counter is ``\\GPU Engine(*)\\Utilization Percentage``, which is
the one Task Manager reads. Its instance names carry the PID
(``pid_1234_engtype_3D_0``), which solves the problem ``nvidia-smi`` has: its
compute-apps list never shows WDDM graphics work, so a game is invisible there
while it is plainly visible here. Two consequences are load-bearing and cheap to
get wrong:

* the counter is a **rate**, so one collection has nothing to measure against
  and the first sample after opening the query returns nothing — the probe
  reports "no reading yet" rather than 0%, because 0% means "idle" to the policy;
* the instance set changes as processes come and go, so the read must handle
  ``PDH_MORE_DATA`` and retry with a larger buffer.

Reference implementations that do exactly this in production: cubecl-monitoring
(Rust), gpu-turnstile (Go), and llama-swap's Windows GPU monitoring, all of
which sum ``\\GPU Engine(*)`` instances by engine type. LibreHardwareMonitor
prefers NVML/ADL behind this and falls back to the same counters.

**macOS.** There is no public per-process GPU API, so utilisation comes from the
IOKit registry: every accelerator publishes ``PerformanceStatistics`` with
``"Device Utilization %"`` (also ``"Renderer Utilization %"`` and
``"Tiler Utilization %"``), on Intel, AMD and Apple's AGX accelerators alike.
``exelban/stats`` and the Atoll dynamic-island project both read it that way,
with ``"GPU Activity(%)"`` as an alternate key on some drivers. User activity
comes from ``IOHIDSystem``'s ``HIDIdleTime`` in nanoseconds, and battery state
from ``pmset -g batt``.

Both platforms also answer a question Linux does not: **is a person at the
machine?** A worker that only yields to load still spins a fan and takes frames
from someone typing. The policy treats an active user as a reason to be polite
even when nothing is loaded, and a laptop on battery as a reason not to spend it.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
from typing import Callable, Optional

from .governor import (AmdProbe, CompositeProbe, CpuProbe, ForeignProcess,
                       GovernorError, NvidiaProbe, Probe, Sample, _clamp,
                       _run)

__all__ = [
    "MacGpuProbe",
    "host_probe",
    "platform_probe",
    "PDH_GPU_ENGINE_PATH",
    "WindowsGpuProbe",
    "parse_hid_idle_seconds",
    "parse_ioreg_utilization",
    "parse_pdh_engine_instance",
    "parse_pmset",
    "sum_pdh_engine_items",
]

#: The counter Task Manager reads. ``(*)`` means "every instance", which is what
#: makes the per-PID names visible; a named instance would pin one process.
PDH_GPU_ENGINE_PATH = r"\GPU Engine(*)\Utilization Percentage"

_PDH_MORE_DATA = 0x800007D2
_PDH_NO_DATA = 0x800007D5
_PDH_INVALID_DATA = 0xC0000BBC

# Engine types worth counting. Copy/Video are real work too (an export is
# exactly the case the user asked about), so everything is summed; the split is
# only reported.
_ENGINE_TYPES = ("3D", "Compute", "Copy", "VideoDecode", "VideoEncode", "VideoProcessing")


def _number(text: str) -> Optional[float]:
    try:
        return float(str(text).strip().strip(","))
    except (TypeError, ValueError):
        return None


def parse_ioreg_utilization(text: str) -> Optional[float]:
    """Busiest accelerator's utilisation, from ``ioreg -c IOAccelerator``.

    Several accelerators can be present (integrated plus discrete, or an eGPU),
    and the one that is busy is the one to be polite to. ``Device Utilization %``
    is the key that exists on every vendor; ``GPU Activity(%)`` is the alternate
    some drivers publish instead.
    """
    values = []
    for key in ("Device Utilization %", "GPU Activity\\(%\\)"):
        for match in re.finditer(r'"' + key + r'"\s*=\s*(\d+(?:\.\d+)?)', text):
            value = _number(match.group(1))
            if value is not None:
                values.append(_clamp(value, 0.0, 100.0))
    return max(values) if values else None


def parse_hid_idle_seconds(text: str) -> Optional[float]:
    """Seconds since the last HID event, from ``IOHIDSystem``'s HIDIdleTime.

    The value is in nanoseconds and is a 64-bit integer, so it is parsed as a
    string rather than a float: 10^17 ns is a long uptime and still exact.
    """
    match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', text)
    if not match:
        return None
    return int(match.group(1)) / 1e9


def parse_pmset(text: str) -> tuple:
    """``(on_battery, percent)`` from ``pmset -g batt``.

    A desktop prints "Now drawing from 'AC Power'" with no percentage, which is
    ``(False, None)`` — not an unknown state.
    """
    on_battery = "Battery Power" in text
    match = re.search(r"(\d{1,3})%", text)
    percent = int(match.group(1)) if match else None
    if percent is not None:
        percent = int(_clamp(percent, 0, 100))
    return on_battery, percent


def parse_pdh_engine_instance(name: str) -> Optional[tuple]:
    """``pid_1234_engtype_3D_0`` -> ``(1234, "3D")``.

    The trailing index distinguishes several engines of the same type owned by
    one process; the type is what matters for reporting, the PID for
    attribution.
    """
    match = re.fullmatch(r"pid_(\d+)_engtype_([A-Za-z0-9]+)_\d+", str(name).strip())
    if not match:
        return None
    return int(match.group(1)), match.group(2)


def sum_pdh_engine_items(items) -> dict:
    """Sum ``(instance_name, usage_percent)`` pairs into ``{pid: percent}``.

    Summing is what Task Manager does: a process driving several engines is
    using that much of the adapter, and a game plus its launcher are two PIDs
    with two rows. Unparseable names and non-positive values are dropped.
    """
    totals: dict = {}
    for name, value in items:
        parsed = parse_pdh_engine_instance(name)
        if parsed is None:
            continue
        percent = _number(value)
        if percent is None or percent <= 0:
            continue
        pid, _engine = parsed
        totals[pid] = totals.get(pid, 0.0) + percent
    return {pid: _clamp(value, 0.0, 100.0) for pid, value in totals.items()}


class _PdhGpuEngine:
    """An open PDH query over ``PDH_GPU_ENGINE_PATH``.

    Deliberately thin: the parsing is in ``sum_pdh_engine_items`` and is tested
    everywhere, while this class is only constructible on Windows. Any failure
    here is reported by the probe as an error string, never raised.
    """

    def __init__(self) -> None:
        if os.name != "nt":
            raise OSError("PDH is only available on Windows")
        self._primed = False
        self._pdh = ctypes.WinDLL("pdh.dll")
        self._query = ctypes.c_void_p()
        status = self._pdh.PdhOpenQueryW(None, 0, ctypes.byref(self._query))
        if status != 0:
            raise OSError(f"PdhOpenQuery: {status:#010x}")
        self._counter = ctypes.c_void_p()
        status = self._pdh.PdhAddEnglishCounterW(
            self._query, ctypes.c_wchar_p(PDH_GPU_ENGINE_PATH), 0,
            ctypes.byref(self._counter))
        if status != 0:
            self._pdh.PdhCloseQuery(self._query)
            raise OSError(f"PdhAddEnglishCounter: {status:#010x}")

    def read(self) -> tuple:
        """``(totals_by_pid, error)``; totals is empty while priming."""
        status = self._pdh.PdhCollectQueryData(self._query)
        if status != 0:
            return {}, f"PdhCollectQueryData: {status:#010x}"
        if not self._primed:
            # A rate counter has no previous reading to compare with. Saying
            # "idle" here would be a lie the policy acts on.
            self._primed = True
            return {}, "primed"
        buffer = ctypes.create_string_buffer(4096)
        size = ctypes.c_uint32(len(buffer))
        count = ctypes.c_uint32(0)
        for _ in range(4):
            status = self._pdh.PdhGetFormattedCounterArrayW(
                self._counter, 0x00000200, ctypes.byref(size),
                ctypes.byref(count), buffer)
            if status == 0:
                break
            if status in (_PDH_NO_DATA, _PDH_INVALID_DATA):
                return {}, ""
            if status != _PDH_MORE_DATA:
                return {}, f"PdhGetFormattedCounterArray: {status:#010x}"
            buffer = ctypes.create_string_buffer(max(size.value, 1))
            size = ctypes.c_uint32(len(buffer))
        else:
            return {}, "PdhGetFormattedCounterArray: kept asking for more data"

        class _Value(ctypes.Structure):
            _fields_ = [("CStatus", ctypes.c_uint32),
                        ("_pad", ctypes.c_uint32),
                        ("doubleValue", ctypes.c_double)]

        class _Item(ctypes.Structure):
            _fields_ = [("szName", ctypes.c_wchar_p), ("FmtValue", _Value)]

        items = ctypes.cast(buffer, ctypes.POINTER(_Item))
        pairs = []
        for index in range(count.value):
            item = items[index]
            # PDH_CSTATUS_VALID_DATA / PDH_CSTATUS_NEW_DATA are the good ones.
            if item.FmtValue.CStatus not in (0, 1) or not item.szName:
                continue
            pairs.append((item.szName, item.FmtValue.doubleValue))
        return sum_pdh_engine_items(pairs), ""


class WindowsGpuProbe(Probe):
    """Windows: PDH per-process GPU engines, user idle time, battery state."""

    name = "windows"
    busy_trust_idle_s = 1.0

    def __init__(self, *, timeout: float = 5.0,
                 idle: Optional[Callable[[], Optional[float]]] = None,
                 power: Optional[Callable[[], tuple]] = None) -> None:
        self.timeout = float(timeout)
        self._engine: Optional[_PdhGpuEngine] = None
        self._idle = idle or self._windows_idle_seconds
        self._power = power or self._windows_power
        self._tree = None
        self._opened = False

    def available(self) -> bool:
        return os.name == "nt"

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        errors = []
        if os.name != "nt":
            return Sample(at=now, probe=self.name, attributed=attributed,
                          errors=("not a Windows host",))
        utilization: dict = {}
        try:
            if self._engine is None:
                self._engine = _PdhGpuEngine()
            utilization, error = self._engine.read()
            if error and error != "primed":
                errors.append(error)
        except OSError as exc:
            errors.append(f"gpu engine: {exc}")
        idle = None
        try:
            idle = self._idle()
        except Exception as exc:  # a ctypes call must not take the loop down
            errors.append(f"idle: {exc}")
        on_battery = None
        battery_pct = None
        try:
            on_battery, battery_pct = self._power()
        except Exception as exc:
            errors.append(f"power: {exc}")
        foreign = []
        for pid, percent in utilization.items():
            if pid == os.getpid():
                continue
            foreign.append(ForeignProcess(pid=pid, name="", sm_pct=percent))
        return Sample(at=now, probe=self.name,
                      gpu_busy_pct=max(utilization.values()) if utilization else None,
                      foreign=tuple(foreign), idle_seconds=idle,
                      on_battery=on_battery, battery_pct=battery_pct,
                      attributed=attributed, errors=tuple(errors))

    # -- the two ctypes calls, isolated so everything else stays testable ----
    def _windows_idle_seconds(self) -> Optional[float]:
        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", ctypes.c_uint32), ("dwTime", ctypes.c_uint32)]

        info = LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(info)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return max(0.0, (ctypes.windll.kernel32.GetTickCount64() - info.dwTime) / 1000.0)

    def _windows_power(self) -> tuple:
        class SYSTEM_POWER_STATUS(ctypes.Structure):
            _fields_ = [("ACLineStatus", ctypes.c_ubyte),
                        ("BatteryFlag", ctypes.c_ubyte),
                        ("BatteryLifePercent", ctypes.c_ubyte),
                        ("Reserved1", ctypes.c_ubyte),
                        ("BatteryLifeTime", ctypes.c_uint32),
                        ("BatteryFullLifeTime", ctypes.c_uint32)]

        status = SYSTEM_POWER_STATUS()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
            return None, None
        if status.ACLineStatus == 255:
            return None, None      # unknown, e.g. a desktop with no battery
        on_battery = status.ACLineStatus == 0
        percent = status.BatteryLifePercent
        return on_battery, (None if percent == 255 else int(percent))


class MacGpuProbe(Probe):
    """macOS: IOAccelerator utilisation, HID idle time, battery state."""

    name = "macos"
    busy_trust_idle_s = 0.5

    def __init__(self, *, timeout: float = 5.0,
                 ioreg: str = "ioreg", pmset: str = "pmset",
                 loadavg: Optional[Callable[[], tuple]] = None) -> None:
        self.timeout = float(timeout)
        self.ioreg = ioreg
        self.pmset = pmset
        self._loadavg = loadavg or os.getloadavg
        self._available: Optional[bool] = None

    def available(self) -> bool:
        if self._available is None:
            self._available = platform.system() == "Darwin"
        return self._available

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        errors = []
        busy = None
        out, err = _run([self.ioreg, "-r", "-d", "1", "-w", "0",
                         "-c", "IOAccelerator"], timeout=self.timeout)
        if err:
            errors.append(f"ioreg: {err}")
        else:
            busy = parse_ioreg_utilization(out)
            if busy is None:
                # Not an error: a headless Mac, or no accelerator in the
                # registry. Say so rather than report 0% as "idle".
                errors.append("ioreg: no utilisation key")
        idle = None
        out, err = _run([self.ioreg, "-c", "IOHIDSystem", "-d", "1", "-w", "0"],
                        timeout=self.timeout)
        if err:
            errors.append(f"hid: {err}")
        else:
            idle = parse_hid_idle_seconds(out)
        on_battery = None
        battery_pct = None
        out, err = _run([self.pmset, "-g", "batt"], timeout=self.timeout)
        if err:
            errors.append(f"pmset: {err}")
        else:
            on_battery, battery_pct = parse_pmset(out)
        load = None
        try:
            load = self._loadavg()[0] / max(1, os.cpu_count() or 1)
        except (OSError, AttributeError):
            errors.append("loadavg: unavailable")
        return Sample(at=now, probe=self.name, gpu_busy_pct=busy,
                      cpu_load_per_core=load, idle_seconds=idle,
                      on_battery=on_battery, battery_pct=battery_pct,
                      attributed=attributed, errors=tuple(errors))


def platform_probe(system: Optional[str] = None) -> Optional[Probe]:
    """The probe for this OS, or ``None`` when the Linux probes apply."""
    name = system if system is not None else platform.system()
    if name == "Windows":
        return WindowsGpuProbe()
    if name == "Darwin":
        return MacGpuProbe()
    return None


def host_probe(*, prefer: str = "auto") -> Probe:
    """Build the probe set that matches this machine.

    ``auto`` prefers the platform's native GPU probe and always keeps a CPU
    signal where one exists: the CPU is where a game's other half shows up and
    where a container with no GPU tool still has something to say. An unknown
    name is a configuration error rather than a silent fallback.

    This lives here rather than in ``governor`` because the platform probes are
    built on the governor's ``Sample`` type: importing them from there would be
    a cycle, and a function-local import would only hide it.
    """
    if prefer not in {"auto", "cpu", "nvidia", "amd", "windows", "macos"}:
        raise GovernorError(
            "prefer must be 'auto', 'cpu', 'nvidia', 'amd', 'windows' or 'macos'")
    if prefer == "cpu":
        return CpuProbe()
    if prefer == "windows":
        return WindowsGpuProbe()
    if prefer == "macos":
        return MacGpuProbe()
    if prefer == "auto":
        native = platform_probe()
        if native is not None:
            return native
    candidates = []
    if prefer in {"auto", "nvidia"}:
        candidates.append(NvidiaProbe())
    if prefer in {"auto", "amd"}:
        candidates.append(AmdProbe())
    present = [probe for probe in candidates if probe.available()]
    cpu = CpuProbe()
    if not present:
        return cpu
    return CompositeProbe(present + [cpu])
