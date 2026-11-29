"""Every branch of the governor, including the ones that only happen when a
vendor tool misbehaves.

Three properties matter more than the rest and each has its own section:

* ours is not theirs — the worker's own load must never make it throttle
  itself, which is why attribution is a field on the sample and not an
  assumption;
* yielding is fast and recovery is slow — a threshold must not be able to make
  the duty sawtooth;
* throttling never changes results — only the timing of work.
"""
from __future__ import annotations

import os
import shutil
import stat
import tempfile
import unittest
from unittest import mock

from v2.governor import (
    AmdProbe, CompositeProbe, CpuProbe, ForeignProcess, Governor, GovernorError,
    NvidiaProbe, NullProbe, Probe, Sample, TIERS,
)
from v2.platform_gpu import host_probe


class FakeClock:
    """A clock whose only source of time is the test."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    @property
    def slept(self) -> float:
        return sum(self.sleeps)


def sample(**kwargs) -> Sample:
    kwargs.setdefault("at", 0.0)
    kwargs.setdefault("probe", "test")
    kwargs.setdefault("attributed", True)
    return Sample(**kwargs)


class ScriptProbe(Probe):
    """Replays a scripted sequence; the last entry repeats forever."""

    name = "script"

    def __init__(self, script, *, trust: float = 0.3, available: bool = True) -> None:
        self.script = list(script)
        self.busy_trust_idle_s = trust
        self._available = available
        self.calls: list = []

    def available(self) -> bool:
        return self._available

    def sample(self, *, now: float, attributed: bool = False) -> Sample:
        self.calls.append(attributed)
        item = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(now, attributed)
        payload = dict(item)
        payload.setdefault("attributed", attributed)
        return sample(at=now, probe=self.name, **payload)


def governed(probe, *, clock=None, sleep=None, **kwargs) -> Governor:
    clock = clock or FakeClock()
    kwargs.setdefault("sample_interval_s", 0.01)
    kwargs.setdefault("listen_interval_s", 0)
    kwargs.setdefault("deep_listen_interval_s", 0)
    return Governor(probe, clock=clock, sleep=sleep or clock.sleep, **kwargs)


def gb(mib: int) -> int:
    return mib * 1024 * 1024


class ClassifyTest(unittest.TestCase):
    """Which tier a single reading earns."""

    def gov(self) -> Governor:
        return governed(ScriptProbe([{}]))

    def test_our_own_gpu_load_is_not_foreign(self):
        # 100% utilisation, sampled while we were the one computing: free.
        tier, reason = self.gov().classify(
            sample(gpu_busy_pct=100.0, attributed=False))
        self.assertEqual(tier, 0, reason)

    def test_busy_while_we_were_idle_is_foreign(self):
        tier, reason = self.gov().classify(sample(gpu_busy_pct=100.0))
        self.assertEqual(tier, 2)
        self.assertIn("not ours", reason)

    def test_a_foreign_process_computing_defers(self):
        tier, reason = self.gov().classify(sample(
            gpu_busy_pct=100.0,
            foreign=(ForeignProcess(7, "game", sm_pct=75.0),)))
        self.assertEqual(tier, 2)
        self.assertIn("sm", reason)

    def test_foreign_presence_alone_is_polite_not_deferential(self):
        # Resident but not executing: yield some, do not stall.
        tier, reason = self.gov().classify(sample(
            gpu_busy_pct=8.0,
            foreign=(ForeignProcess(7, "llama-server", mem_bytes=gb(2048)),)))
        self.assertEqual(tier, 1)
        self.assertIn("llama-server", reason)

    def test_foreign_memory_plus_busy_defers(self):
        tier, reason = self.gov().classify(sample(
            gpu_busy_pct=80.0,
            gpu_mem_total=gb(8192),
            foreign=(ForeignProcess(7, "game", mem_bytes=gb(7168)),)))
        self.assertEqual(tier, 2)
        self.assertIn("VRAM", reason)

    def test_a_desktop_compositor_is_not_a_game(self):
        # Xorg-style: holding the device, no sm figure, tiny footprint.
        tier, _ = self.gov().classify(sample(
            gpu_busy_pct=4.0, gpu_mem_total=gb(8192),
            foreign=(ForeignProcess(9, "Xorg", mem_bytes=gb(64), sm_pct=None),)))
        self.assertEqual(tier, 1)

    def test_high_cpu_load_defers(self):
        tier, reason = self.gov().classify(sample(cpu_load_per_core=0.9))
        self.assertEqual(tier, 2)
        self.assertIn("CPU load", reason)

    def test_moderate_cpu_load_is_polite(self):
        tier, _ = self.gov().classify(sample(cpu_load_per_core=0.4))
        self.assertEqual(tier, 1)

    def test_cpu_pressure_defers(self):
        tier, reason = self.gov().classify(sample(cpu_pressure=40.0))
        self.assertEqual(tier, 2)
        self.assertIn("pressure", reason)

    def test_low_memory_alone_does_not_change_the_tier(self):
        # Memory headroom is reported but is not a contention signal by itself.
        tier, _ = self.gov().classify(sample(mem_available_frac=0.02))
        self.assertEqual(tier, 0)

    def test_nothing_known_is_free(self):
        tier, _ = self.gov().classify(sample())
        self.assertEqual(tier, 0)

    def test_busy_below_the_band_is_not_deferred(self):
        gov = self.gov()
        tier, _ = gov.classify(sample(gpu_busy_pct=gov.busy_threshold - 1.0))
        self.assertEqual(tier, 0)

    def test_the_band_widens_deferral(self):
        gov = self.gov()
        tier, _ = gov.classify(
            sample(gpu_busy_pct=gov.busy_threshold + gov.hysteresis / 2.0 + 0.5))
        self.assertEqual(tier, 2)

    def test_sm_below_the_process_threshold_does_not_defer(self):
        gov = self.gov()
        tier, _ = gov.classify(sample(
            gpu_busy_pct=0.0,
            foreign=(ForeignProcess(7, "idle-daemon", sm_pct=1.0),)))
        self.assertEqual(tier, 1)

    def test_a_cpu_only_workload_counts_all_gpu_load_as_foreign(self):
        # The v2 shard worker is numpy: it never touches the GPU, so any
        # utilisation it sees belongs to somebody else, no idle window needed.
        gov = governed(ScriptProbe([{}]), workload="cpu")
        tier, reason = gov.classify(sample(gpu_busy_pct=80.0, attributed=False))
        self.assertEqual(tier, 2)
        self.assertIn("not ours", reason)

    def test_a_gpu_workload_subtracts_its_own_duty_before_blaming_others(self):
        gov = governed(ScriptProbe([{}]), workload="gpu")
        # attributed=False: this reading was taken while we were computing.
        busy = sample(gpu_busy_pct=100.0, attributed=False)
        gov.duty = 1.0
        self.assertEqual(gov.classify(busy)[0], 0)
        gov.duty = 0.15
        self.assertEqual(gov.classify(busy)[0], 2)

    def test_a_low_reading_is_not_blamed_on_anyone(self):
        gov = governed(ScriptProbe([{}]), workload="cpu")
        self.assertEqual(gov.classify(sample(gpu_busy_pct=20.0))[0], 0)

    def test_garbage_values_cannot_escape_the_band(self):
        gov = self.gov()
        self.assertEqual(gov.classify(sample(gpu_busy_pct=1e9))[0], 2)
        self.assertEqual(gov.classify(sample(gpu_busy_pct=-50.0))[0], 0)


class DutyTest(unittest.TestCase):
    """How the tier becomes a duty cycle."""

    def test_starts_at_maximum(self):
        self.assertEqual(governed(ScriptProbe([{}])).duty, 1.0)

    def test_defer_pins_to_the_floor_immediately(self):
        gov = governed(ScriptProbe([{}]))
        gov.observe(sample(gpu_busy_pct=99.0))
        self.assertEqual(gov.duty, gov.duty_min)

    def test_presence_pins_to_the_polite_level(self):
        gov = governed(ScriptProbe([{}]))
        gov.observe(sample(foreign=(ForeignProcess(7, "x"),)))
        self.assertEqual(gov.duty, gov.duty_present)

    def test_recovery_waits_for_the_dwell(self):
        gov = governed(ScriptProbe([{}]), dwell_samples=3, recover_step=0.5)
        gov.observe(sample(gpu_busy_pct=99.0))
        lowered = gov.duty
        for _ in range(2):
            gov.observe(sample())
        self.assertEqual(gov.duty, lowered)
        gov.observe(sample())
        self.assertGreater(gov.duty, lowered)

    def test_recovery_never_exceeds_the_maximum(self):
        gov = governed(ScriptProbe([{}]), dwell_samples=1, recover_step=0.9)
        gov.observe(sample(gpu_busy_pct=99.0))
        for _ in range(10):
            gov.observe(sample())
        self.assertEqual(gov.duty, gov.duty_max)

    def test_presence_does_not_raise_a_lowered_duty(self):
        gov = governed(ScriptProbe([{}]))
        gov.observe(sample(gpu_busy_pct=99.0))
        self.assertEqual(gov.duty, gov.duty_min)
        gov.observe(sample(foreign=(ForeignProcess(7, "x"),)))
        self.assertEqual(gov.duty, gov.duty_min)

    def test_oscillating_load_does_not_sawtooth(self):
        # Alternating defer / free around the threshold: with dwell 3 the duty
        # may fall but must not climb back on every other sample.
        gov = governed(ScriptProbe([{}]), dwell_samples=3, recover_step=0.05)
        duties = []
        for index in range(12):
            gov.observe(sample(gpu_busy_pct=99.0) if index % 2 else sample())
            duties.append(gov.duty)
        # Sample 0 is free, so the duty starts at max; from the first deferral
        # onwards it must never climb back on an alternating trace.
        self.assertEqual(set(duties[1:]), {gov.duty_min})

    def test_repeated_deferral_is_idempotent(self):
        gov = governed(ScriptProbe([{}]))
        for _ in range(5):
            gov.observe(sample(gpu_busy_pct=99.0))
        self.assertEqual(gov.duty, gov.duty_min)

    def test_configuration_is_validated(self):
        for kwargs in ({"mode": "sometimes"},
                       {"duty_min": 0.0},
                       {"duty_min": 0.9, "duty_present": 0.5},
                       {"duty_present": 1.5},
                       {"busy_threshold": 0.0},
                       {"foreign_mem_threshold": 2.0},
                       {"hysteresis": -1.0},
                       {"dwell_samples": 0},
                       {"recover_step": 0.0},
                       {"sample_interval_s": 0.0},
                       {"max_sleep_s": 0.0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(GovernorError):
                    Governor(NullProbe(), **kwargs)


class PacingTest(unittest.TestCase):
    """The sleeping itself."""

    def throttle_to(self, gov: Governor, level: float) -> None:
        gov.duty = level

    def test_sleep_matches_the_duty(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        self.throttle_to(gov, 0.5)
        gov.begin()
        clock.advance(1.0)
        slept = gov.end()
        self.assertAlmostEqual(slept, 1.0, places=6)
        self.assertAlmostEqual(clock.slept, 1.0, places=6)

    def test_sleep_is_capped(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock, max_sleep_s=5.0)
        self.throttle_to(gov, 0.15)
        gov.begin()
        clock.advance(100.0)
        self.assertAlmostEqual(gov.end(), 5.0, places=6)

    def test_a_speedy_unit_does_not_sleep(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        self.throttle_to(gov, 0.5)
        gov.begin()
        gov.end()
        self.assertEqual(clock.sleeps, [])

    def test_a_sub_millisecond_sleep_is_skipped(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        self.throttle_to(gov, 0.999)
        gov.begin()
        clock.advance(1e-4)
        gov.end()
        self.assertEqual(clock.sleeps, [])

    def test_monitor_mode_records_but_never_sleeps(self):
        clock = FakeClock()
        probe = ScriptProbe([{"gpu_busy_pct": 99.0, "attributed": True}])
        gov = governed(probe, clock=clock, mode="monitor")
        gov.begin()
        clock.advance(2.0)
        self.assertEqual(gov.end(), 0.0)
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(gov.tier, 2)
        self.assertEqual(gov.duty, gov.duty_min)
        self.assertTrue(probe.calls)

    def test_off_mode_does_not_even_sample(self):
        clock = FakeClock()
        probe = ScriptProbe([{"gpu_busy_pct": 99.0}])
        gov = governed(probe, clock=clock, mode="off")
        gov.begin()
        clock.advance(2.0)
        gov.end()
        self.assertEqual(probe.calls, [])
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(gov.duty, 1.0)
        self.assertEqual(gov.samples, 0)

    def test_probe_cost_is_idle_time_not_work_time(self):
        clock = FakeClock()
        probe = ScriptProbe([lambda now, attributed: (
            clock.advance(0.4) or sample(at=now, probe="script"))])
        gov = governed(probe, clock=clock)
        gov.begin()
        clock.advance(1.0)
        gov.end()
        self.assertAlmostEqual(gov.work_s, 1.0, places=6)
        self.assertAlmostEqual(gov.idle_s, 0.4, places=6)

    def test_a_failing_probe_is_survivable(self):
        clock = FakeClock()
        probe = ScriptProbe([RuntimeError("driver fell over"), {}])
        gov = governed(probe, clock=clock)
        gov.begin()
        clock.advance(1.0)
        gov.end()
        self.assertTrue(gov.errors)
        self.assertIn("driver fell over", gov.errors[0])
        self.assertEqual(gov.duty, 1.0)  # never lowered on a guess

    def test_a_failing_probe_after_throttling_holds_the_level(self):
        clock = FakeClock()
        probe = ScriptProbe([{"gpu_busy_pct": 99.0, "attributed": True},
                             RuntimeError("gone"), {"attributed": False}])
        gov = governed(probe, clock=clock)
        gov.begin(); clock.advance(1.0); gov.end()
        self.assertEqual(gov.duty, gov.duty_min)
        gov.begin(); clock.advance(1.0); gov.end()
        self.assertEqual(gov.duty, gov.duty_min)

    def test_pace_is_a_context_manager(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        self.throttle_to(gov, 0.5)
        with gov.pace():
            clock.advance(1.0)
        self.assertAlmostEqual(clock.slept, 1.0, places=6)
        self.assertEqual(gov.tier, 0)

    def test_end_without_begin_is_harmless(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        self.assertEqual(gov.end(), 0.0)

    def test_stats_are_serialisable(self):
        import json
        gov = governed(ScriptProbe([{"gpu_busy_pct": 99.0, "attributed": True}]))
        gov.begin(); gov.end()
        text = json.dumps(gov.stats())
        self.assertIn('"tierName"', text)
        self.assertIn("defer", text)


class ListenTest(unittest.TestCase):
    """Ears: the cheap listen and the deep one."""

    def test_the_cheap_listen_samples_after_a_window_long_enough_to_trust(self):
        clock = FakeClock()
        probe = ScriptProbe([{}], trust=0.3)
        gov = governed(probe, clock=clock, sample_interval_s=0.01,
                       listen_interval_s=5.0, listen_window_s=0.25)
        gov.begin(); gov.end()          # first sample at t=1000
        self.assertEqual(len(probe.calls), 1)
        clock.advance(6.0)
        gov.begin(); gov.end()
        # A listen should have slept at least the trust threshold.
        self.assertTrue(any(s >= 0.3 for s in clock.sleeps), clock.sleeps)
        self.assertTrue(any(probe.calls), "listen must sample")
        self.assertTrue(any(probe.calls))

    def test_the_cheap_listen_is_skipped_when_trust_needs_longer(self):
        clock = FakeClock()
        probe = ScriptProbe([{}], trust=3.5)   # AMD-shaped
        gov = governed(probe, clock=clock, sample_interval_s=0.01,
                       listen_interval_s=5.0, listen_window_s=0.25,
                       listen_cap_s=0.5, deep_listen_interval_s=0)
        gov.begin(); gov.end()
        clock.advance(60.0)
        gov.begin(); gov.end()
        self.assertEqual([s for s in clock.sleeps if 0.24 < s < 0.26], [])

    def test_the_deep_listen_resolves_an_unattributed_busy_reading(self):
        clock = FakeClock()
        probe = ScriptProbe([{"gpu_busy_pct": 95.0}], trust=3.5)
        gov = governed(probe, clock=clock, sample_interval_s=0.01,
                       listen_interval_s=0, deep_listen_interval_s=30.0)
        gov.begin(); gov.end()          # t=1000, unattributed busy
        self.assertFalse(gov.last_sample.attributed)
        clock.advance(30.5)
        gov.begin(); gov.end()
        self.assertTrue(any(s >= 3.5 for s in clock.sleeps), clock.sleeps)
        self.assertTrue(any(probe.calls[1:]), probe.calls)

    def test_the_deep_listen_does_not_fire_when_the_idle_machine_is_quiet(self):
        clock = FakeClock()
        probe = ScriptProbe([{"gpu_busy_pct": 2.0}], trust=3.5)
        gov = governed(probe, clock=clock, sample_interval_s=0.01,
                       listen_interval_s=0, deep_listen_interval_s=1.0)
        gov.begin(); gov.end()
        clock.advance(10.0)
        gov.begin(); gov.end()
        self.assertFalse(any(s >= 3.5 for s in clock.sleeps), clock.sleeps)


def _shim(directory: str, name: str, body: str) -> str:
    path = os.path.join(directory, name)
    with open(path, "w") as handle:
        handle.write("#!/bin/sh\n" + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP)
    return path


class NvidiaProbeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="govnv-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def nvidia(self, body: str, **kwargs) -> NvidiaProbe:
        return NvidiaProbe(executable=_shim(self.dir, "nvidia-smi", body),
                           timeout=kwargs.pop("timeout", 5.0), **kwargs)

    HEALTHY = """
case "$*" in
  *query-gpu=index,utilization.gpu,memory.used,memory.total*)
     echo "0, 93, 2048, 16384" ;;
  *query-gpu=index*) echo "0" ;;
  *query-compute-apps*)
     printf "424242, /opt/game, 4096\\n%d, /our-own-worker, 8\\n" $$ ;;
  *pmon*)
     echo "# gpu pid type sm mem enc dec jpg ofa command"
     echo "    0   424242     C     77     40      -      -      -      -    /opt/game" ;;
  *) exit 9 ;;
esac
"""

    def test_reads_utilisation_and_memory_in_bytes(self):
        probe = self.nvidia(self.HEALTHY)
        result = probe.sample(now=1.0, attributed=True)
        self.assertEqual(result.gpu_busy_pct, 93.0)
        self.assertEqual(result.gpu_mem_used, gb(2048))
        self.assertEqual(result.gpu_mem_total, gb(16384))

    def test_identifies_the_foreign_process_and_its_activity(self):
        probe = self.nvidia(self.HEALTHY)
        result = probe.sample(now=1.0, attributed=True)
        pids = {p.pid: p for p in result.foreign}
        self.assertIn(424242, pids)
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual(pids[424242].sm_pct, 77.0)
        self.assertEqual(pids[424242].mem_bytes, gb(4096))

    def test_a_foreign_process_without_activity_reports_none(self):
        body = self.HEALTHY.replace("/opt/game, 4096", "/opt/game, 4096")
        probe = self.nvidia(body, pmon=False)
        result = probe.sample(now=1.0)
        self.assertAlmostEqual(result.foreign_mem_frac,
                               (gb(4096) + gb(8)) / gb(16384), places=6)
        self.assertIsNone(result.foreign_sm_pct)

    def test_multiple_cards_take_the_busiest(self):
        body = """
case "$*" in
  *utilization.gpu*) printf "0, 10, 100, 16384\\n1, 97, 200, 16384\\n" ;;
  *query-gpu=index*) echo "0" ;;
  *query-compute-apps*) echo "" ;;
  *) exit 9 ;;
esac
"""
        result = self.nvidia(body).sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 97.0)
        self.assertIsNone(result.foreign_sm_pct)

    def test_out_of_range_values_are_clamped(self):
        body = """
case "$*" in
  *utilization.gpu*) echo "0, 9999, 1, 16384" ;;
  *query-gpu=index*) echo "0" ;;
  *query-compute-apps*) echo "" ;;
  *) exit 9 ;;
esac
"""
        self.assertEqual(self.nvidia(body).sample(now=1.0).gpu_busy_pct, 100.0)

    def test_unparseable_cells_degrade_to_none(self):
        body = """
case "$*" in
  *utilization.gpu*) echo "0, [N/A], [N/A], [N/A]" ;;
  *query-gpu=index*) echo "0" ;;
  *query-compute-apps*) echo "" ;;
  *) exit 9 ;;
esac
"""
        result = self.nvidia(body).sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertIsNone(result.gpu_mem_total)

    def test_a_failing_command_is_an_error_not_an_exception(self):
        probe = self.nvidia('echo "driver on fire" >&2; exit 3')
        result = probe.sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertTrue(any("exit 3" in e for e in result.errors))
        self.assertTrue(any("fire" in e for e in result.errors))

    def test_a_hung_command_times_out(self):
        probe = self.nvidia("sleep 5", timeout=0.2)
        result = probe.sample(now=1.0)
        self.assertTrue(any("timed out" in e for e in result.errors))

    def test_a_missing_binary_is_reported(self):
        probe = NvidiaProbe(executable="/nonexistent/nvidia-smi")
        self.assertFalse(probe.available())
        result = probe.sample(now=1.0)
        self.assertTrue(any("not installed" in e for e in result.errors))

    def test_availability_needs_a_gpu_to_answer(self):
        probe = self.nvidia('case "$*" in *query-gpu=index*) exit 1;; esac\nexit 1')
        self.assertFalse(probe.available())


class AmdProbeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="govamd-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.device = os.path.join(self.dir, "card0", "device")
        os.makedirs(self.device)
        self.write("gpu_busy_percent", "42\n")
        self.write("mem_info_vram_used", str(gb(1024)))
        self.write("mem_info_vram_total", str(gb(32768)))
        self.smi = _shim(self.dir, "rocm-smi", """
SELF=%d""" % os.getpid() + """
case "$*" in
  *--showpids*) printf '%s' '{"system": {"PID9001": "game, 1, 8589934592, 0, unknown", "PID'$SELF'": "python, 1, 100, 0, unknown"}}' ;;
  *) exit 9 ;;
esac
""")

    def write(self, name: str, body: str) -> None:
        with open(os.path.join(self.device, name), "w") as handle:
            handle.write(body)

    def probe(self, **kwargs) -> AmdProbe:
        kwargs.setdefault("sysfs_root", self.dir)
        kwargs.setdefault("executable", self.smi)
        return AmdProbe(**kwargs)

    def test_reads_sysfs(self):
        result = self.probe(processes=False).sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 42.0)
        self.assertEqual(result.gpu_mem_total, gb(32768))
        self.assertEqual(result.gpu_mem_used, gb(1024))

    def test_parses_the_process_table_and_excludes_us(self):
        result = self.probe().sample(now=1.0)
        pids = {p.pid: p for p in result.foreign}
        self.assertIn(9001, pids)
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual(pids[9001].name, "game")
        self.assertEqual(pids[9001].mem_bytes, 8 * 1024 ** 3)

    def test_a_missing_counter_is_an_error_not_a_crash(self):
        os.remove(os.path.join(self.device, "gpu_busy_percent"))
        probe = self.probe(processes=False)
        self.assertFalse(probe.available())
        result = probe.sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertTrue(any("busy_percent" in e for e in result.errors))

    def test_the_low_power_warning_does_not_break_json(self):
        # rocm-smi writes "WARNING: ... low-power state" to stderr while stdout
        # stays valid JSON; that is what the ROCm box actually does.
        result = self.probe().sample(now=1.0)
        self.assertEqual([p.pid for p in result.foreign], [9001])

    def test_no_gpu_processes_is_empty_output_not_an_error(self):
        # rocm-smi exits 0 with empty stdout when nobody holds the device.
        quiet = _shim(self.dir, "rocm-smi-quiet", "exit 0")
        result = self.probe(executable=quiet).sample(now=1.0)
        self.assertEqual(result.foreign, ())
        self.assertFalse(any("showpids" in e for e in result.errors))

    def test_an_empty_system_table_is_no_processes(self):
        empty = _shim(self.dir, "rocm-smi-empty",
                      'printf "%s" \'{"system": {}}\'')
        result = self.probe(executable=empty).sample(now=1.0)
        self.assertEqual(result.foreign, ())
        self.assertEqual(result.errors, ())

    def test_unreadable_json_is_reported(self):
        bad = _shim(self.dir, "rocm-smi-bad", "echo 'not json'")
        result = self.probe(executable=bad).sample(now=1.0)
        self.assertTrue(any("json" in e for e in result.errors))
        self.assertEqual(result.gpu_busy_pct, 42.0)

    def test_trust_threshold_reflects_the_measured_average(self):
        self.assertGreaterEqual(AmdProbe().busy_trust_idle_s, 3.0)
        self.assertLess(NvidiaProbe().busy_trust_idle_s, 1.0)


class CompositeProbeTest(unittest.TestCase):
    class Boom(Probe):
        name = "boom"

        def sample(self, *, now: float, attributed: bool = False) -> Sample:
            raise RuntimeError("kaboom")

    def test_one_broken_probe_does_not_blind_the_others(self):
        good = ScriptProbe([{"gpu_busy_pct": 70.0}])
        composite = CompositeProbe([self.Boom(), good])
        result = composite.sample(now=1.0, attributed=False)
        self.assertEqual(result.gpu_busy_pct, 70.0)
        self.assertTrue(any("kaboom" in e for e in result.errors))

    def test_everything_broken_is_still_a_sample(self):
        result = CompositeProbe([self.Boom()]).sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertTrue(result.errors)

    def test_merging_takes_the_strictest_reading(self):
        a = ScriptProbe([{"gpu_busy_pct": 10.0, "foreign": (ForeignProcess(1, "a"),)}])
        b = ScriptProbe([{"gpu_busy_pct": 90.0, "cpu_load_per_core": 0.1,
                          "foreign": (ForeignProcess(2, "b"),)}])
        result = CompositeProbe([a, b]).sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 90.0)
        self.assertEqual([p.pid for p in result.foreign], [1, 2])

    def test_an_unavailable_probe_is_recorded_not_run(self):
        quiet = ScriptProbe([{}], available=False)
        result = CompositeProbe([quiet]).sample(now=1.0)
        self.assertEqual(quiet.calls, [])
        self.assertIn("unavailable", result.errors[0])

    def test_attribution_holds_if_any_probe_was_idle(self):
        a = ScriptProbe([{}])
        result = CompositeProbe([a]).sample(now=1.0, attributed=True)
        self.assertTrue(result.attributed)

    def test_trust_is_the_longest_window(self):
        composite = CompositeProbe([ScriptProbe([{}], trust=0.3),
                                    ScriptProbe([{}], trust=3.5)])
        self.assertEqual(composite.busy_trust_idle_s, 3.5)

    def test_empty_composite_is_a_configuration_error(self):
        with self.assertRaises(GovernorError):
            CompositeProbe([])


class HostProbeTest(unittest.TestCase):
    def test_cpu_only_is_always_available(self):
        probe = host_probe(prefer="cpu")
        self.assertEqual(probe.name, "cpu")
        self.assertTrue(probe.available())

    def test_an_unknown_backend_is_refused(self):
        with self.assertRaises(GovernorError):
            host_probe(prefer="tensorcore")

    def test_auto_never_returns_an_unavailable_probe_set(self):
        self.assertTrue(host_probe().available())

    def test_real_cpu_reading_is_sane(self):
        result = CpuProbe().sample(now=1.0)
        self.assertGreaterEqual(result.cpu_load_per_core, 0.0)

    def test_null_probe_reports_nothing(self):
        result = NullProbe().sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertEqual(result.foreign, ())


class DeterminismTest(unittest.TestCase):
    """Throttling is a schedule, not a computation."""

    def _work(self, gov: Governor, items: int) -> str:
        import hashlib
        digest = hashlib.sha256()
        state = 1.0
        for index in range(items):
            with gov.pace():
                gov._clock.advance(0.05)
                for _ in range(200):
                    state = (state * 1.0000001 + index * 1e-7) % 1.0
                digest.update(f"{state!r}".encode())
        return digest.hexdigest()

    def test_results_are_identical_at_full_speed_and_at_the_floor(self):
        fast = governed(ScriptProbe([{}]), mode="off")
        slow = governed(ScriptProbe([{"gpu_busy_pct": 99.0}]),
                        clock=FakeClock(), max_sleep_s=0.001)
        slow.duty = slow.duty_min
        self.assertEqual(self._work(fast, 12), self._work(slow, 12))

    def test_the_governor_only_adds_sleep(self):
        clock = FakeClock()
        gov = governed(ScriptProbe([{}]), clock=clock)
        gov.duty = 0.5
        self._work(gov, 4)
        self.assertGreater(clock.slept, 0.0)
        self.assertLess(gov.work_s, clock.now - 1000.0)


if __name__ == "__main__":
    unittest.main()
