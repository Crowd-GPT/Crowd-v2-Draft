"""macOS and Windows probes, tested from a Linux box.

There is no Mac or Windows host here, so the parsers are pinned against output
captured from real machines (the AGX sample is from an `ioreg` dump attached to
an upstream issue) and the probe plumbing is exercised with shim binaries and a
fake PDH engine. That proves what can be proved off-platform: the strings parse,
the argv is right, failures are reported rather than guessed, and the policy
reacts to the two new signals.

What it cannot prove is that `ioreg` or `pdh.dll` behaves the way the
documentation says; `test_platform_gpu` therefore never claims a real Windows or
macOS reading, only the contract around it.
"""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import unittest
from unittest import mock

from v2.governor import ForeignProcess, Governor, GovernorError, NullProbe, Sample
from v2.platform_gpu import (
    MacGpuProbe, PDH_GPU_ENGINE_PATH, WindowsGpuProbe, host_probe,
    parse_hid_idle_seconds, parse_ioreg_utilization, parse_pdh_engine_instance,
    parse_pmset, platform_probe, sum_pdh_engine_items,
)

# Real output from https://github.com/exelban/stats/issues/1094 (M1 Pro), cut to
# the lines the parser reads.
AGX_IOREG = '''
+-o AGXAcceleratorG13X  <class AGXAcceleratorG13X, id 0x10000087c>
    "IONameMatched" = "gpu,t6000"
      "PerformanceStatistics" = {"TiledSceneBytes"=1572864,"AllocatorUtilization %"=0,"Tiler Utilization %"=2,"Renderer Utilization %"=2,"SplitSceneCount"=0,"Device Utilization %"=2,"In use system memory"=340983808}
'''

AMD_IOREG = '''
+-o AMDRadeonX6000_AmdAccelerator  <class AMDRadeonX6000_AmdAccelerator>
      "PerformanceStatistics" = {"Device Utilization %"=87,"Renderer Utilization %"=64,"Tiler Utilization %"=0}
+-o IntelAccelerator  <class IntelAccelerator>
      "PerformanceStatistics" = {"Device Utilization %"=13}
'''

PMSET_BATTERY = """Now drawing from 'Battery Power'
 -InternalBattery-0 (id=4653155)\t42%; discharging; 3:11 remaining present: true
"""

PMSET_AC = """Now drawing from 'AC Power'
 -InternalBattery-0 (id=4653155)\t100%; charged; 0:00 remaining present: true
"""

PMSET_DESKTOP = "Now drawing from 'AC Power'\n"


class IoregTest(unittest.TestCase):
    def test_reads_an_apple_silicon_accelerator(self):
        self.assertEqual(parse_ioreg_utilization(AGX_IOREG), 2.0)

    def test_takes_the_busiest_accelerator(self):
        self.assertEqual(parse_ioreg_utilization(AMD_IOREG), 87.0)

    def test_accepts_the_alternate_key_some_drivers_use(self):
        text = '"PerformanceStatistics" = {"GPU Activity(%)"=55}'
        self.assertEqual(parse_ioreg_utilization(text), 55.0)

    def test_no_key_is_unknown_not_zero(self):
        # A driver that does not expose utilisation must not be reported as idle:
        # the policy would then run flat out on a busy machine.
        self.assertIsNone(parse_ioreg_utilization('"PerformanceStatistics" = {}'))

    def test_values_are_clamped(self):
        self.assertEqual(parse_ioreg_utilization('"Device Utilization %"=180'), 100.0)


class HidTest(unittest.TestCase):
    def test_converts_nanoseconds_to_seconds(self):
        text = '    "HIDIdleTime" = 45000000000\n'
        self.assertEqual(parse_hid_idle_seconds(text), 45.0)

    def test_missing_value_is_none(self):
        self.assertIsNone(parse_hid_idle_seconds("nothing here"))


class PmsetTest(unittest.TestCase):
    def test_battery_with_a_percentage(self):
        self.assertEqual(parse_pmset(PMSET_BATTERY), (True, 42))

    def test_ac_power_with_a_percentage(self):
        self.assertEqual(parse_pmset(PMSET_AC), (False, 100))

    def test_a_desktop_on_ac_has_no_percentage(self):
        self.assertEqual(parse_pmset(PMSET_DESKTOP), (False, None))

    def test_empty_output_is_not_a_battery(self):
        self.assertEqual(parse_pmset(""), (False, None))


class PdhInstanceTest(unittest.TestCase):
    def test_parses_the_documented_instance_shape(self):
        self.assertEqual(parse_pdh_engine_instance("pid_1234_engtype_3D_0"),
                         (1234, "3D"))
        self.assertEqual(parse_pdh_engine_instance("pid_99_engtype_Compute_1"),
                         (99, "Compute"))

    def test_rejects_names_without_a_pid(self):
        for name in ("", "gpu", "pid__engtype_3D_0", "pid_12_engtype__0",
                     "pid_12_3D_0", "pid_12_engtype_3D"):
            with self.subTest(name=name):
                self.assertIsNone(parse_pdh_engine_instance(name))

    def test_the_counter_path_is_the_documented_one(self):
        self.assertEqual(PDH_GPU_ENGINE_PATH, "\\GPU Engine(*)\\Utilization Percentage")


class SumPdhTest(unittest.TestCase):
    def test_sums_every_engine_a_process_uses(self):
        items = [("pid_10_engtype_3D_0", 30.0),
                 ("pid_10_engtype_Compute_0", 20.0),
                 ("pid_11_engtype_3D_0", 5.0)]
        self.assertEqual(sum_pdh_engine_items(items), {10: 50.0, 11: 5.0})

    def test_drops_bad_names_negative_and_non_numeric_values(self):
        items = [("gpu", 50.0), ("pid_10_engtype_3D_0", -1.0),
                 ("pid_11_engtype_3D_0", "n/a"), ("pid_12_engtype_3D_0", 7.0)]
        self.assertEqual(sum_pdh_engine_items(items), {12: 7.0})

    def test_clamps_a_process_that_over_subscribes_the_gpu(self):
        items = [("pid_10_engtype_3D_0", 90.0),
                 ("pid_10_engtype_Copy_0", 40.0)]
        self.assertEqual(sum_pdh_engine_items(items), {10: 100.0})

    def test_empty_input_is_empty_not_an_error(self):
        self.assertEqual(sum_pdh_engine_items([]), {})


def _shim(directory: str, name: str, text: str, *, log: str = "") -> str:
    """A program that records its argv and prints ``text``."""
    path = os.path.join(directory, name)
    with open(path, "w") as handle:
        handle.write(f"#!{sys.executable}\n")
        handle.write("import sys\n")
        if log:
            handle.write(f"open({log!r}, 'a').write(' '.join(sys.argv[1:]) + '\\n')\n")
        handle.write(f"sys.stdout.write({text!r})\n")
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC | stat.S_IXGRP)
    return path


class MacProbeTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gpmac-")
        self.addCleanup(__import__("shutil").rmtree, self.dir, True)
        self.log = os.path.join(self.dir, "calls.log")

    def probe(self, *, ioreg_text: str = AGX_IOREG, pmset_text: str = PMSET_BATTERY,
              **kwargs) -> MacGpuProbe:
        return MacGpuProbe(
            ioreg=_shim(self.dir, "ioreg", ioreg_text, log=self.log),
            pmset=_shim(self.dir, "pmset", pmset_text, log=self.log),
            **kwargs)

    def test_reads_utilisation_idle_and_power(self):
        probe = self.probe(loadavg=lambda: (1.5, 1.0, 0.5))
        with mock.patch("v2.platform_gpu.platform.system", return_value="Darwin"):
            self.assertTrue(probe.available())
            result = probe.sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 2.0)
        self.assertIsNone(result.idle_seconds)       # shim prints no HIDIdleTime
        self.assertTrue(result.on_battery)
        self.assertEqual(result.battery_pct, 42)
        self.assertAlmostEqual(result.cpu_load_per_core, 1.5 / (os.cpu_count() or 1))

    def test_asks_ioreg_for_the_accelerator_class(self):
        with mock.patch("v2.platform_gpu.platform.system", return_value="Darwin"):
            self.probe().sample(now=1.0)
        calls = open(self.log).read()
        self.assertIn("-r -d 1 -w 0 -c IOAccelerator", calls)
        self.assertIn("-c IOHIDSystem", calls)
        self.assertIn("-g batt", calls)

    def test_a_driver_without_utilisation_is_reported_not_assumed(self):
        probe = self.probe(ioreg_text='"PerformanceStatistics" = {}')
        with mock.patch("v2.platform_gpu.platform.system", return_value="Darwin"):
            result = probe.sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertTrue(any("utilisation" in e for e in result.errors))

    def test_on_a_non_mac_this_probe_declines(self):
        with mock.patch("v2.platform_gpu.platform.system", return_value="Linux"):
            self.assertFalse(MacGpuProbe().available())

    def test_a_missing_binary_is_an_error_not_a_crash(self):
        probe = MacGpuProbe(ioreg="/nonexistent/ioreg", pmset="/nonexistent/pmset",
                            loadavg=lambda: (0.0, 0.0, 0.0))
        with mock.patch("v2.platform_gpu.platform.system", return_value="Darwin"):
            result = probe.sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertGreaterEqual(len(result.errors), 2)


class FakeEngine:
    def __init__(self, items, error="") -> None:
        self.items = items
        self.error = error

    def read(self):
        return dict(self.items), self.error


class WindowsProbeTest(unittest.TestCase):
    def test_declines_off_windows(self):
        probe = WindowsGpuProbe()
        if os.name == "nt":                      # pragma: no cover - host dependent
            self.skipTest("this is a Windows host")
        self.assertFalse(probe.available())
        result = probe.sample(now=1.0)
        self.assertEqual(result.errors, ("not a Windows host",))

    def test_reads_per_process_engine_utilisation(self):
        probe = WindowsGpuProbe(idle=lambda: 3.5, power=lambda: (True, 55))
        probe._engine = FakeEngine({4242: 70.0, os.getpid(): 30.0})
        with mock.patch("v2.platform_gpu.os.name", "nt"):
            result = probe.sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 70.0)
        self.assertEqual([p.pid for p in result.foreign], [4242])
        self.assertEqual(result.foreign[0].sm_pct, 70.0)
        self.assertEqual(result.idle_seconds, 3.5)
        self.assertTrue(result.on_battery)
        self.assertEqual(result.battery_pct, 55)

    def test_the_first_collection_primes_the_rate_counter(self):
        # A rate counter has no previous reading, so the first sample must say
        # nothing rather than say zero; the policy would act on a lie.
        probe = WindowsGpuProbe(idle=lambda: 9.0, power=lambda: (False, None))
        probe._engine = FakeEngine({}, "primed")
        with mock.patch("v2.platform_gpu.os.name", "nt"):
            result = probe.sample(now=1.0)
        self.assertIsNone(result.gpu_busy_pct)
        self.assertEqual(result.errors, ())

    def test_a_failing_counter_is_reported(self):
        probe = WindowsGpuProbe(idle=lambda: 9.0, power=lambda: (False, None))
        probe._engine = FakeEngine({}, "PdhCollectQueryData: status 0x...")
        with mock.patch("v2.platform_gpu.os.name", "nt"):
            result = probe.sample(now=1.0)
        self.assertIn("PdhCollectQueryData", result.errors[0])

    def test_idle_and_power_failures_do_not_lose_the_gpu_reading(self):
        def boom():
            raise OSError("no power api")
        probe = WindowsGpuProbe(idle=boom, power=boom)
        probe._engine = FakeEngine({7: 40.0})
        with mock.patch("v2.platform_gpu.os.name", "nt"):
            result = probe.sample(now=1.0)
        self.assertEqual(result.gpu_busy_pct, 40.0)
        self.assertIsNone(result.idle_seconds)
        self.assertIsNone(result.on_battery)
        self.assertEqual(len(result.errors), 2)


class SelectionTest(unittest.TestCase):
    def test_platform_probe_picks_by_name(self):
        self.assertEqual(platform_probe("Windows").name, "windows")
        self.assertEqual(platform_probe("Darwin").name, "macos")
        self.assertIsNone(platform_probe("Linux"))
        self.assertIsNone(platform_probe("FreeBSD"))

    def test_host_probe_can_be_forced(self):
        self.assertEqual(host_probe(prefer="macos").name, "macos")
        self.assertEqual(host_probe(prefer="windows").name, "windows")
        self.assertEqual(host_probe(prefer="cpu").name, "cpu")

    def test_an_unknown_preference_is_refused(self):
        with self.assertRaises(GovernorError):
            host_probe(prefer="tensorcore")


def sample(**kwargs) -> Sample:
    kwargs.setdefault("at", 0.0)
    kwargs.setdefault("probe", "test")
    kwargs.setdefault("attributed", True)
    return Sample(**kwargs)


class PolicyTest(unittest.TestCase):
    """The two signals only a desktop has: a person, and a battery."""

    def gov(self, **kwargs) -> Governor:
        return Governor(NullProbe(), **kwargs)

    def test_a_person_at_the_keyboard_is_a_reason_to_be_polite(self):
        tier, reason = self.gov().classify(sample(idle_seconds=2.0))
        self.assertEqual(tier, 1)
        self.assertIn("user active", reason)

    def test_a_person_plus_any_load_defers(self):
        tier, _ = self.gov().classify(
            sample(idle_seconds=1.0, foreign=(ForeignProcess(1, "x"),)))
        self.assertEqual(tier, 2)

    def test_an_idle_person_changes_nothing(self):
        self.assertEqual(self.gov().classify(sample(idle_seconds=600.0))[0], 0)

    def test_unknown_idleness_changes_nothing(self):
        self.assertEqual(self.gov().classify(sample(idle_seconds=None))[0], 0)

    def test_the_floor_can_be_switched_off(self):
        self.assertEqual(self.gov(active_idle_s=0).classify(
            sample(idle_seconds=1.0))[0], 0)

    def test_a_battery_is_a_reason_to_be_polite(self):
        tier, reason = self.gov().classify(sample(on_battery=True))
        self.assertEqual(tier, 1)
        self.assertIn("battery", reason)

    def test_battery_respect_can_be_switched_off(self):
        self.assertEqual(self.gov(respect_battery=False).classify(
            sample(on_battery=True))[0], 0)

    def test_battery_never_upgrades_a_deferral(self):
        tier, reason = self.gov().classify(
            sample(on_battery=True, gpu_busy_pct=99.0))
        self.assertEqual(tier, 2)
        self.assertIn("battery", reason)

    def test_a_negative_active_window_is_refused(self):
        with self.assertRaises(GovernorError):
            Governor(NullProbe(), active_idle_s=-1.0)


if __name__ == "__main__":
    unittest.main()
