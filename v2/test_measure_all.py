"""The measurement runner: registry integrity, honest failures, generated output.

The value of a bench is that it cannot be skipped silently. These tests pin the
two ways that could happen: a new `bench_*.py` that nobody registered (so it is
never measured), and a bench that fails or hangs while the report still reads as
complete.
"""
from __future__ import annotations

import json
import platform
import sys
import tempfile
import unittest
from pathlib import Path

from v2 import __file__ as v2_file
from v2 import measure_all as M

HERE = Path(v2_file).parent


def run(module: str, exit_code: int, stdout: str = "", stderr: str = "",
        timed_out: bool = False) -> dict:
    return {"module": module, "argv": [], "seconds": 1.5, "exit": exit_code,
            "stdout": stdout, "stderr": stderr, "timed_out": timed_out,
            "ok": exit_code == 0 and not timed_out}


class RegistryTest(unittest.TestCase):
    def test_every_benchmark_file_is_registered(self):
        on_disk = {f"v2.{path.stem}" for path in HERE.glob("bench_*.py")}
        self.assertTrue(on_disk, "no bench_*.py found; the glob is wrong")
        self.assertEqual(on_disk - set(M.BENCHES), set())

    def test_the_registry_names_real_files(self):
        self.assertEqual(set(M.BENCHES) - {f"v2.{p.stem}" for p in HERE.glob("bench_*.py")},
                         set())

    def test_no_benchmark_is_listed_twice(self):
        self.assertEqual(len(M.BENCHES), len(set(M.BENCHES)))


class HostTest(unittest.TestCase):
    def test_host_info_records_what_a_reproduction_needs(self):
        info = M.host_info()
        for key in ("platform", "machine", "cpu_count", "python", "numpy",
                    "implementation", "executable"):
            self.assertIn(key, info)
        self.assertEqual(info["python"], platform.python_version())
        self.assertEqual(info["machine"], platform.machine())


class ExecuteTest(unittest.TestCase):
    def test_a_clean_command_is_ok(self):
        result = M.execute([sys.executable, "-c", "print('hello')"])
        self.assertEqual(result["exit"], 0)
        self.assertIn("hello", result["stdout"])
        self.assertFalse(result["timed_out"])
        self.assertGreaterEqual(result["seconds"], 0.0)

    def test_a_failing_command_is_recorded_not_raised(self):
        result = M.execute([sys.executable, "-c", "import sys; sys.exit(3)"])
        self.assertEqual(result["exit"], 3)

    def test_tracebacks_survive_in_stderr(self):
        result = M.execute([sys.executable, "-c", "raise SystemExit('nope')"])
        self.assertIn("nope", result["stderr"])

    def test_a_hanging_command_becomes_a_timeout(self):
        result = M.execute([sys.executable, "-c", "import time; time.sleep(5)"],
                           timeout=0.3)
        self.assertTrue(result["timed_out"])
        self.assertIsNone(result["exit"])
        self.assertLess(result["seconds"], 5.0)

    def test_an_unimportable_benchmark_is_not_ok(self):
        result = M.run_bench("v2.bench_no_such_thing")
        self.assertFalse(result["ok"])
        self.assertNotEqual(result["exit"], 0)


class MarkdownTest(unittest.TestCase):
    def _report(self, *runs: dict) -> dict:
        return {"schema": M.SCHEMA, "host": M.host_info(), "benches": list(runs)}

    def test_a_complete_run_reads_as_complete(self):
        text = M.render_markdown(self._report(run("v2.bench_merge", 0, "speedup 61x\n"),
                                             run("v2.bench_pipeline", 0, "total\n")))
        self.assertIn("v2.bench_merge", text)
        self.assertIn("speedup 61x", text)
        self.assertIn("2 of 2 benches completed.", text)
        self.assertNotIn("Not measured", text)

    def test_a_failed_or_hung_bench_is_named_not_hidden(self):
        text = M.render_markdown(self._report(run("v2.bench_merge", 0, "ok\n"),
                                             run("v2.bench_master_drift", 1, "", "boom\n"),
                                             run("v2.bench_pipeline", None, "", "",
                                                 timed_out=True)))
        self.assertIn("1 of 3 benches completed.", text)
        self.assertIn("Not measured: `v2.bench_master_drift`, `v2.bench_pipeline`", text)
        self.assertIn("exit 1", text)
        self.assertIn("timeout", text)
        self.assertIn("boom", text)

    def test_benchmark_output_cannot_close_its_own_fence(self):
        text = M.render_markdown(self._report(run("v2.bench_merge", 0, "```\ninside\n")))
        self.assertIn("````", text)

    def test_the_host_is_part_of_the_result(self):
        text = M.render_markdown(self._report(run("v2.bench_merge", 0, "x\n")))
        self.assertIn(platform.machine(), text)
        self.assertIn(platform.python_version(), text)


class MainTest(unittest.TestCase):
    def test_an_unregistered_module_is_a_usage_error(self):
        with self.assertRaises(SystemExit) as caught:
            M.main(["--only", "v2.bench_nope"])
        self.assertEqual(caught.exception.code, 2)

    def test_one_bench_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            code = M.main(["--only", "v2.bench_store_verify",
                           "--json", str(out / "m.json"),
                           "--markdown", str(out / "M.md")])
            self.assertEqual(code, 0)
            report = json.loads((out / "m.json").read_text())
            self.assertEqual(report["schema"], M.SCHEMA)
            self.assertEqual([b["module"] for b in report["benches"]],
                             ["v2.bench_store_verify"])
            self.assertTrue(report["benches"][0]["ok"])
            self.assertIn("STORE_VERIFY_DONE", report["benches"][0]["stdout"])
            self.assertIn("v2.bench_store_verify", (out / "M.md").read_text())


if __name__ == "__main__":
    unittest.main()
