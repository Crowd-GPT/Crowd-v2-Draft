"""The startup service, validated without rebooting anything.

Four artifacts, four parsers, three quoting hazards and one launch test. The
tests here never call a real ``systemctl``, ``launchctl`` or ``schtasks``: the
host is an injected ``RecordingRunner`` and the home directory is temporary, so
the suite runs identically on a laptop, a container and the ROCm box.
"""
from __future__ import annotations

import configparser
import contextlib
import io
import os
import plistlib
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
import xml.etree.ElementTree as ET
from unittest import mock

from v2.autostart import (
    AutostartError, AutostartSpec, LaunchAgentBackend, RecordingRunner, Result,
    SubprocessRunner, SystemdUserBackend, WindowsTaskBackend, XdgAutostartBackend,
    backend_for, default_data_dir, default_spec, main, verify_launch,
)

TASK_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="autostart-")
        self.addCleanup(lambda: subprocess.run(
            ["rm", "-rf", self.tmp], check=False))
        self.home = os.path.join(self.tmp, "home")
        self.workdir = os.path.join(self.tmp, "work dir")   # a space, on purpose
        os.makedirs(self.home)
        os.makedirs(self.workdir)

    def spec(self, **kwargs) -> AutostartSpec:
        program = kwargs.pop("program", (sys.executable, "-m", "v2.service"))
        env = kwargs.pop("env", {"PORT": "5007", "HOST": "127.0.0.1"})
        return AutostartSpec(program=program, workdir=self.workdir, env=env,
                             **kwargs)

    def path(self, backend) -> str:
        return backend.artifact_path()


class SpecTest(Base):
    def test_a_valid_spec_validates_to_itself(self):
        spec = self.spec()
        self.assertIs(spec.validate(), spec)

    def test_a_relative_interpreter_is_refused(self):
        # A service starts with an empty PATH; "python3" is not a command there.
        with self.assertRaises(AutostartError) as caught:
            self.spec(program=("python3", "-m", "v2.service")).validate()
        self.assertIn("absolute", str(caught.exception))

    def test_a_missing_interpreter_is_refused(self):
        with self.assertRaises(AutostartError):
            self.spec(program=("/nope/python", "-m", "x")).validate()

    def test_a_missing_or_relative_workdir_is_refused(self):
        with self.assertRaises(AutostartError):
            AutostartSpec(program=(sys.executable,), workdir="/nope").validate()
        with self.assertRaises(AutostartError):
            AutostartSpec(program=(sys.executable,), workdir="relative").validate()

    def test_names_that_could_escape_the_directory_are_refused(self):
        for name in ("../evil", "a/b", "A-upper", "", "-leading", "x" * 80):
            with self.subTest(name=name):
                with self.assertRaises(AutostartError):
                    AutostartSpec(program=(sys.executable,), workdir=self.workdir,
                                  name=name).validate()

    def test_a_newline_in_an_environment_value_would_inject_a_directive(self):
        for value in ("a\nExecStart=/bin/sh", "a\rExecStart=/bin/sh"):
            with self.subTest(value=value):
                with self.assertRaises(AutostartError) as caught:
                    self.spec(env={"PORT": value}).validate()
                self.assertIn("newline", str(caught.exception))

    def test_an_invalid_environment_name_is_refused(self):
        for key in ("1PORT", "PO RT", "PORT=", ""):
            with self.subTest(key=key):
                with self.assertRaises(AutostartError):
                    self.spec(env={key: "1"}).validate()

    def test_an_empty_program_is_refused(self):
        with self.assertRaises(AutostartError):
            self.spec(program=()).validate()

    def test_a_negative_restart_delay_is_refused(self):
        with self.assertRaises(AutostartError):
            self.spec(restart_delay_s=-1).validate()


class SystemdTest(Base):
    def backend(self, **kwargs) -> SystemdUserBackend:
        runner = kwargs.pop("runner", RecordingRunner())
        return SystemdUserBackend(self.spec(**kwargs), home=self.home,
                                  runner=runner)

    def test_the_unit_has_the_three_sections_and_installs_into_default_target(self):
        text = self.backend().render()
        for section in ("[Unit]", "[Service]", "[Install]"):
            self.assertIn(section, text)
        self.assertIn("WantedBy=default.target", text)
        self.assertIn("Type=simple", text)

    def test_exec_start_is_absolute_and_quoted(self):
        text = self.backend(program=(sys.executable, "-m", "v2.service")).render()
        self.assertIn(f'ExecStart="{sys.executable}" "-m" "v2.service"', text)
        # Not quoted: systemd takes the rest of a path directive literally, and
        # a quote there makes the path invalid.
        self.assertIn(f"\nWorkingDirectory={self.workdir}\n", text)
        self.assertNotIn(f'WorkingDirectory="{self.workdir}"', text)

    def test_a_percent_in_a_path_is_doubled_because_systemd_reads_specifiers(self):
        workdir = os.path.join(self.tmp, "100% done")
        os.makedirs(workdir)
        backend = SystemdUserBackend(
            AutostartSpec(program=(sys.executable, "-m", "v2.service"),
                          workdir=workdir), home=self.home)
        self.assertIn("\nWorkingDirectory=" + workdir.replace("%", "%%") + "\n",
                      backend.render())

    def test_a_dollar_in_an_argument_is_doubled_because_systemd_expands_it(self):
        backend = self.backend(program=(sys.executable, "-c", "print('$HOME')"))
        self.assertIn('"print(\'$$HOME\')"', backend.render())

    def test_environment_is_sorted_and_quoted(self):
        text = self.backend(env={"B": "2", "A": "1"}).render()
        self.assertIn('Environment="A=1" "B=2"', text)

    def test_restart_policy_follows_the_spec(self):
        self.assertIn("Restart=on-failure", self.backend().render())
        self.assertIn("Restart=no", self.backend(restart=False).render())

    def test_hardening_is_present(self):
        text = self.backend().render()
        for directive in ("NoNewPrivileges=yes", "RestrictSUIDSGID=yes",
                          "UMask=0077"):
            self.assertIn(directive, text)

    def test_install_writes_the_unit_and_enables_it(self):
        runner = RecordingRunner()
        backend = self.backend(runner=runner)
        report = backend.install()
        self.assertTrue(report["written"])
        self.assertTrue(os.path.exists(backend.artifact_path()))
        mode = stat.S_IMODE(os.stat(backend.artifact_path()).st_mode)
        self.assertEqual(mode, 0o644)
        lines = runner.command_lines
        self.assertTrue(any("daemon-reload" in line for line in lines))
        self.assertTrue(any("enable crowdgpt-v2.service" in line for line in lines))
        self.assertFalse(any("restart" in line for line in lines))

    def test_starting_now_is_a_separate_decision(self):
        runner = RecordingRunner()
        self.backend(runner=runner).install(start=True)
        self.assertTrue(any("restart" in line for line in runner.command_lines))

    def test_install_is_idempotent(self):
        backend = self.backend()
        self.assertTrue(backend.install()["written"])
        self.assertFalse(backend.install()["written"])

    def test_different_content_needs_force(self):
        backend = self.backend()
        backend.install()
        other = self.backend(env={"PORT": "6000"})
        with self.assertRaises(AutostartError) as caught:
            other.install()
        self.assertIn("--force", str(caught.exception))
        self.assertTrue(other.install(force=True)["written"])

    def test_dry_run_writes_nothing_and_runs_nothing(self):
        runner = RecordingRunner()
        backend = self.backend(runner=runner)
        report = backend.install(dry_run=True)
        self.assertFalse(os.path.exists(backend.artifact_path()))
        self.assertEqual(runner.calls, [])
        self.assertTrue(report["dryRun"])

    def test_uninstall_disables_then_removes(self):
        runner = RecordingRunner()
        backend = self.backend(runner=runner)
        backend.install()
        report = backend.uninstall()
        self.assertTrue(report["removed"])
        self.assertFalse(os.path.exists(backend.artifact_path()))
        self.assertTrue(any("disable --now" in line
                            for line in runner.command_lines))
        self.assertFalse(backend.uninstall()["removed"])

    def test_status_reports_enabled_and_active(self):
        runner = RecordingRunner({
            "systemctl --user is-enabled crowdgpt-v2.service":
                Result(("systemctl",), 0, "enabled\n"),
            "systemctl --user is-active crowdgpt-v2.service":
                Result(("systemctl",), 0, "active\n"),
        })
        backend = self.backend(runner=runner)
        backend.install()
        report = backend.status()
        self.assertTrue(report["installed"])
        self.assertEqual(report["enabled"], "enabled")
        self.assertEqual(report["active"], "active")

    def test_a_missing_session_bus_is_a_warning_not_a_broken_install(self):
        runner = RecordingRunner(default=Result(
            ("systemctl",), 1,
            err="Failed to connect to bus: No such file or directory"))
        backend = self.backend(runner=runner)
        report = backend.install()
        self.assertTrue(report["ok"])
        self.assertTrue(report["warnings"])
        self.assertFalse(report["errors"])
        status = backend.status()
        self.assertFalse(status["supervisorAvailable"])
        self.assertIn("bus", status["warning"])

    def test_systemd_analyze_accepts_the_rendered_unit(self):
        analyzer = __import__("shutil").which("systemd-analyze")
        if not analyzer:
            self.skipTest("systemd-analyze is not installed here")
        backend = self.backend()
        path = os.path.join(self.tmp, "probe.service")
        with open(path, "w") as handle:
            handle.write(backend.render())
        proc = subprocess.run([analyzer, "verify", path],
                              capture_output=True, text=True, timeout=60)
        output = proc.stdout + proc.stderr
        self.assertNotIn("fatal error", output)
        self.assertNotIn("bad unit file setting", output)
        self.assertNotIn("not absolute", output)

    def test_status_before_install_runs_no_commands(self):
        runner = RecordingRunner()
        report = self.backend(runner=runner).status()
        self.assertFalse(report["installed"])
        self.assertEqual(runner.calls, [])


class XdgTest(Base):
    def backend(self) -> XdgAutostartBackend:
        return XdgAutostartBackend(self.spec(), home=self.home)

    def test_the_entry_parses_and_is_an_application(self):
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(self.backend().render())
        entry = parser["Desktop Entry"]
        self.assertEqual(entry["Type"], "Application")
        self.assertEqual(entry["Terminal"], "false")
        self.assertEqual(entry["Path"], self.workdir)

    def test_environment_travels_through_env_one(self):
        entry = configparser.ConfigParser(interpolation=None)
        entry.read_string(self.backend().render())
        self.assertIn("PORT=5007", entry["Desktop Entry"]["Exec"])
        self.assertIn('"/usr/bin/env"', entry["Desktop Entry"]["Exec"])

    def test_the_desktop_field_code_is_escaped_in_exec_only(self):
        workdir = os.path.join(self.tmp, "50% off")
        os.makedirs(workdir)
        backend = XdgAutostartBackend(
            AutostartSpec(program=(sys.executable, "-c", "print('50%')"),
                          workdir=workdir), home=self.home)
        text = backend.render()
        self.assertIn("50%%", text)          # Exec: %% is a literal percent
        self.assertIn(f"Path={workdir}", text)  # Path: no field codes

    def test_there_is_no_invented_key_that_nothing_reads(self):
        self.assertNotIn("X-CrowdGPT", self.backend().render())

    def test_status_says_it_has_no_supervisor(self):
        backend = self.backend()
        backend.install()
        report = backend.status()
        self.assertTrue(report["installed"])
        self.assertFalse(report["supervisorAvailable"])
        self.assertIn("no supervisor", report["warning"])


class LaunchdTest(Base):
    def backend(self, **kwargs) -> LaunchAgentBackend:
        return LaunchAgentBackend(self.spec(**kwargs), home=self.home)

    def parsed(self, **kwargs) -> dict:
        return plistlib.loads(self.backend(**kwargs).render().encode("utf-8"))

    def test_the_plist_parses_and_points_at_the_interpreter(self):
        payload = self.parsed()
        self.assertEqual(payload["Label"], "ai.crowdgpt.v2")
        self.assertEqual(payload["ProgramArguments"][0], sys.executable)
        self.assertTrue(payload["RunAtLoad"])

    def test_keep_alive_restarts_on_crash_but_not_after_a_clean_exit(self):
        self.assertEqual(self.parsed()["KeepAlive"], {"SuccessfulExit": False})
        self.assertFalse(self.parsed(restart=False)["KeepAlive"])

    def test_logs_go_somewhere_a_mac_user_can_read(self):
        payload = self.parsed()
        self.assertTrue(payload["StandardOutPath"].startswith(
            os.path.join(self.home, "Library", "Logs")))
        self.assertIn("ThrottleInterval", payload)
        self.assertEqual(payload["ProcessType"], "Background")

    def test_environment_is_a_dictionary_not_a_string(self):
        self.assertEqual(self.parsed()["EnvironmentVariables"]["PORT"], "5007")

    def test_markup_in_a_value_survives_the_plist_round_trip(self):
        payload = plistlib.loads(self.backend(
            env={"TAG": "<b>&amp;\"quoted\""}).render().encode())
        self.assertEqual(payload["EnvironmentVariables"]["TAG"],
                         "<b>&amp;\"quoted\"")

    def test_install_bootstraps_the_gui_domain_then_enables(self):
        runner = RecordingRunner()
        backend = LaunchAgentBackend(self.spec(), home=self.home, runner=runner)
        backend.install()
        lines = runner.command_lines
        self.assertTrue(any("bootstrap gui/" in line for line in lines))
        self.assertTrue(any("enable gui/" in line for line in lines))
        backend.install(start=True, force=True)
        self.assertTrue(any("kickstart" in line
                            for line in runner.command_lines))

    def test_uninstall_boots_out(self):
        runner = RecordingRunner()
        backend = LaunchAgentBackend(self.spec(), home=self.home, runner=runner)
        backend.install()
        backend.uninstall()
        self.assertTrue(any("bootout" in line for line in runner.command_lines))

    def test_the_label_does_not_carry_the_unit_name(self):
        # macOS labels are reverse-DNS; reusing the systemd name would be sloppy
        # but is not fatal, so this pins the choice rather than leaving it drift.
        self.assertNotEqual(self.backend().label, self.spec().name)


class WindowsTest(Base):
    def backend(self, **kwargs) -> WindowsTaskBackend:
        return WindowsTaskBackend(self.spec(**kwargs), home=self.home)

    def root(self, **kwargs) -> ET.Element:
        text = self.backend(**kwargs).render()
        return ET.fromstring(text.split("\n", 1)[1])

    def find(self, path: str, **kwargs):
        node = self.root(**kwargs)
        for part in path.split("/"):
            node = node.find(f"{{{TASK_NS}}}{part}")
            if node is None:
                return None
        return node

    def test_the_task_xml_parses_in_the_default_namespace(self):
        text = self.backend().render()
        self.assertNotIn("ns0:", text)
        self.assertIn(f'xmlns="{TASK_NS}"', text)
        self.assertEqual(self.root().tag, f"{{{TASK_NS}}}Task")

    def test_it_triggers_at_logon_with_least_privilege(self):
        self.assertEqual(self.find("Triggers/LogonTrigger/Enabled").text, "true")
        self.assertEqual(self.find("Principals/Principal/RunLevel").text,
                         "LeastPrivilege")
        self.assertEqual(self.find("Principals/Principal/LogonType").text,
                         "InteractiveToken")

    def test_it_is_never_killed_and_never_double_started(self):
        self.assertEqual(self.find("Settings/ExecutionTimeLimit").text, "PT0S")
        self.assertEqual(self.find("Settings/MultipleInstancesPolicy").text,
                         "IgnoreNew")

    def test_a_laptop_still_runs_it_on_battery(self):
        self.assertEqual(self.find("Settings/DisallowStartIfOnBatteries").text,
                         "false")
        self.assertEqual(self.find("Settings/StopIfGoingOnBatteries").text,
                         "false")

    def test_restart_on_failure_follows_the_spec(self):
        self.assertIsNotNone(self.find("Settings/RestartOnFailure"))
        self.assertIsNone(self.find("Settings/RestartOnFailure",
                                    restart=False))

    def test_the_action_carries_an_absolute_command_and_its_arguments(self):
        self.assertEqual(self.find("Actions/Exec/Command").text, sys.executable)
        self.assertEqual(self.find("Actions/Exec/Arguments").text, "-m v2.service")
        self.assertEqual(self.find("Actions/Exec/WorkingDirectory").text,
                         self.workdir)

    def test_the_file_is_written_as_utf16_for_schtasks(self):
        backend = self.backend()
        backend.install()
        with open(backend.artifact_path(), "rb") as handle:
            raw = handle.read()
        self.assertTrue(raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"))

    def test_install_and_delete_use_the_task_name(self):
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        backend.install()
        self.assertEqual(runner.calls[0][:5],
                         ("schtasks", "/Create", "/TN", "CrowdGPT v2", "/XML"))
        self.assertNotIn("/F", runner.calls[0])
        backend.uninstall()
        self.assertEqual(runner.calls[-1],
                         ("schtasks", "/Delete", "/TN", "CrowdGPT v2", "/F"))

    def test_force_overwrites(self):
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        backend.install(force=True)
        self.assertIn("/F", runner.calls[0])

    def test_start_runs_it_now(self):
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        backend.install(start=True)
        self.assertEqual(runner.calls[-1], ("schtasks", "/Run", "/TN",
                                            "CrowdGPT v2"))


class BackendForTest(Base):
    def test_auto_picks_xdg_without_a_session_bus(self):
        env = {k: v for k, v in os.environ.items()
               if k not in {"XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"}}
        with mock.patch.dict(os.environ, env, clear=True):
            backend = backend_for(self.spec(), system="Linux", home=self.home)
        self.assertEqual(backend.name, "xdg")

    def test_auto_picks_systemd_with_a_session_bus(self):
        with mock.patch.dict(os.environ, {"XDG_RUNTIME_DIR": "/run/user/1000"}):
            backend = backend_for(self.spec(), system="Linux", home=self.home)
        self.assertEqual(backend.name, "systemd")

    def test_each_platform_has_its_own_backend(self):
        self.assertEqual(backend_for(self.spec(), system="Darwin",
                                     home=self.home).name, "launchd")
        self.assertEqual(backend_for(self.spec(), system="Windows",
                                     home=self.home).name, "schtasks")

    def test_a_backend_from_another_platform_is_refused(self):
        with self.assertRaises(AutostartError):
            backend_for(self.spec(), prefer="launchd", system="Linux",
                        home=self.home)

    def test_an_unknown_platform_is_refused(self):
        with self.assertRaises(AutostartError):
            backend_for(self.spec(), system="Plan9", home=self.home)


class VerifyLaunchTest(Base):
    """The no-reboot analogue: run the unit's command and watch it."""

    def test_a_command_that_exits_early_is_reported_not_raised(self):
        spec = AutostartSpec(
            program=(sys.executable, "-c", "raise SystemExit(3)"),
            workdir=self.workdir)
        report = verify_launch(spec, timeout=5.0)
        self.assertFalse(report["healthy"])
        self.assertIn("exited early", report["detail"])
        self.assertEqual(report["exitCode"], 3)

    def test_a_long_running_command_is_healthy_and_then_stopped(self):
        spec = AutostartSpec(
            program=(sys.executable, "-c",
                     "import time; time.sleep(30)"),
            workdir=self.workdir)
        report = verify_launch(spec, timeout=3.0)
        self.assertTrue(report["healthy"], report)
        self.assertIsNotNone(report["exitCode"])
        self.assertLess(report["seconds"], 15.0)

    def script(self, name: str, body: str) -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "w") as handle:
            handle.write(body)
        return path

    def test_the_child_sees_the_unit_environment_and_a_new_session(self):
        code = self.script("env_probe.py", textwrap.dedent("""
            import json, os
            print(json.dumps({"port": os.getenv("PORT"),
                              "session": os.getsid(0),
                              "mine": os.getsid(os.getppid())}))
        """))
        spec = AutostartSpec(program=(sys.executable, code),
                             workdir=self.workdir, env={"PORT": "6123"})
        report = verify_launch(spec, timeout=5.0)
        payload = __import__("json").loads(report["stdout"].strip().splitlines()[-1])
        self.assertEqual(payload["port"], "6123")
        self.assertNotEqual(payload["session"], payload["mine"])

    def test_a_healthy_endpoint_is_recognised(self):
        import socket
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        code = self.script("health_server.py", textwrap.dedent(f"""
            import http.server, json
            class H(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    body = json.dumps({{"ok": True}}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                def log_message(self, *args):
                    pass
            http.server.HTTPServer(("127.0.0.1", {port}), H).serve_forever()
        """))
        spec = AutostartSpec(program=(sys.executable, code),
                             workdir=self.workdir)
        report = verify_launch(spec, health_url=f"http://127.0.0.1:{port}/health",
                               timeout=10.0)
        self.assertTrue(report["healthy"], report)
        self.assertIn('"ok"', report["detail"].replace(" ", "")
                      .replace("'", '"'))

    def test_a_wrong_endpoint_fails_with_a_reason(self):
        spec = AutostartSpec(program=(sys.executable, "-c",
                                      "import time; time.sleep(30)"),
                             workdir=self.workdir)
        report = verify_launch(spec, health_url="http://127.0.0.1:1/health",
                               timeout=1.5)
        self.assertFalse(report["healthy"])
        self.assertIn("no healthy answer", report["detail"])


class CliTest(Base):
    def isolated(self) -> dict:
        return {"XDG_CONFIG_HOME": os.path.join(self.home, "cfg"),
                "XDG_DATA_HOME": os.path.join(self.home, "data")}

    def call(self, argv: list) -> tuple:
        """Run the CLI with its output captured, so the suite stays quiet."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main(argv)
        return code, buffer.getvalue()

    def test_render_prints_only_the_artifact_and_changes_nothing(self):
        with mock.patch.dict(os.environ, self.isolated()):
            code, output = self.call(["render", "--backend", "xdg"])
        self.assertEqual(code, 0)
        self.assertTrue(output.startswith("[Desktop Entry]"), output[:60])
        self.assertNotIn("backend:", output)
        self.assertFalse(os.path.exists(os.path.join(self.home, "cfg")))

    def test_status_without_an_install_exits_nonzero(self):
        with mock.patch.dict(os.environ, self.isolated()):
            code, output = self.call(["status", "--backend", "xdg"])
        self.assertEqual(code, 1)
        self.assertIn("installed: False", output)

    def test_dry_run_install_writes_nothing(self):
        with mock.patch.dict(os.environ, self.isolated()):
            code, _ = self.call(["install", "--backend", "xdg", "--dry-run"])
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(os.path.join(self.home, "cfg")))

    def test_a_backend_from_another_platform_is_a_usage_error(self):
        code, _ = self.call(["install", "--backend", "launchd"])
        self.assertEqual(code, 2)

    def test_the_default_spec_binds_loopback_and_sets_the_port(self):
        spec = default_spec(port=6123, host="127.0.0.1",
                            data_dir=os.path.join(self.home, "data"))
        self.assertEqual(spec.env["PORT"], "6123")
        self.assertEqual(spec.env["HOST"], "127.0.0.1")
        self.assertEqual(spec.program[1:], ("-m", "v2.service"))
        self.assertTrue(os.path.isdir(spec.workdir))

    def test_a_startup_service_does_not_use_an_in_memory_database(self):
        data = os.path.join(self.home, "data")
        spec = default_spec(data_dir=data)
        self.assertEqual(spec.env["CROWDGPT_V2_DB"],
                         os.path.join(data, "v2.sqlite"))
        self.assertTrue(os.path.isdir(data))

    def test_the_data_directory_follows_each_platform(self):
        base = os.path.join(self.tmp, "u")
        self.assertTrue(default_data_dir(home=base, system="Darwin")
                        .startswith(os.path.join(base, "Library")))
        self.assertIn(".local", default_data_dir(home=base, system="Linux"))
        with mock.patch.dict(os.environ, {"LOCALAPPDATA":
                                          os.path.join(base, "Local")}):
            self.assertTrue(default_data_dir(home=base, system="Windows")
                            .startswith(os.path.join(base, "Local")))


class RunnerTest(unittest.TestCase):
    def test_a_missing_binary_is_a_result_not_an_exception(self):
        result = SubprocessRunner().run(["/nonexistent/tool"])
        self.assertEqual(result.rc, 127)
        self.assertFalse(result.ok)

    def test_a_timeout_is_a_result(self):
        result = SubprocessRunner().run(
            [sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.2)
        self.assertEqual(result.rc, 124)
        self.assertIn("timed out", result.err)


if __name__ == "__main__":
    unittest.main()
