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
import re
import shutil
import socket
import threading
import stat
import subprocess
import sys
import tempfile
import textwrap
import unittest
import xml.etree.ElementTree as ET
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

from v2.autostart import (
    RESTART_EXIT_CODE, SUPERVISE_DEFAULT_RESTARTS, AutostartError, AutostartSpec,
    LaunchAgentBackend, RecordingRunner, Result, SubprocessRunner,
    SystemdUserBackend, WindowsTaskBackend, XdgAutostartBackend, backend_for,
    default_data_dir, default_spec, main, supervise, windows_restart_interval,
    verify_launch,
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
        # Pin the XDG roots too. A developer or CI shell that exports either one
        # would otherwise let one test write a real unit where the next test
        # looks, and the suite would pass or fail depending on the terminal it
        # was started from.
        saved = {name: os.environ.get(name)
                 for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME")}
        os.environ["XDG_CONFIG_HOME"] = os.path.join(self.tmp, "config")
        os.environ["XDG_DATA_HOME"] = os.path.join(self.tmp, "data")

        def restore() -> None:
            for name, value in saved.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value

        self.addCleanup(restore)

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

    def test_a_restarting_task_runs_the_monitor_not_the_service(self):
        # RestartOnFailure only covers a task that fails to start, so a crashed
        # child has to be restarted by something inside the task.
        self.assertEqual(self.find("Actions/Exec/Command").text, sys.executable)
        arguments = self.find("Actions/Exec/Arguments").text
        self.assertIn("-m v2.autostart supervise", arguments)
        self.assertIn("--log", arguments)
        self.assertTrue(arguments.rstrip().endswith("-m v2.service"), arguments)
        self.assertEqual(self.find("Actions/Exec/WorkingDirectory").text,
                         self.workdir)

    def test_without_restart_the_task_runs_the_service_directly(self):
        spec = self.spec(restart=False)
        backend = WindowsTaskBackend(spec, home=self.home, runner=RecordingRunner())
        rendered = backend.render()
        self.assertIn("<Arguments>-m v2.service</Arguments>", rendered)
        self.assertNotIn("supervise", rendered)

    def test_encode_reproduces_what_install_writes(self):
        # render redirects these bytes to a file, so they must match the disk
        # artifact exactly: BOM, encoding and declaration have to agree or
        # schtasks rejects the file.
        backend = self.backend()
        backend.install()
        with open(backend.artifact_path(), "rb") as handle:
            on_disk = handle.read()
        self.assertEqual(backend.encode(backend.render()), on_disk)
        self.assertTrue(on_disk.startswith(b"\xff\xfe") or
                        on_disk.startswith(b"\xfe\xff"))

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
                         ("schtasks", "/Create", "/TN", "crowdgpt-v2", "/XML"))
        self.assertNotIn("/F", runner.calls[0])
        backend.uninstall()
        self.assertEqual(runner.calls[-1],
                         ("schtasks", "/Delete", "/TN", "crowdgpt-v2", "/F"))

    def test_uninstall_stops_the_running_task_before_removing_it(self):
        # /Delete unregisters without stopping, which left a live worker behind
        # while the systemd and launchd uninstalls both stop it.
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        backend.install()
        backend.uninstall()
        self.assertEqual(runner.calls[-2], ("schtasks", "/End", "/TN",
                                            "crowdgpt-v2"))
        self.assertEqual([c[1] for c in runner.calls[-2:]], ["/End", "/Delete"])

    def test_a_task_that_was_not_running_is_still_uninstalled(self):
        runner = RecordingRunner(
            default=Result((), 0, ""),
            answers={"schtasks /End /TN crowdgpt-v2": Result(
                (), 1, "", 'ERROR: The task "crowdgpt-v2" is not currently '
                          'running.')},
        )
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        backend.install()
        report = backend.uninstall()
        self.assertTrue(report["ok"], report["errors"])
        self.assertTrue(any("nothing to stop" in w for w in report["warnings"]))
        self.assertFalse(os.path.exists(backend.artifact_path()))

    def test_the_task_name_comes_from_the_spec(self):
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(name="crowdgpt-alpha"),
                                     home=self.home, runner=runner)
        backend.install()
        self.assertIn("crowdgpt-alpha", runner.calls[0])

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
                                            "crowdgpt-v2"))


class BackendForTest(Base):
    def test_rendering_for_another_platform_is_allowed(self):
        # Validating the Mac and Windows templates on a Linux box is the only
        # way to check them without owning those machines; render writes and
        # runs nothing, so it may look at any backend.
        schtasks = backend_for(self.spec(), prefer="schtasks",
                               system="Linux", home=self.home, strict=False)
        self.assertIsInstance(schtasks, WindowsTaskBackend)
        launchd = backend_for(self.spec(), prefer="launchd",
                              system="Linux", home=self.home, strict=False)
        self.assertIsInstance(launchd, LaunchAgentBackend)

    def test_installing_another_platforms_backend_is_still_refused(self):
        with self.assertRaises(AutostartError):
            backend_for(self.spec(), prefer="schtasks", system="Linux")

    def test_render_from_the_cli_crosses_platforms(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = main(["render", "--backend", "schtasks"])
        self.assertEqual(code, 0)
        self.assertIn("<Task", out.getvalue())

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
        # Spell both XDG cases out instead of inheriting whatever the shell has.
        with mock.patch.dict(os.environ, {"XDG_DATA_HOME": ""}):
            self.assertIn(".local", default_data_dir(home=base, system="Linux"))
        with mock.patch.dict(os.environ,
                             {"XDG_DATA_HOME": os.path.join(base, "xdg")}):
            self.assertTrue(default_data_dir(home=base, system="Linux")
                            .startswith(os.path.join(base, "xdg")))
        with mock.patch.dict(os.environ, {"LOCALAPPDATA":
                                          os.path.join(base, "Local")}):
            self.assertTrue(default_data_dir(home=base, system="Windows")
                            .startswith(os.path.join(base, "Local")))


class UserManagerTest(Base):
    """A systemd *user* manager is not the system manager, and says so."""

    def test_the_unit_promises_no_ordering_the_user_manager_cannot_keep(self):
        # /usr/lib/systemd/user/ ships default.target and the graphical-session
        # targets; network-online.target exists only in the system manager, so
        # a Wants= on it is a journal warning and nothing more.
        text = SystemdUserBackend(self.spec(), home=self.home,
                                  runner=RecordingRunner()).render()
        self.assertNotIn("network-online.target", text)
        self.assertNotIn("Wants=", text)

    @mock.patch("v2.autostart._login_name", return_value="alice")
    def test_status_asks_whether_the_user_will_linger(self, _patched):
        backend = SystemdUserBackend(self.spec(), home=self.home,
                                     runner=RecordingRunner())
        commands = backend.status_commands()
        self.assertEqual(len(commands), 3)
        self.assertEqual(commands[2], ["loginctl", "show-user", "alice",
                                       "--property=Linger", "--value"])

    @mock.patch("v2.autostart._login_name", return_value="alice")
    def test_status_says_whether_a_login_is_enough_to_start_it(self, _patched):
        for answer, expected, at_boot in (("yes\n", "yes", True),
                                         ("no\n", "no", False)):
            runner = RecordingRunner({
                "systemctl --user is-enabled crowdgpt-v2.service":
                    Result(("systemctl",), 0, "enabled\n"),
                "systemctl --user is-active crowdgpt-v2.service":
                    Result(("systemctl",), 0, "active\n"),
                "loginctl show-user alice --property=Linger --value":
                    Result(("loginctl",), 0, answer),
            })
            backend = SystemdUserBackend(self.spec(), home=self.home,
                                         runner=runner)
            backend.install()
            report = backend.status()
            self.assertEqual(report["linger"], expected)
            self.assertIs(report["startsAtBoot"], at_boot)

    @mock.patch("v2.autostart._login_name", return_value=None)
    def test_status_does_not_invent_an_answer_it_could_not_ask_for(self, _p):
        backend = SystemdUserBackend(self.spec(), home=self.home,
                                     runner=RecordingRunner(
                                         default=Result(("systemctl",), 0,
                                                        "enabled\n")))
        self.assertEqual(len(backend.status_commands()), 2)
        backend.install()
        report = backend.status()
        self.assertIsNone(report["linger"])
        self.assertIsNone(report["startsAtBoot"])


class WindowsSchemaTest(Base):
    """The task document against the published schema, since no Windows host."""

    ALLOWED = {"RegistrationInfo", "Triggers", "Principals", "Settings",
               "Actions", "Data"}

    def backend(self) -> WindowsTaskBackend:
        return WindowsTaskBackend(self.spec(), home=self.home)

    def root(self) -> ET.Element:
        text = self.backend().render()
        return ET.fromstring(text.split("\n", 1)[1])

    def test_the_document_declares_the_published_schema_version(self):
        self.assertEqual(self.root().get("version"), "1.3")

    def test_every_element_is_a_task_element(self):
        root = self.root()
        self.assertEqual(root.tag, f"{{{TASK_NS}}}Task")
        for child in root:
            self.assertIn(child.tag.split("}")[-1], self.ALLOWED, child.tag)
        for element in root.iter():
            self.assertTrue(element.tag.startswith(f"{{{TASK_NS}}}"),
                            f"element outside the task namespace: {element.tag}")

    def test_the_restart_policy_is_inside_the_schema_bounds(self):
        restart = self.root().find(f".//{{{TASK_NS}}}RestartOnFailure")
        self.assertIsNotNone(restart, "a restarting task needs RestartOnFailure")
        interval = restart.find(f"{{{TASK_NS}}}Interval").text
        count = int(restart.find(f"{{{TASK_NS}}}Count").text)
        match = re.match(r"^PT(\d+)M$", interval)
        self.assertIsNotNone(match, f"Interval must be a whole minute: {interval}")
        self.assertGreaterEqual(int(match.group(1)), 1)
        self.assertGreaterEqual(count, 1)
        self.assertLessEqual(count, 255)

    def test_the_written_document_carries_no_namespace_prefix(self):
        backend = self.backend()
        backend.write(backend.render(), force=False, dry_run=False)
        with open(backend.artifact_path(), "rb") as handle:
            raw = handle.read().decode("utf-16")
        self.assertNotIn("ns0:", raw)
        self.assertIn(f'xmlns="{TASK_NS}"', raw)


class DesktopEntryTest(Base):
    def test_desktop_file_validate_accepts_the_entry(self):
        validator = shutil.which("desktop-file-validate")
        if not validator:
            self.skipTest("desktop-file-validate is not installed here")
        backend = XdgAutostartBackend(self.spec(), home=self.home)
        path = os.path.join(self.tmp, "crowdgpt-v2.desktop")
        with open(path, "w") as handle:
            handle.write(backend.render())
        proc = subprocess.run([validator, path], capture_output=True,
                              text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b'{"ok": true, "base_revision": "main"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class StatusHealthTest(Base):
    """`is-active` says a process exists; only a request says it serves."""

    def backend(self, **env) -> XdgAutostartBackend:
        spec = self.spec(env=env or {"PORT": "5007", "HOST": "127.0.0.1"})
        return XdgAutostartBackend(spec, home=self.home)

    def test_a_serving_coordinator_is_reported_as_reachable(self):
        server = HTTPServer(("127.0.0.1", 0), _HealthHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]
        backend = self.backend(PORT=str(port), HOST="127.0.0.1")
        backend.install()
        health = backend.status(timeout=2.0)["health"]
        self.assertIsNotNone(health)
        self.assertEqual(health["url"], f"http://127.0.0.1:{port}/health")
        self.assertTrue(health["reachable"])
        self.assertIn("base_revision", health["detail"])

    def test_a_closed_port_is_reported_as_unreachable(self):
        # Bound but never listening: the kernel refuses the connection, so the
        # answer does not depend on a race with a real server starting.
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.addCleanup(sock.close)
        port = sock.getsockname()[1]
        backend = self.backend(PORT=str(port))
        backend.install()
        health = backend.status()["health"]
        self.assertFalse(health["reachable"])

    def test_no_port_means_no_claim_rather_than_a_guess(self):
        backend = self.backend(HOST="127.0.0.1")
        backend.install()
        called = []
        report = backend.status(probe=lambda url, *, timeout: called.append(url))
        self.assertIsNone(report["health"])
        self.assertEqual(called, [])

    def test_the_probe_can_be_switched_off(self):
        backend = self.backend(PORT="5007")
        backend.install()
        called = []
        report = backend.status(probe_health=False,
                                probe=lambda url, *, timeout: called.append(url))
        self.assertIsNone(report["health"])
        self.assertEqual(called, [])

    def test_a_wildcard_bind_is_probed_on_loopback(self):
        backend = self.backend(PORT="5007", HOST="0.0.0.0")
        backend.install()
        seen = []
        report = backend.status(
            probe=lambda url, *, timeout: (seen.append(url) or (False, "refused")))
        self.assertEqual(seen, ["http://127.0.0.1:5007/health"])
        self.assertEqual(report["health"]["url"], "http://127.0.0.1:5007/health")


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


class FakeChild:
    """A process that exits with scripted codes and records how it was stopped."""

    def __init__(self, codes: list) -> None:
        self.codes = codes
        self.terminated = False
        self.killed = False
        self.waited = 0

    def wait(self, timeout=None):
        self.waited += 1
        code = self.codes.pop(0) if self.codes else 0
        if isinstance(code, BaseException):
            raise code
        return code

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True


class FakePopen:
    def __init__(self, codes: list) -> None:
        self.codes = list(codes)
        self.calls: list = []
        self.children: list = []

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), kwargs))
        child = FakeChild(self.codes)
        self.children.append(child)
        return child


class SuperviseTest(Base):
    """The monitor process that Windows needs because Task Scheduler has none."""

    def run_supervisor(self, codes, **kwargs):
        fake = FakePopen(codes)
        delays: list = []
        kwargs.setdefault("clock", lambda: 0.0)
        report = supervise([sys.executable, "-c", "pass"], popen=fake,
                           sleep=delays.append, **kwargs)
        return report, fake, delays

    def test_a_clean_exit_stops_without_a_restart(self):
        report, fake, delays = self.run_supervisor([0])
        self.assertEqual(report["stopped"], "clean")
        self.assertEqual(report["runs"], 1)
        self.assertEqual(report["exitCodes"], [0])
        self.assertEqual(delays, [])

    def test_a_crash_is_restarted_after_a_delay(self):
        report, fake, delays = self.run_supervisor([1, 0])
        self.assertEqual(report["stopped"], "clean")
        self.assertEqual(report["runs"], 2)
        self.assertEqual(report["restarts"], 1)
        self.assertEqual(delays, [1.0])

    def test_the_delay_doubles_and_is_capped(self):
        report, _, delays = self.run_supervisor([1, 1, 1, 0],
                                                base_delay_s=1.0, max_delay_s=3.0)
        self.assertEqual(delays, [1.0, 2.0, 3.0])

    def test_a_requested_restart_is_free(self):
        report, _, delays = self.run_supervisor([RESTART_EXIT_CODE, 0])
        self.assertEqual(report["requestedRestarts"], 1)
        self.assertEqual(report["restarts"], 0)      # did not use the budget
        self.assertEqual(delays, [])                 # and did not wait
        self.assertEqual(report["stopped"], "clean")

    def test_a_service_that_always_asks_to_restart_is_still_bounded(self):
        report, _, _ = self.run_supervisor([RESTART_EXIT_CODE] * 12,
                                           max_restarts=1)
        self.assertEqual(report["stopped"], "exhausted")
        self.assertEqual(report["runs"], 5)          # 1 + max(4, 1*4)

    def test_the_failure_budget_is_respected(self):
        report, _, _ = self.run_supervisor([1, 1, 1, 0], max_restarts=2)
        self.assertEqual(report["stopped"], "exhausted")
        self.assertEqual(report["runs"], 3)
        self.assertEqual(report["restarts"], 2)

    def test_interrupt_terminates_the_child_and_does_not_restart(self):
        report, fake, delays = self.run_supervisor([KeyboardInterrupt()])
        self.assertEqual(report["stopped"], "interrupted")
        self.assertEqual(report["exitCodes"], [None])
        self.assertTrue(fake.children[0].terminated)
        self.assertEqual(delays, [])

    def test_a_child_that_ignores_sigterm_is_killed(self):
        class Stubborn(FakeChild):
            def wait(self, timeout=None):
                if self.waited:
                    raise subprocess.TimeoutExpired("svc", timeout)
                self.waited += 1
                raise KeyboardInterrupt()

        child = Stubborn([])
        report = supervise([sys.executable], popen=lambda *a, **k: child,
                           sleep=lambda _s: None, clock=lambda: 0.0)
        self.assertTrue(child.terminated)
        self.assertTrue(child.killed)
        self.assertEqual(report["stopped"], "interrupted")

    def test_output_is_appended_to_the_log(self):
        path = os.path.join(self.tmp, "logs", "v2.log")
        report, fake, _ = self.run_supervisor([0], log_path=path)
        self.assertTrue(os.path.exists(path))
        self.assertEqual(report["log"], path)
        self.assertIn("stdout", fake.calls[0][1])

    def test_invalid_arguments_are_refused(self):
        for kwargs in ({"max_restarts": -1}, {"base_delay_s": -1},
                       {"max_delay_s": -1}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(AutostartError):
                    supervise([sys.executable], **kwargs)
        with self.assertRaises(AutostartError):
            supervise([])

    def test_the_cli_runs_a_real_child_and_reports_clean(self):
        code = main(["supervise", "--json", "--", sys.executable, "-c",
                     "raise SystemExit(0)"])
        self.assertEqual(code, 0)

    def test_the_cli_refuses_an_empty_command(self):
        self.assertEqual(main(["supervise"]), 2)
        self.assertEqual(main(["supervise", "--"]), 2)


class LingerTest(Base):
    """A user unit starts at login; --linger is what makes it start at boot."""

    def backend(self, runner=None) -> SystemdUserBackend:
        return SystemdUserBackend(self.spec(), home=self.home,
                                  runner=runner or RecordingRunner())

    def test_the_command_is_emitted_for_this_user(self):
        import getpass
        commands = self.backend().linger_commands()
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][:2], ["loginctl", "enable-linger"])
        self.assertTrue(commands[0][2])
        self.assertEqual(commands[0][2], getpass.getuser())

    def test_install_runs_it_only_when_asked(self):
        quiet = RecordingRunner()
        self.backend(quiet).install()
        self.assertFalse(any("loginctl" in call[0] for call in quiet.calls))

        runner = RecordingRunner()
        report = self.backend(runner).install(linger=True)
        self.assertTrue(any("loginctl" in call[0] for call in runner.calls))
        self.assertTrue(report["linger"]["requested"])
        self.assertTrue(report["linger"]["ok"])
        self.assertTrue(report["ok"])

    def test_a_refused_linger_is_a_warning_not_a_failure(self):
        name = self.backend().linger_commands()[0][2]
        # RecordingRunner keys on the joined command line, not on a tuple.
        failing = RecordingRunner({
            f"loginctl enable-linger {name}":
                Result(["loginctl"], 1, "", "Failed to enable lingering"),
        })
        report = self.backend(failing).install(linger=True)
        self.assertTrue(report["ok"], report)
        self.assertTrue(any("lingering" in w or "login" in w
                            for w in report["warnings"]), report["warnings"])
        self.assertFalse(report["linger"]["ok"])

    def test_other_backends_have_no_linger_step(self):
        xdg = XdgAutostartBackend(self.spec(), home=self.home,
                                  runner=RecordingRunner())
        self.assertEqual(xdg.linger_commands(), [])


class WindowsRestartIntervalTest(unittest.TestCase):
    """The schema bounds are the bug: PT1M minimum, Count <= 255."""

    def test_sub_minute_delays_are_rounded_up_to_one_minute(self):
        for seconds in (0, 1, 5, 59, 60):
            with self.subTest(seconds=seconds):
                self.assertEqual(windows_restart_interval(seconds), "PT1M")

    def test_longer_delays_round_up_to_whole_minutes(self):
        self.assertEqual(windows_restart_interval(61), "PT2M")
        self.assertEqual(windows_restart_interval(600), "PT10M")

    def test_the_rendered_task_stays_inside_the_schema(self):
        tmp = tempfile.mkdtemp(prefix="autostart-win-")
        self.addCleanup(lambda: subprocess.run(["rm", "-rf", tmp], check=False))
        spec = AutostartSpec(program=(sys.executable, "-m", "v2.service"),
                             workdir=tmp, env={}, restart_delay_s=5)
        rendered = WindowsTaskBackend(spec, home=tmp,
                                      runner=RecordingRunner()).render()
        interval = rendered.split("<Interval>")[1].split("</Interval>")[0]
        self.assertEqual(interval, "PT1M")
        count = int(rendered.split("<Count>")[1].split("</Count>")[0])
        self.assertLessEqual(count, 255)


class SessionBusWordingTest(unittest.TestCase):
    """The same situation, four wordings, all of them a warning."""

    MESSAGES = (
        "Failed to connect to bus: Host is down",
        "Failed to connect to bus: No medium found",
        "Failed to connect to user scope bus via local transport: "
        "$DBUS_SESSION_BUS_ADDRESS and $XDG_RUNTIME_DIR not defined "
        "(consider using --machine=<user>@.host --user to connect to bus of "
        "other user)",
        "No such file or directory",
    )

    def test_the_bus_wordings_are_recognised(self):
        from v2.autostart import session_bus_missing
        for message in self.MESSAGES[:3]:
            with self.subTest(message=message[:40]):
                self.assertTrue(session_bus_missing(message))

    def test_an_unrelated_error_is_not_a_bus_problem(self):
        from v2.autostart import session_bus_missing
        self.assertFalse(session_bus_missing("unit file is invalid"))
        self.assertFalse(session_bus_missing(self.MESSAGES[3]))

    def test_a_headless_host_still_installs(self):
        runner = RecordingRunner({"systemctl --user enable crowdgpt-v2.service":
                                  Result(["systemctl"], 1, "", self.MESSAGES[2]),
                                  "systemctl --user daemon-reload":
                                  Result(["systemctl"], 1, "", self.MESSAGES[2])})
        spec = AutostartSpec(program=(sys.executable, "-m", "v2.service"),
                             workdir=tempfile.mkdtemp(prefix="autostart-"),
                             env={})
        report = SystemdUserBackend(spec, home=spec.workdir,
                                    runner=runner).install()
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["errors"], [])
        self.assertEqual(len(report["warnings"]), 2)


class RepeatInstallTest(Base):
    """Installing twice is normal and must not look like a failure."""

    def test_the_windows_task_is_replaced_without_complaint(self):
        runner = RecordingRunner()
        backend = WindowsTaskBackend(self.spec(), home=self.home, runner=runner)
        first = backend.install()
        second = backend.install()
        self.assertTrue(first["ok"] and second["ok"], (first, second))
        self.assertTrue(first["written"])
        self.assertFalse(second["written"])       # identical content, no rewrite
        creates = [call for call in runner.calls if call[1] == "/Create"]
        self.assertEqual(len(creates), 2)
        self.assertNotIn("/F", creates[0])
        self.assertIn("/F", creates[1])           # replaces the existing task

    def test_a_launchd_label_that_is_already_loaded_is_a_warning(self):
        backend = LaunchAgentBackend(self.spec(), home=self.home,
                                     runner=RecordingRunner())
        key = " ".join(["launchctl", "bootstrap", backend.domain(),
                        backend.artifact_path()])
        runner = RecordingRunner({key: Result(
            ["launchctl"], 1, "", "Bootstrap failed: 5: service already loaded")})
        report = LaunchAgentBackend(self.spec(), home=self.home,
                                    runner=runner).install()
        self.assertTrue(report["ok"], report)
        self.assertTrue(any("reinstall" in w for w in report["warnings"]),
                        report["warnings"])

    def test_a_real_failure_is_still_an_error(self):
        runner = RecordingRunner({"systemctl --user daemon-reload": Result(
            ["systemctl"], 1, "", "unit file is invalid")})
        report = SystemdUserBackend(self.spec(), home=self.home,
                                    runner=runner).install()
        self.assertFalse(report["ok"])
        self.assertTrue(any("invalid" in e for e in report["errors"]))


if __name__ == "__main__":
    unittest.main()
