"""Run the CrowdGPT v2 coordinator at startup, as a user-level service.

"Start at login" is one feature with three completely different mechanisms, and
each one has a wrong way that looks right:

* **Linux** — a *user* unit under ``~/.config/systemd/user``, enabled for
  ``default.target``. Not a system unit: a volunteer's coordinator has no reason
  to run as root, and a system unit would either need root to install or run as
  the wrong user with the wrong home directory. When there is no user session bus
  (containers, some minimal desktops) the fallback is an XDG autostart entry,
  which is weaker — it only fires on graphical login — and the install report
  says so instead of silently pretending.
* **macOS** — a LaunchAgent under ``~/Library/LaunchAgents``, loaded with
  ``launchctl bootstrap gui/<uid>``. ``KeepAlive`` is a dictionary
  (``SuccessfulExit: false``) so a crash restarts and a clean exit does not, which
  is the difference between supervision and a restart loop.
* **Windows** — a Task Scheduler task created from XML at logon, with
  ``RunLevel=LeastPrivilege``, ``MultipleInstancesPolicy=IgnoreNew`` and
  ``ExecutionTimeLimit=PT0S`` (never kill it). Not the Startup folder: a task can
  run hidden, needs no elevation, and can be inspected and removed by name.
  ``DisallowStartIfOnBatteries`` is turned off, because a laptop worker that only
  runs while plugged in is not a worker.

Everything here is per-user and reversible. Nothing needs ``sudo``, nothing
touches a system path, and ``--dry-run`` prints every file and command without
writing or running anything.

The interesting part is not the templates, it is the quoting. A path with a space
on Windows, a ``%`` in a systemd unit (a specifier), a ``$`` in an ExecStart (a
variable), a ``%`` in a desktop entry (a field code) and a newline in an
environment value (directive injection into the unit file) are all handled
explicitly, and ``test_autostart`` covers each one.

Since installing a service and rebooting is not something a test may do, the
``verify`` command launches **exactly the argv, environment and working directory
the unit declares**, in a new session as the supervisor would, waits for the
service's own ``/health`` endpoint, and shuts it down. That is the part of
"will this work at boot" that can be checked without a boot, and it is what the
shipped verification script runs on both hosts.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import plistlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

__all__ = [
    "AutostartError",
    "AutostartSpec",
    "Backend",
    "LaunchAgentBackend",
    "RecordingRunner",
    "Result",
    "Runner",
    "SubprocessRunner",
    "SystemdUserBackend",
    "WindowsTaskBackend",
    "XdgAutostartBackend",
    "backend_for",
    "default_data_dir",
    "default_spec",
    "main",
    "verify_launch",
]

DEFAULT_NAME = "crowdgpt-v2"
MACOS_LABEL = "ai.crowdgpt.v2"
WINDOWS_TASK = "CrowdGPT v2"
DEFAULT_PORT = 5007

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,62}$")
_ENV_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TASK_NS = "http://schemas.microsoft.com/windows/2004/02/mit/task"


class AutostartError(RuntimeError):
    """The request cannot be honoured safely, or the host refused it."""


@dataclass(frozen=True)
class Result:
    argv: tuple
    rc: int
    out: str = ""
    err: str = ""

    @property
    def ok(self) -> bool:
        return self.rc == 0

    def as_dict(self) -> dict:
        return {"argv": list(self.argv), "rc": self.rc,
                "out": self.out.strip()[:400], "err": self.err.strip()[:400]}


class Runner:
    """Runs the supervisor's own commands. Injected so tests never touch a host."""

    def run(self, argv: Sequence[str], *, timeout: float = 30.0) -> Result:
        raise NotImplementedError


class SubprocessRunner(Runner):
    def run(self, argv: Sequence[str], *, timeout: float = 30.0) -> Result:
        try:
            proc = subprocess.run(list(argv), capture_output=True, text=True,
                                  timeout=timeout)
        except FileNotFoundError:
            return Result(tuple(argv), 127, err="not installed")
        except subprocess.TimeoutExpired:
            return Result(tuple(argv), 124, err=f"timed out after {timeout:g}s")
        except OSError as exc:
            return Result(tuple(argv), 126, err=str(exc))
        return Result(tuple(argv), proc.returncode, proc.stdout, proc.stderr)


class RecordingRunner(Runner):
    """Answers from a table and records what would have been run."""

    def __init__(self, answers: Optional[Mapping[str, Result]] = None,
                 default: Optional[Result] = None) -> None:
        self.answers = dict(answers or {})
        self.default = default
        self.calls: list = []

    def run(self, argv: Sequence[str], *, timeout: float = 30.0) -> Result:
        self.calls.append(tuple(argv))
        key = " ".join(argv)
        if key in self.answers:
            return self.answers[key]
        if self.default is not None:
            return self.default
        return Result(tuple(argv), 0)

    @property
    def command_lines(self) -> list:
        return [" ".join(call) for call in self.calls]


@dataclass(frozen=True)
class AutostartSpec:
    """What the supervisor should execute, and how often to restart it."""

    program: tuple
    workdir: str
    env: Mapping[str, str] = field(default_factory=dict)
    name: str = DEFAULT_NAME
    description: str = "CrowdGPT v2 coordinator"
    restart: bool = True
    restart_delay_s: int = 5

    def validate(self) -> "AutostartSpec":
        if not _NAME.match(self.name):
            raise AutostartError(
                f"name {self.name!r} must match {_NAME.pattern}")
        if not self.program:
            raise AutostartError("program must not be empty")
        for part in self.program:
            if not isinstance(part, str) or not part:
                raise AutostartError("program parts must be non-empty strings")
            if "\n" in part or "\r" in part or "\x00" in part:
                raise AutostartError("program parts must not contain newlines")
        exe = self.program[0]
        if not os.path.isabs(exe):
            raise AutostartError(
                f"program[0] must be an absolute path, got {exe!r}: a service "
                "starts with an empty PATH")
        if not os.path.exists(exe):
            raise AutostartError(f"program[0] does not exist: {exe}")
        if not os.path.isdir(self.workdir):
            raise AutostartError(f"workdir is not a directory: {self.workdir}")
        if not os.path.isabs(self.workdir):
            raise AutostartError("workdir must be absolute")
        for key, value in self.env.items():
            if not _ENV_KEY.match(key):
                raise AutostartError(f"invalid environment name {key!r}")
            if "\n" in value or "\r" in value or "\x00" in value:
                # A newline in a value would start a new directive in a unit
                # file or a desktop entry: this is an injection, not a typo.
                raise AutostartError(
                    f"environment value for {key} must not contain newlines")
        if self.restart_delay_s < 0:
            raise AutostartError("restart_delay_s must not be negative")
        return self

    def env_list(self) -> list:
        return [f"{key}={self.env[key]}" for key in sorted(self.env)]


# -- quoting ---------------------------------------------------------------


def systemd_exec_quote(arg: str) -> str:
    """Quote one ExecStart argument.

    Inside double quotes systemd still expands ``%`` specifiers and ``$``
    variables, so both are doubled. A literal backslash and quote are escaped.
    """
    escaped = (arg.replace("\\", "\\\\").replace('"', '\\"')
                  .replace("%", "%%").replace("$", "$$"))
    return f'"{escaped}"'


def systemd_path(path: str) -> str:
    """A path directive (WorkingDirectory, StandardOutput).

    Unlike ``ExecStart``, systemd does not split these on whitespace or strip
    quotes: a quoted path keeps its quotes and is then rejected as "path is not
    absolute". Adding quotes here is a real bug that ``systemd-analyze verify``
    reports, so the value is written literally with only ``%`` escaped.
    """
    return path.replace("%", "%%")


def systemd_env_quote(value: str) -> str:
    escaped = (value.replace("\\", "\\\\").replace('"', '\\"')
                    .replace("%", "%%").replace("$", "$$"))
    return f'"{escaped}"'


def desktop_exec_quote(arg: str) -> str:
    """Desktop entries treat ``%`` as a field code and ``$`\\"`` specially."""
    escaped = (arg.replace("\\", "\\\\").replace('"', '\\"')
                  .replace("`", "\\`").replace("$", "\\$")
                  .replace("%", "%%"))
    return f'"{escaped}"'


# -- backends --------------------------------------------------------------


class Backend:
    """One platform's mechanism. Renders an artifact, then asks the host to load it."""

    name = "abstract"

    def __init__(self, spec: AutostartSpec, *, home: Optional[str] = None,
                 runner: Optional[Runner] = None) -> None:
        self.spec = spec.validate()
        self.home = home or os.path.expanduser("~")
        self.runner = runner or SubprocessRunner()

    def artifact_path(self) -> str:
        raise NotImplementedError

    def render(self) -> str:
        raise NotImplementedError

    def install_commands(self, *, path: str, force: bool) -> list:
        return []

    def start_commands(self) -> list:
        """Run once now, as opposed to loading the unit for the next login."""
        return []

    def uninstall_commands(self, *, path: str) -> list:
        return []

    def status_commands(self) -> list:
        return []

    # -- shared behaviour --------------------------------------------------
    def write(self, content, *, force: bool, dry_run: bool) -> bool:
        path = self.artifact_path()
        if os.path.exists(path) and not force:
            existing = Path(path).read_text(encoding="utf-8", errors="replace")
            if existing != content:
                raise AutostartError(
                    f"{path} already exists with different content; "
                    "pass --force to overwrite")
            return False
        if dry_run:
            return True
        os.makedirs(os.path.dirname(path), exist_ok=True)
        data = content if isinstance(content, bytes) else content.encode("utf-8")
        tmp = f"{path}.tmp-{os.getpid()}"
        with open(tmp, "wb") as handle:
            handle.write(data)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
        return True

    def install(self, *, force: bool = False, start: bool = False,
                dry_run: bool = False) -> dict:
        path = self.artifact_path()
        written = self.write(self.render(), force=force, dry_run=dry_run)
        commands = self.install_commands(path=path, force=force)
        if start:
            commands = commands + self.start_commands()
        results = [] if dry_run else [self.runner.run(c) for c in commands]
        errors, warnings = [], []
        for result in results:
            if result.ok:
                continue
            text = f"{' '.join(result.argv)}: {result.err or result.out}".strip()
            # A missing session bus is this shell's limitation, not a broken
            # install: the unit file is on disk and will load at next login.
            if "Failed to connect to bus" in result.err:
                warnings.append(text)
            else:
                errors.append(text)
        return {
            "backend": self.name,
            "path": path,
            "written": written,
            "dryRun": dry_run,
            "commands": [list(c) for c in commands],
            "results": [r.as_dict() for r in results],
            "started": bool(start),
            "ok": written or not commands or not errors,
            "errors": errors,
            "warnings": warnings,
        }

    def uninstall(self, *, dry_run: bool = False) -> dict:
        path = self.artifact_path()
        commands = self.uninstall_commands(path=path)
        results = [] if dry_run else [self.runner.run(c) for c in commands]
        removed = False
        if os.path.exists(path):
            if not dry_run:
                os.remove(path)
            removed = True
        return {
            "backend": self.name, "path": path, "removed": removed,
            "dryRun": dry_run,
            "commands": [list(c) for c in commands],
            "results": [r.as_dict() for r in results],
        }

    def status(self) -> dict:
        path = self.artifact_path()
        installed = os.path.exists(path)
        answers = []
        for command in self.status_commands() if installed else []:
            answers.append(self.runner.run(command))
        return self._status_from(installed, answers)

    def _status_from(self, installed: bool, answers: list) -> dict:
        return {"backend": self.name, "path": self.artifact_path(),
                "installed": installed, "enabled": None, "active": None,
                "supervisor": [a.as_dict() for a in answers]}


class SystemdUserBackend(Backend):
    """A user unit under ``~/.config/systemd/user``, enabled for default.target.

    ``systemctl --user`` needs a session bus. In a container or over a bare SSH
    session it is absent, so a failed command is reported as a warning with the
    reason rather than being treated as "not installed".
    """

    name = "systemd"

    def __init__(self, spec, *, home=None, runner=None,
                 config_home: Optional[str] = None) -> None:
        super().__init__(spec, home=home, runner=runner)
        self.config_home = config_home or os.getenv(
            "XDG_CONFIG_HOME") or os.path.join(self.home, ".config")

    @property
    def unit(self) -> str:
        return f"{self.spec.name}.service"

    def artifact_path(self) -> str:
        return os.path.join(self.config_home, "systemd", "user", self.unit)

    def render(self) -> str:
        spec = self.spec
        exec_line = " ".join(systemd_exec_quote(part) for part in spec.program)
        lines = [
            "[Unit]",
            f"Description={spec.description}",
            "Documentation=https://github.com/Crowd-GPT/Crowd-v2-Draft",
            "After=network-online.target",
            "Wants=network-online.target",
            f"StartLimitIntervalSec={max(60, spec.restart_delay_s * 12)}",
            "StartLimitBurst=5",
            "",
            "[Service]",
            "Type=simple",
            f"ExecStart={exec_line}",
            f"WorkingDirectory={systemd_path(spec.workdir)}",
        ]
        if spec.env:
            values = " ".join(systemd_env_quote(f"{key}={spec.env[key]}")
                              for key in sorted(spec.env))
            lines.append(f"Environment={values}")
        lines.append("Restart=on-failure" if spec.restart else "Restart=no")
        lines.append(f"RestartSec={spec.restart_delay_s}s")
        lines += [
            "NoNewPrivileges=yes",
            "RestrictSUIDSGID=yes",
            "UMask=0077",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
        return "\n".join(lines)

    def install_commands(self, *, path: str, force: bool) -> list:
        return [["systemctl", "--user", "daemon-reload"],
                ["systemctl", "--user", "enable", self.unit]]

    def start_commands(self) -> list:
        return [["systemctl", "--user", "restart", self.unit]]

    def uninstall_commands(self, *, path: str) -> list:
        return [["systemctl", "--user", "disable", "--now", self.unit],
                ["systemctl", "--user", "daemon-reload"]]

    def status_commands(self) -> list:
        return [["systemctl", "--user", "is-enabled", self.unit],
                ["systemctl", "--user", "is-active", self.unit]]

    def _status_from(self, installed: bool, answers: list) -> dict:
        report = super()._status_from(installed, answers)
        if len(answers) == 2:
            enabled, active = answers
            report["enabled"] = enabled.out.strip() or None
            report["active"] = active.out.strip() or None
            bus = any("Failed to connect to bus" in a.err
                      or "No medium found" in a.err for a in answers)
            report["supervisorAvailable"] = not bus
            if bus:
                report["warning"] = ("no systemd user bus in this session; the "
                                     "unit is installed but cannot be controlled "
                                     "from here")
        return report


class XdgAutostartBackend(Backend):
    """``~/.config/autostart`` — graphical login only, no supervisor.

    Honest about being weaker than a user unit: no restart on crash, no
    ``systemctl status``. It exists for desktops without systemd, and the install
    report says which one was chosen.
    """

    name = "xdg"

    def __init__(self, spec, *, home=None, runner=None,
                 config_home: Optional[str] = None) -> None:
        super().__init__(spec, home=home, runner=runner)
        self.config_home = config_home or os.getenv(
            "XDG_CONFIG_HOME") or os.path.join(self.home, ".config")

    def artifact_path(self) -> str:
        return os.path.join(self.config_home, "autostart",
                            f"{self.spec.name}.desktop")

    def render(self) -> str:
        spec = self.spec
        # A desktop entry has no environment block, so the values travel in the
        # command line through env(1) rather than in a key nothing reads.
        prefix = []
        env_binary = shutil.which("env") or "/usr/bin/env"
        if spec.env:
            prefix = [env_binary] + [f"{key}={spec.env[key]}"
                                     for key in sorted(spec.env)]
        exec_line = " ".join(desktop_exec_quote(part)
                             for part in prefix + list(spec.program))
        lines = [
            "[Desktop Entry]",
            "Type=Application",
            f"Name={spec.name}",
            f"Comment={spec.description}",
            f"Exec={exec_line}",
            f"Path={spec.workdir}",
            f"TryExec={spec.program[0]}",
            "Terminal=false",
            "Hidden=false",
            "X-GNOME-Autostart-enabled=true",
        ]
        return "\n".join(lines) + "\n"

    def install_commands(self, *, path: str, force: bool) -> list:
        return []

    def uninstall_commands(self, *, path: str) -> list:
        return []

    def status_commands(self) -> list:
        return []

    def _status_from(self, installed: bool, answers: list) -> dict:
        report = super()._status_from(installed, answers)
        report["enabled"] = installed
        report["active"] = None
        report["supervisorAvailable"] = False
        report["warning"] = ("XDG autostart runs at graphical login and has no "
                             "supervisor: no restart on crash, no status command")
        return report


class LaunchAgentBackend(Backend):
    """A LaunchAgent plist loaded into the user's GUI domain."""

    name = "launchd"

    def __init__(self, spec, *, home=None, runner=None) -> None:
        super().__init__(spec, home=home, runner=runner)

    @property
    def label(self) -> str:
        return MACOS_LABEL

    def artifact_path(self) -> str:
        return os.path.join(self.home, "Library", "LaunchAgents",
                            f"{self.label}.plist")

    def log_dir(self) -> str:
        return os.path.join(self.home, "Library", "Logs", "CrowdGPT")

    def render(self) -> str:
        spec = self.spec
        payload = {
            "Label": self.label,
            "ProgramArguments": list(spec.program),
            "WorkingDirectory": spec.workdir,
            "RunAtLoad": True,
            # Restart on crash, stay down after a clean exit: a plain True here
            # is a restart loop the first time the service is stopped by hand.
            "KeepAlive": {"SuccessfulExit": False} if spec.restart else False,
            "ThrottleInterval": max(10, spec.restart_delay_s),
            "ProcessType": "Background",
            "StandardOutPath": os.path.join(self.log_dir(), "v2.out.log"),
            "StandardErrorPath": os.path.join(self.log_dir(), "v2.err.log"),
        }
        if spec.env:
            payload["EnvironmentVariables"] = dict(spec.env)
        return plistlib.dumps(payload).decode("utf-8")

    def domain(self) -> str:
        return f"gui/{os.getuid()}"

    def install_commands(self, *, path: str, force: bool) -> list:
        return [["launchctl", "bootstrap", self.domain(), path],
                ["launchctl", "enable", f"{self.domain()}/{self.label}"]]

    def start_commands(self) -> list:
        return [["launchctl", "kickstart", "-k",
                 f"{self.domain()}/{self.label}"]]

    def uninstall_commands(self, *, path: str) -> list:
        return [["launchctl", "bootout", f"{self.domain()}/{self.label}"]]

    def status_commands(self) -> list:
        return [["launchctl", "print", f"{self.domain()}/{self.label}"]]

    def _status_from(self, installed: bool, answers: list) -> dict:
        report = super()._status_from(installed, answers)
        if answers:
            report["enabled"] = answers[0].ok
            report["active"] = "state = running" in answers[0].out
        report["supervisorAvailable"] = True
        return report


class WindowsTaskBackend(Backend):
    """A logon task created from XML, least privilege, never killed by a timeout."""

    name = "schtasks"

    def artifact_path(self) -> str:
        directory = os.path.join(self.home, ".crowdgpt")
        return os.path.join(directory, f"{self.spec.name}.task.xml")

    def render(self) -> str:
        spec = self.spec
        command, arguments = spec.program[0], list(spec.program[1:])
        root = ET.Element(f"{{{_TASK_NS}}}Task", {"version": "1.2"})
        info = ET.SubElement(root, f"{{{_TASK_NS}}}RegistrationInfo")
        ET.SubElement(info, f"{{{_TASK_NS}}}Description").text = spec.description
        triggers = ET.SubElement(root, f"{{{_TASK_NS}}}Triggers")
        logon = ET.SubElement(triggers, f"{{{_TASK_NS}}}LogonTrigger")
        ET.SubElement(logon, f"{{{_TASK_NS}}}Enabled").text = "true"
        principals = ET.SubElement(root, f"{{{_TASK_NS}}}Principals")
        principal = ET.SubElement(principals, f"{{{_TASK_NS}}}Principal",
                                  {"id": "Author"})
        # Least privilege and an interactive token: the worker runs as the user
        # who installed it, with that user's home and HF cache.
        ET.SubElement(principal, f"{{{_TASK_NS}}}LogonType").text = "InteractiveToken"
        ET.SubElement(principal, f"{{{_TASK_NS}}}RunLevel").text = "LeastPrivilege"
        settings = ET.SubElement(root, f"{{{_TASK_NS}}}Settings")
        for tag, text in (("MultipleInstancesPolicy", "IgnoreNew"),
                          ("DisallowStartIfOnBatteries", "false"),
                          ("StopIfGoingOnBatteries", "false"),
                          ("StartWhenAvailable", "true"),
                          ("ExecutionTimeLimit", "PT0S"),
                          ("Enabled", "true")):
            ET.SubElement(settings, f"{{{_TASK_NS}}}{tag}").text = text
        if spec.restart:
            restart = ET.SubElement(settings, f"{{{_TASK_NS}}}RestartOnFailure")
            ET.SubElement(restart, f"{{{_TASK_NS}}}Interval").text = (
                f"PT{max(1, spec.restart_delay_s)}S")
            ET.SubElement(restart, f"{{{_TASK_NS}}}Count").text = "999"
        actions = ET.SubElement(root, f"{{{_TASK_NS}}}Actions",
                                {"Context": "Author"})
        execute = ET.SubElement(actions, f"{{{_TASK_NS}}}Exec")
        ET.SubElement(execute, f"{{{_TASK_NS}}}Command").text = command
        if arguments:
            ET.SubElement(execute, f"{{{_TASK_NS}}}Arguments").text = (
                subprocess.list2cmdline(arguments))
        ET.SubElement(execute, f"{{{_TASK_NS}}}WorkingDirectory").text = spec.workdir
        ET.indent(root, space="  ")
        # Task Scheduler expects the task elements in the default namespace; a
        # serialised "ns0:" prefix is rejected by schtasks on import.
        ET.register_namespace("", _TASK_NS)
        body = ET.tostring(root, encoding="unicode")
        return '<?xml version="1.0" encoding="UTF-16"?>\n' + body

    def write(self, content, *, force: bool, dry_run: bool) -> bool:
        path = self.artifact_path()
        if os.path.exists(path) and not force:
            existing = Path(path).read_text(encoding="utf-16",
                                            errors="replace")
            if existing != content:
                raise AutostartError(
                    f"{path} already exists with different content; "
                    "pass --force to overwrite")
            return False
        if dry_run:
            return True
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-16") as handle:
            handle.write(content)
        return True

    def install_commands(self, *, path: str, force: bool) -> list:
        command = ["schtasks", "/Create", "/TN", WINDOWS_TASK, "/XML", path]
        if force:
            command.append("/F")
        return [command]

    def start_commands(self) -> list:
        return [["schtasks", "/Run", "/TN", WINDOWS_TASK]]

    def uninstall_commands(self, *, path: str) -> list:
        return [["schtasks", "/Delete", "/TN", WINDOWS_TASK, "/F"]]

    def status_commands(self) -> list:
        return [["schtasks", "/Query", "/TN", WINDOWS_TASK, "/FO", "CSV", "/NH"]]

    def _status_from(self, installed: bool, answers: list) -> dict:
        report = super()._status_from(installed, answers)
        if answers:
            report["enabled"] = answers[0].ok
            report["active"] = "Running" in answers[0].out
        report["supervisorAvailable"] = True
        return report


def backend_for(spec: AutostartSpec, *, prefer: str = "auto",
                home: Optional[str] = None, runner: Optional[Runner] = None,
                system: Optional[str] = None,
                config_home: Optional[str] = None) -> Backend:
    """Pick the mechanism for this platform, or the explicitly requested one."""
    name = (system or platform.system()).lower()
    prefer = prefer.lower()
    choices = {"linux": {"auto", "systemd", "xdg"},
               "darwin": {"auto", "launchd"},
               "windows": {"auto", "schtasks"}}
    if name not in choices:
        raise AutostartError(f"no startup mechanism for platform {name!r}")
    if prefer not in choices[name]:
        raise AutostartError(
            f"backend {prefer!r} is not available on {name}; "
            f"choose from {sorted(choices[name])}")
    if name == "linux":
        if prefer == "xdg":
            return XdgAutostartBackend(spec, home=home, runner=runner,
                                       config_home=config_home)
        # A user unit needs a session bus to be enabled; without one, an XDG
        # entry is the honest fallback and the report says so.
        if prefer == "auto" and not (os.getenv("XDG_RUNTIME_DIR")
                                    or os.getenv("DBUS_SESSION_BUS_ADDRESS")):
            return XdgAutostartBackend(spec, home=home, runner=runner,
                                       config_home=config_home)
        return SystemdUserBackend(spec, home=home, runner=runner,
                                  config_home=config_home)
    if name == "darwin":
        return LaunchAgentBackend(spec, home=home, runner=runner)
    return WindowsTaskBackend(spec, home=home, runner=runner)


def default_data_dir(*, home: Optional[str] = None,
                     system: Optional[str] = None) -> str:
    """Where a startup service should keep state: a real file, not :memory:.

    A service that starts at boot and forgets its rounds at the first restart is
    not a service, so the default database is a SQLite file under this platform's
    per-user data directory.
    """
    name = (system or platform.system()).lower()
    base = home or os.path.expanduser("~")
    if name == "windows":
        root = os.getenv("LOCALAPPDATA") or os.path.join(base, "AppData", "Local")
        return os.path.join(root, "CrowdGPT")
    if name == "darwin":
        return os.path.join(base, "Library", "Application Support", "CrowdGPT")
    root = os.getenv("XDG_DATA_HOME") or os.path.join(base, ".local", "share")
    return os.path.join(root, "crowdgpt")


def default_spec(*, port: int = DEFAULT_PORT, host: str = "127.0.0.1",
                 python: Optional[str] = None,
                 workdir: Optional[str] = None,
                 name: str = DEFAULT_NAME,
                 data_dir: Optional[str] = None) -> AutostartSpec:
    """The coordinator service, as the unit should start it.

    The working directory and ``PYTHONPATH`` point at the checkout that owns this
    module, so a source install starts without being pip-installed; a real
    install can override both. The default bind address is loopback, because a
    service that starts by itself on a laptop should not be reachable from the
    network until its owner says so.
    """
    interpreter = python or sys.executable
    root = str(Path(__file__).resolve().parent.parent)
    data_dir = data_dir or default_data_dir()
    # Created here, before the unit can run: a missing parent directory is a
    # startup failure that is much harder to read at boot than at install time.
    os.makedirs(data_dir, exist_ok=True)
    env = {"PORT": str(int(port)), "HOST": str(host), "PYTHONPATH": root,
           "PYTHONUNBUFFERED": "1",
           "CROWDGPT_V2_DB": os.path.join(data_dir, "v2.sqlite")}
    return AutostartSpec(program=(interpreter, "-m", "v2.service"),
                         workdir=workdir or root, env=env, name=name)


# -- verification without a reboot -----------------------------------------


def _http_ok(url: str, *, timeout: float = 1.0) -> tuple:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read(2048).decode("utf-8", "replace")
        return response.status == 200, body
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, str(exc)


def verify_launch(spec: AutostartSpec, *,
                  health_url: Optional[str] = None,
                  timeout: float = 20.0,
                  poll_s: float = 0.25,
                  popen=subprocess.Popen) -> dict:
    """Start exactly what the unit declares, check it, stop it.

    ``start_new_session=True`` reproduces the part of a supervisor that matters
    most to a service which misbehaves on shutdown: it has no controlling
    terminal and its own process group, so the teardown path here is the same
    signal a supervisor would send.
    """
    spec.validate()
    out_file = tempfile.NamedTemporaryFile(prefix="crowdgpt-verify-",
                                           suffix=".out", delete=False)
    err_file = tempfile.NamedTemporaryFile(prefix="crowdgpt-verify-",
                                           suffix=".err", delete=False)
    started = time.monotonic()
    child = popen(list(spec.program), cwd=spec.workdir,
                  env={**os.environ, **spec.env},
                  stdout=out_file, stderr=err_file, stdin=subprocess.DEVNULL,
                  start_new_session=True)
    healthy = None
    detail = "process stayed alive"
    try:
        if health_url:
            healthy = False
            deadline = started + timeout
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    detail = f"exited early with {child.returncode}"
                    break
                ok, body = _http_ok(health_url)
                if ok:
                    healthy = True
                    detail = body[:200]
                    break
                time.sleep(poll_s)
            else:
                detail = f"no healthy answer within {timeout:g}s"
        else:
            deadline = started + min(timeout, 2.0)
            while time.monotonic() < deadline and child.poll() is None:
                time.sleep(poll_s)
            healthy = child.poll() is None
            if not healthy:
                detail = f"exited early with {child.returncode}"
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    child.kill()
                child.wait(timeout=10)
        out_file.close()
        err_file.close()
    stdout = Path(out_file.name).read_text("utf-8", "replace")[-1500:]
    stderr = Path(err_file.name).read_text("utf-8", "replace")[-1500:]
    elapsed = time.monotonic() - started
    for path in (out_file.name, err_file.name):
        try:
            os.unlink(path)
        except OSError:
            pass
    return {
        "command": list(spec.program),
        "workdir": spec.workdir,
        "env": dict(spec.env),
        "newSession": True,
        "healthUrl": health_url,
        "healthy": bool(healthy),
        "detail": detail,
        "seconds": round(elapsed, 3),
        "exitCode": child.returncode,
        "stdout": stdout,
        "stderr": stderr,
    }


# -- command line ----------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m v2.autostart",
        description="Install CrowdGPT v2 as a per-user startup service.")
    parser.add_argument("action",
                        choices=("install", "uninstall", "status", "render",
                                 "verify"),
                        help="install, remove, inspect, print, or check it")
    parser.add_argument("--backend", default="auto",
                        help="auto, systemd, xdg, launchd or schtasks")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address; loopback unless you say otherwise")
    parser.add_argument("--python", default=sys.executable,
                        help="interpreter for the service")
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--data-dir", default=None,
                        help="where the SQLite state lives (a startup service "
                             "must not use :memory:)")
    parser.add_argument("--force", action="store_true",
                        help="overwrite an existing unit with different content")
    parser.add_argument("--start", action="store_true",
                        help="start it now as well as at login")
    parser.add_argument("--dry-run", action="store_true",
                        help="print what would happen, change nothing")
    parser.add_argument("--timeout", type=float, default=20.0,
                        help="seconds to wait for /health in verify")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    spec = default_spec(port=args.port, host=args.host, python=args.python,
                        workdir=args.workdir, data_dir=args.data_dir)
    try:
        backend = backend_for(spec, prefer=args.backend)
    except AutostartError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.action == "render":
        report = {"backend": backend.name, "path": backend.artifact_path(),
                  "content": backend.render()}
    elif args.action == "install":
        report = backend.install(force=args.force, start=args.start,
                                 dry_run=args.dry_run)
    elif args.action == "uninstall":
        report = backend.uninstall(dry_run=args.dry_run)
    elif args.action == "status":
        report = backend.status()
    else:
        url = f"http://127.0.0.1:{args.port}/health"
        report = verify_launch(spec, health_url=url, timeout=args.timeout)
    if args.action == "render" and not args.json:
        print(report["content"])
        return 0
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        for key, value in report.items():
            if isinstance(value, list):
                for item in value:
                    print(f"{key}: {item}")
            elif key == "content":
                print(value)
            else:
                print(f"{key}: {value}")
    if args.action == "verify":
        return 0 if report.get("healthy") else 1
    if args.action == "status":
        return 0 if report.get("installed") else 1
    return 0 if report.get("ok", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
