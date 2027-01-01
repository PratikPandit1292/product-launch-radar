"""The Windows task that starts `launch-radar run` every evening (D3, D11).

The task runs as the signed-in user, so it needs no admin rights and no saved password, and it
only starts while that user is signed in. A start that was missed because the laptop was off or
asleep happens soon after it is back. The later starts of an evening are second tries:
`launch-radar run` does nothing when nothing is left to do.

Everything Windows needs is one XML text made here; PowerShell only hands it over. Values reach
PowerShell through environment variables, never inside the script, so a folder name with a
quote in it cannot break or change a command.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path
from xml.sax.saxutils import escape

TASK_NAME = "Product Launch Radar"
DEFAULT_START = time(19, 0)
RETRY_HOURS = (0, 2, 4)  # the first start and the second tries after it
POWERSHELL_TIMEOUT_S = 60

NEVER_RUN = 267011  # Windows' own codes for a task's last result
STILL_RUNNING = 267009

_REGISTER = """
Register-ScheduledTask -TaskName $env:RADAR_TASK -Xml $env:RADAR_XML -Force | Out-Null
"""
_REMOVE = """
if (Get-ScheduledTask | Where-Object TaskName -eq $env:RADAR_TASK) {
    Unregister-ScheduledTask -TaskName $env:RADAR_TASK -Confirm:$false
    'true'
} else { 'false' }
"""
_STATUS = """
$task = Get-ScheduledTask | Where-Object TaskName -eq $env:RADAR_TASK | Select-Object -First 1
if (-not $task) { 'null'; exit 0 }
$info = $task | Get-ScheduledTaskInfo
function Format-Time($time) { if ($time) { $time.ToString('yyyy-MM-ddTHH:mm:ss') } else { '' } }
ConvertTo-Json -Compress @{
    enabled = ($task.State -ne 'Disabled')
    folder = [string]$task.Actions[0].WorkingDirectory
    starts = @($task.Triggers | ForEach-Object { [string]$_.StartBoundary })
    next = (Format-Time $info.NextRunTime)
    last = (Format-Time $info.LastRunTime)
    result = [long]$info.LastTaskResult
}
"""

# Runs a script with these extra environment variables and returns what it printed.
RunScript = Callable[[str, Mapping[str, str]], str]


class ScheduleError(Exception):
    """A plain, one-line message."""


@dataclass(frozen=True)
class TaskStatus:
    enabled: bool
    folder: Path
    starts: tuple[time, ...]
    next_start: datetime | None  # in the laptop's own time, like Windows shows it
    last_start: datetime | None
    last_result: int

    def result_text(self) -> str:
        """The exit codes are those of `launch-radar run` (see `cli`)."""
        return {
            0: "ok", 1: "failed, tried again at the next start",
            2: "could not start: a key or the database address is missing in .env",
            NEVER_RUN: "not started yet", STILL_RUNNING: "running now",
        }.get(self.last_result, f"ended by Windows (code {self.last_result})")


def run_powershell(script: str, values: Mapping[str, str]) -> str:
    if sys.platform != "win32":
        raise ScheduleError("the schedule uses Windows Task Scheduler, so it needs Windows")
    setup = ("$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'; "
             "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n")
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", setup + script],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=POWERSHELL_TIMEOUT_S, env={**os.environ, **values}, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ScheduleError(f"could not ask Windows ({type(exc).__name__})") from None
    if done.returncode != 0:
        reason = next((line.strip() for line in done.stderr.splitlines() if line.strip()), "")
        raise ScheduleError(f"Windows refused: {reason or 'no reason given'}")
    return done.stdout.strip()


def start_times(first: time) -> tuple[time, ...]:
    """The starts of one evening. A try after midnight would count as the next day, so it
    is left out."""
    hours = [first.hour + hour for hour in RETRY_HOURS]
    return tuple(time(hour, first.minute) for hour in hours if hour < 24)


def task_xml(folder: Path, python: Path, user: str, first: time, now: datetime) -> str:
    """The task as Windows wants it. `now` is the laptop's own time without a zone."""
    triggers = ""
    for start in start_times(first):
        begin = datetime.combine(now.date(), start)
        if begin <= now:
            begin += timedelta(days=1)  # Windows must not see it as a start it missed
        triggers += (
            f"<CalendarTrigger><StartBoundary>{begin.isoformat()}</StartBoundary>"
            "<ScheduleByDay><DaysInterval>1</DaysInterval></ScheduleByDay></CalendarTrigger>")
    return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Starts "launch-radar run", which does what is due today.</Description>
  </RegistrationInfo>
  <Triggers>{triggers}</Triggers>
  <Principals>
    <Principal id="Author">
      <UserId>{escape(user)}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>LeastPrivilege</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <WakeToRun>false</WakeToRun>
    <ExecutionTimeLimit>PT2H</ExecutionTimeLimit>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{escape(str(python))}</Command>
      <Arguments>-m launch_radar run</Arguments>
      <WorkingDirectory>{escape(str(folder))}</WorkingDirectory>
    </Exec>
  </Actions>
</Task>
"""


def windowless_python() -> Path:
    """pythonw.exe beside the Python in use: no black window every evening."""
    return Path(sys.executable).with_name("pythonw.exe")


def current_user(env: Mapping[str, str] = os.environ) -> str:
    return f"{env.get('USERDOMAIN', '.')}\\{env.get('USERNAME', '')}"


class WindowsTask:
    def __init__(self, run_script: RunScript = run_powershell, name: str = TASK_NAME) -> None:
        self._run_script = run_script
        self._name = name

    def turn_on(
        self, folder: Path, first: time, now: datetime, *,
        python: Path | None = None, user: str | None = None,
    ) -> None:
        """Make the task, or replace it. `folder` must hold `.env`: the task does not know
        keys that were only typed into a terminal."""
        python = python or windowless_python()
        if not (folder / ".env").is_file():
            raise ScheduleError(f"no .env in {folder}. Run this in the project folder")
        if not python.is_file():
            raise ScheduleError(f"{python} is missing. Activate the .venv first")
        xml = task_xml(folder, python, user or current_user(), first, now)
        self._run_script(_REGISTER, {"RADAR_TASK": self._name, "RADAR_XML": xml})

    def turn_off(self) -> bool:
        """Remove the task. False if there was none."""
        return self._run_script(_REMOVE, {"RADAR_TASK": self._name}) == "true"

    def status(self) -> TaskStatus | None:
        answer = self._run_script(_STATUS, {"RADAR_TASK": self._name})
        try:
            data = json.loads(answer)
            if data is None:
                return None
            result = int(data["result"])
            return TaskStatus(
                bool(data["enabled"]), Path(data["folder"]),
                tuple(sorted(datetime.fromisoformat(s).time() for s in data["starts"])),
                _time(data["next"]), None if result == NEVER_RUN else _time(data["last"]),
                result)
        except (ValueError, KeyError, TypeError):
            raise ScheduleError("Windows gave an answer that could not be read") from None


def _time(text: str) -> datetime | None:
    return datetime.fromisoformat(text) if text else None
