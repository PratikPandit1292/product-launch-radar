import json
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime, time
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pytest

from launch_radar import windows_task
from launch_radar.windows_task import (
    NEVER_RUN,
    STILL_RUNNING,
    ScheduleError,
    WindowsTask,
    current_user,
    run_powershell,
    start_times,
    task_xml,
)

NOW = datetime(2027, 1, 15, 20, 0)
NS = "{http://schemas.microsoft.com/windows/2004/02/mit/task}"


class FakeWindows:
    def __init__(self, answer: str = "") -> None:
        self.answer = answer
        self.calls: list[tuple[str, dict[str, str]]] = []

    def __call__(self, script: str, values: Mapping[str, str]) -> str:
        self.calls.append((script, dict(values)))
        return self.answer


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project folder with an odd name, a .env and a Python."""
    folder = tmp_path / "it's R&D; 100%"
    folder.mkdir()
    (folder / ".env").write_text("")
    (folder / "pythonw.exe").write_text("")
    return folder


def texts(xml: str, tag: str) -> list[str | None]:
    root = ElementTree.fromstring(xml.encode("utf-16"))
    return [element.text for element in root.iter(NS + tag)]


def test_three_starts_an_evening_but_none_after_midnight() -> None:
    assert start_times(time(19, 0)) == (time(19, 0), time(21, 0), time(23, 0))
    assert start_times(time(21, 30)) == (time(21, 30), time(23, 30))
    assert start_times(time(23, 59)) == (time(23, 59),)


def test_a_start_already_past_today_begins_tomorrow() -> None:
    xml = task_xml(Path("p"), Path("w"), "PC\\me", time(19, 0), NOW)
    assert texts(xml, "StartBoundary") == [
        "2027-01-16T19:00:00", "2027-01-15T21:00:00", "2027-01-15T23:00:00"]


def test_the_task_catches_up_works_on_battery_and_needs_no_admin(project: Path) -> None:
    xml = task_xml(project, project / "pythonw.exe", "R&D\\me", time(19, 0), NOW)
    expected = {
        "StartWhenAvailable": "true", "DisallowStartIfOnBatteries": "false",
        "StopIfGoingOnBatteries": "false", "WakeToRun": "false",
        "MultipleInstancesPolicy": "IgnoreNew", "LogonType": "InteractiveToken",
        "RunLevel": "LeastPrivilege", "UserId": "R&D\\me",
        "Command": str(project / "pythonw.exe"), "Arguments": "-m launch_radar run",
        "WorkingDirectory": str(project)}
    assert {tag: texts(xml, tag) for tag in expected} == {t: [v] for t, v in expected.items()}


def test_turning_on_hands_over_the_xml_outside_the_script(project: Path) -> None:
    windows = FakeWindows()
    WindowsTask(windows).turn_on(
        project, time(19, 0), NOW, python=project / "pythonw.exe", user="PC\\me")
    [(script, values)] = windows.calls
    assert str(project) not in script
    assert texts(values["RADAR_XML"], "WorkingDirectory") == [str(project)]
    assert values["RADAR_TASK"] == "Product Launch Radar"


@pytest.mark.parametrize(("missing", "message"), [
    (".env", "no .env in"), ("pythonw.exe", "Activate the .venv")])
def test_a_task_that_could_not_work_is_not_made(
    project: Path, missing: str, message: str
) -> None:
    (project / missing).unlink()
    windows = FakeWindows()
    with pytest.raises(ScheduleError, match=message):
        WindowsTask(windows).turn_on(project, time(19, 0), NOW, python=project / "pythonw.exe")
    assert windows.calls == []


def test_turning_off_says_whether_there_was_a_task() -> None:
    assert WindowsTask(FakeWindows("true")).turn_off()
    assert not WindowsTask(FakeWindows("false")).turn_off()


def answer(**changes: Any) -> str:
    return json.dumps({
        "enabled": True, "folder": "D:\\radar", "next": "2027-01-16T19:00:00",
        "starts": ["2027-01-15T21:00:00", "2027-01-16T19:00:00"],
        "last": "2027-01-15T21:00:03", "result": 0, **changes})


def test_status_reads_the_answer_of_windows() -> None:
    status = WindowsTask(FakeWindows(answer())).status()
    assert status is not None
    assert status.starts == (time(19, 0), time(21, 0))
    assert status.next_start == datetime(2027, 1, 16, 19, 0)
    assert status.last_start == datetime(2027, 1, 15, 21, 0, 3)
    assert status.result_text() == "ok"
    assert WindowsTask(FakeWindows("null")).status() is None


def test_status_before_the_first_start_hides_the_date_windows_makes_up() -> None:
    status = WindowsTask(
        FakeWindows(answer(result=NEVER_RUN, last="1999-11-30T00:00:00", next=""))).status()
    assert status is not None
    assert (status.last_start, status.next_start) == (None, None)
    assert status.result_text() == "not started yet"


@pytest.mark.parametrize(("code", "text"), [
    (1, "failed"), (2, "could not start"), (STILL_RUNNING, "running now"),
    (3221225786, "ended by Windows (code 3221225786)")])
def test_results_are_explained(code: int, text: str) -> None:
    status = WindowsTask(FakeWindows(answer(result=code))).status()
    assert status is not None
    assert text in status.result_text()


@pytest.mark.parametrize("text", ["", "{}", "not json"])
def test_an_unreadable_answer_is_one_line(text: str) -> None:
    with pytest.raises(ScheduleError, match="could not be read"):
        WindowsTask(FakeWindows(text)).status()


def test_current_user() -> None:
    assert current_user({"USERDOMAIN": "PC", "USERNAME": "me"}) == "PC\\me"


# --- the PowerShell call itself, with a fake process -----------------------------------


def fake_process(monkeypatch: pytest.MonkeyPatch, result: Any) -> list[dict[str, Any]]:
    seen: list[dict[str, Any]] = []

    def run(command: list[str], **options: Any) -> Any:
        seen.append({"command": command, **options})
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(windows_task.subprocess, "run", run)
    return seen


def test_powershell_gets_values_as_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = fake_process(monkeypatch, subprocess.CompletedProcess([], 0, " true \n", ""))
    assert run_powershell("'x'", {"RADAR_TASK": "T"}) == "true"
    assert seen[0]["env"]["RADAR_TASK"] == "T"
    assert seen[0]["command"][0] == "powershell"


@pytest.mark.parametrize(("result", "message"), [
    (subprocess.CompletedProcess([], 1, "", "\nAccess is denied.\nAt line:1\n"),
     "Windows refused: Access is denied."),
    (subprocess.CompletedProcess([], 1, "", ""), "no reason given"),
    (subprocess.TimeoutExpired("powershell", 60), "could not ask Windows"),
    (FileNotFoundError(), "could not ask Windows")])
def test_powershell_problems_are_one_line(
    monkeypatch: pytest.MonkeyPatch, result: Any, message: str
) -> None:
    fake_process(monkeypatch, result)
    with pytest.raises(ScheduleError, match=message) as error:
        run_powershell("'x'", {})
    assert "\n" not in str(error.value)


def test_other_systems_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(ScheduleError, match="needs Windows"):
        run_powershell("'x'", {})
