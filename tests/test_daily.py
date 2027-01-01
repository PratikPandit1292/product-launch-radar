from dataclasses import fields, replace
from datetime import UTC, date, datetime, timedelta

import pytest

from launch_radar.daily import (
    DONE,
    NOTHING_YET,
    DailyRun,
    Done,
    Step,
    Steps,
    Todo,
    due_products,
    what_is_due,
)
from launch_radar.run_calendar import COLLECTION_DAYS, REPORT_DAYS
from launch_radar.window import WatchedProduct, Window

WINDOW = Window.from_launch(date(2027, 1, 15))
ANALYSIS = ["extract", "comments", "topics", "totals"]
EVERYTHING = ["collect", *ANALYSIS, "report"]


def day(number: int) -> date:
    return WINDOW.start + timedelta(days=number - 1)


def evening(number: int) -> datetime:
    d = day(number)
    return datetime(d.year, d.month, d.day, 19).astimezone(UTC)


class Laptop:
    """A fake database plus fake steps; `codes` says what a step returns (default: done)."""

    def __init__(self, *names: str) -> None:
        self.products = [WatchedProduct(n, (), WINDOW) for n in names or ("Phone X",)]
        self.done: dict[str, Done] = {}
        self.codes: dict[str, int | Exception] = {}
        self.calls: list[str] = []
        self.lines: list[str] = []
        self.today = 1
        self.ctrl_c_at = ""

    def load_products(self) -> list[WatchedProduct]:
        return self.products

    def complete_product(self, product: str) -> None:
        self.products = [replace(p, completed=p.completed or p.name == product)
                         for p in self.products]

    def load_done(self, product: str) -> Done:
        return self.done.get(product, Done())

    def mark_analysed(self, product: str, run: datetime, at: datetime) -> None:
        assert run == self.done[product].last_run
        self.done[product] = replace(self.done[product], analysed=True)

    def mark_reported(self, product: str, run: datetime, at: datetime) -> None:
        assert run == self.done[product].last_run
        self.done[product] = replace(self.done[product], last_report=at)

    def _step(self, label: str) -> Step:
        def step(product: str) -> int:
            self.calls.append(label if len(self.products) == 1 else f"{product}:{label}")
            code = self.codes.get(f"{product}:{label}", self.codes.get(label, DONE))
            if isinstance(code, Exception):
                raise code
            if label == "collect" and code == DONE:
                self.done[product] = Done(
                    evening(self.today), False, self.load_done(product).last_report)
            return code

        return step

    def start(self, number: int) -> list[str]:
        """One start of `launch-radar run` on that day. Returns the steps that ran."""
        self.today, self.calls = number, []
        daily = DailyRun(
            self, Steps(*(self._step(f.name) for f in fields(Steps))),
            progress=self.lines.append, clock=lambda: evening(number), timer=lambda: 0.0,
            interrupted=lambda: bool(self.ctrl_c_at) and self.ctrl_c_at in self.calls)
        self.failed = daily.run(due_products(self, day(number)), day(number))
        return self.calls


def test_28_days_follow_the_plan_and_extra_starts_do_nothing() -> None:
    laptop = Laptop()
    collected, reported = [], []
    for number in range(-2, 50):
        steps = list(laptop.start(number))
        assert steps[:5] in ([], ["collect", *ANALYSIS])
        if "collect" in steps:
            collected.append(number)
        if "report" in steps:
            reported.append(number)
        assert laptop.start(number) == []  # the second try of the same evening
    assert (tuple(collected), tuple(reported)) == (COLLECTION_DAYS, REPORT_DAYS)
    assert laptop.products[0].completed


def test_a_failed_collection_is_tried_again_and_nothing_else_runs() -> None:
    laptop = Laptop()
    laptop.codes["collect"] = 1
    assert laptop.start(7) == ["collect"]
    assert laptop.failed == ["Phone X"]
    laptop.codes.clear()
    assert laptop.start(7) == EVERYTHING
    assert laptop.failed == []


@pytest.mark.parametrize("step", ANALYSIS)
def test_unfinished_analysis_goes_on_without_collecting_again(step: str) -> None:
    laptop = Laptop()
    laptop.codes[step] = 1
    assert laptop.start(7)[-1] == step  # no report from half the data
    laptop.codes.clear()
    assert laptop.start(8) == [*ANALYSIS, "report"]


def test_an_unfinished_report_is_written_again() -> None:
    laptop = Laptop()
    laptop.codes["report"] = 1
    assert laptop.start(7) == EVERYTHING
    laptop.codes.clear()
    assert laptop.start(7) == ["report"]
    assert laptop.start(7) == []


def test_a_missed_day_28_gives_a_final_report_but_no_collection() -> None:
    laptop = Laptop()
    laptop.start(25)
    assert laptop.start(31) == ["report"]
    assert laptop.products[0].completed
    assert laptop.start(32) == []


def test_old_unfinished_work_is_given_up_a_week_after_the_window() -> None:
    assert what_is_due(WINDOW, day(35), Done(evening(28))) == Todo(None, True, 28)
    assert not what_is_due(WINDOW, day(36), Done(evening(28)))


def test_a_product_that_was_never_collected_gets_no_report() -> None:
    laptop = Laptop()
    assert laptop.start(30) == []
    assert laptop.products[0].completed


def test_no_videos_on_launch_day_is_not_a_failure() -> None:
    laptop = Laptop()
    laptop.codes["topics"] = NOTHING_YET
    assert laptop.start(1) == ["collect", "extract", "comments", "topics"]
    assert laptop.failed == []
    assert laptop.start(1) == []


def test_an_empty_report_is_not_marked_as_written() -> None:
    laptop = Laptop()
    laptop.codes["report"] = NOTHING_YET
    laptop.start(7)
    assert laptop.failed == []
    assert laptop.done["Phone X"].last_report is None


@pytest.mark.parametrize("step", ["extract", "comments"])
def test_a_usage_error_in_the_reading_steps_is_a_failure(step: str) -> None:
    laptop = Laptop()
    laptop.codes[step] = NOTHING_YET
    laptop.start(1)
    assert laptop.failed == ["Phone X"]


@pytest.mark.parametrize("trouble", [1, RuntimeError("bug")])
def test_one_failed_product_does_not_stop_the_others(trouble: int | Exception) -> None:
    laptop = Laptop("Phone X", "Car Y")
    laptop.codes["Phone X:extract"] = trouble
    laptop.start(1)
    assert laptop.failed == ["Phone X"]
    assert laptop.calls[-1] == "Car Y:totals"


def test_ctrl_c_stops_the_whole_run_and_the_step_counts_as_unfinished() -> None:
    laptop = Laptop("Phone X", "Car Y")
    laptop.ctrl_c_at = "Phone X:totals"
    laptop.start(1)
    assert laptop.calls[-1] == "Phone X:totals"
    assert not laptop.done["Phone X"].analysed


def test_a_run_missing_from_the_database_is_a_failure() -> None:
    laptop = Laptop()
    store_nothing = Steps(*(lambda product: DONE for _ in fields(Steps)))
    assert DailyRun(laptop, store_nothing).run(
        due_products(laptop, day(1)), day(1)) == ["Phone X"]


def test_products_without_a_window_are_left_out() -> None:
    laptop = Laptop()
    laptop.products = [WatchedProduct("iPhone 17")]
    assert due_products(laptop, day(1)) == []


def test_the_plan_is_readable_and_step_times_are_logged() -> None:
    assert str(Todo(28, True, 28)) == "collect (day 28), analyse, report (day 28, final)"
    assert str(Todo()) == "nothing to do"
    laptop = Laptop()
    laptop.start(1)
    assert "--- extract: done in 0 s" in laptop.lines
