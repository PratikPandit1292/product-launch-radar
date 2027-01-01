"""`launch-radar run`: everything that is due today, for every watched product.

Windows Task Scheduler starts it every evening, and twice more in case the first try failed.
Each start asks the database what is still to do, so an extra start costs nothing and a failed
or interrupted one is picked up where it stopped.

Per product: collect -> extract -> comments -> topics -> totals -> report. A step that fails
ends that product until the next start, so a report is never written from half the data; the
other products still run (NFR-04).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Protocol

from launch_radar.run_calendar import LATE_REPORT_DAYS, collection_due, report_due
from launch_radar.window import WINDOW_DAYS, WatchedProduct, Window

logger = logging.getLogger(__name__)

# What the steps return; the same numbers as the exit codes of the commands.
DONE = 0
NOTHING_YET = 2  # topics, totals and report: nothing is analysed yet, e.g. no video was found

Step = Callable[[str], int]  # takes the product name


@dataclass(frozen=True)
class Done:
    """What the database says about a product's monitoring."""

    last_run: datetime | None = None  # the start of its newest good monitoring run
    analysed: bool = False  # all analysis steps finished after that run
    last_report: datetime | None = None  # the newest finished scheduled report


class DailyStore(Protocol):
    def load_products(self) -> list[WatchedProduct]: ...
    def complete_product(self, product: str) -> None: ...
    def load_done(self, product: str) -> Done: ...
    def mark_analysed(self, product: str, run: datetime, at: datetime) -> None: ...
    def mark_reported(self, product: str, run: datetime, at: datetime) -> None: ...


@dataclass(frozen=True)
class Steps:
    collect: Step
    extract: Step
    comments: Step
    topics: Step
    totals: Step
    report: Step

    def analysis(self) -> tuple[tuple[str, Step], ...]:
        return (("extract", self.extract), ("comments", self.comments),
                ("topics", self.topics), ("totals", self.totals))


@dataclass(frozen=True)
class Todo:
    """What is due for one product; the numbers are planned days of its window."""

    collect: int | None = None
    analyse: bool = False
    report: int | None = None

    def __bool__(self) -> bool:
        return self.collect is not None or self.analyse or self.report is not None

    def __str__(self) -> str:
        parts = []
        if self.collect is not None:
            parts.append(f"collect (day {self.collect})")
        if self.analyse:
            parts.append("analyse")
        if self.report is not None:
            final = ", final" if self.report == WINDOW_DAYS else ""
            parts.append(f"report (day {self.report}{final})")
        return ", ".join(parts) or "nothing to do"


def what_is_due(window: Window, today: date, done: Done) -> Todo:
    collect = collection_due(window, today, done.last_run)
    if collect is None and done.last_run is None:
        return Todo()  # never collected, so there is nothing to analyse or report
    if today > window.end + timedelta(days=LATE_REPORT_DAYS):
        return Todo()
    return Todo(collect, collect is not None or not done.analysed,
                report_due(window, today, done.last_report))


def due_products(
    store: DailyStore, today: date
) -> list[tuple[WatchedProduct, Window, Todo]]:
    """Every product with a window, and what is due for it. Changes nothing."""
    return [(p, p.window, what_is_due(p.window, today, store.load_done(p.name)))
            for p in store.load_products() if p.window is not None]


class DailyRun:
    def __init__(
        self,
        store: DailyStore,
        steps: Steps,
        *,
        progress: Callable[[str], None] = lambda line: None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        timer: Callable[[], float] = time.monotonic,
        interrupted: Callable[[], bool] = lambda: False,
    ) -> None:
        self._store = store
        self._steps = steps
        self._progress = progress
        self._clock = clock
        self._timer = timer
        self._interrupted = interrupted

    def run(
        self, products: Sequence[tuple[WatchedProduct, Window, Todo]], today: date
    ) -> list[str]:
        """Do what is due. Returns the names of the products that have to be tried again."""
        failed: list[str] = []
        for product, window, todo in products:
            self._progress(f"=== {product.name}: {todo} ===")
            try:
                if window.phase(today) == "over" and not product.completed:
                    self._store.complete_product(product.name)  # FR-21
                ok = self._run_product(product.name, todo)
            except Exception:
                logger.exception("%s stopped on an unexpected error", product.name)
                ok = False
            if not ok:
                failed.append(product.name)
            if self._interrupted():
                break
        return failed

    def _run_product(self, name: str, todo: Todo) -> bool:
        if not todo:
            return True
        if todo.collect is not None and self._step("collect", self._steps.collect, name) != DONE:
            return False
        run = self._store.load_done(name).last_run
        if run is None:
            logger.error("The collection run of %s is not in the database", name)
            return False
        if todo.analyse:
            for label, step in self._steps.analysis():
                code = self._step(label, step, name)
                if code == NOTHING_YET and label in ("topics", "totals"):
                    self._progress("Nothing is analysed yet, so there are no topics to count.")
                    break
                if code != DONE:
                    return False
            self._store.mark_analysed(name, run, self._clock())
        if todo.report is not None:
            code = self._step("report", self._steps.report, name)
            if code == NOTHING_YET:
                self._progress("Nothing to report yet.")
            elif code != DONE:
                return False
            else:
                self._store.mark_reported(name, run, self._clock())
        return True

    def _step(self, label: str, step: Step, name: str) -> int:
        """One step, with its time in the log (NFR-09)."""
        self._progress(f"--- {label}")
        began = self._timer()
        code = step(name)
        if self._interrupted():
            code = code or 1
        result = {DONE: "done", NOTHING_YET: "nothing to do"}.get(code, "failed")
        self._progress(f"--- {label}: {result} in {self._timer() - began:.0f} s")
        return code
