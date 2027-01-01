"""Run LLM calls side by side and hand the results back in order (M4, NFR-01).

An LLM call is mostly waiting for the answer, so a few can wait at the same time. This does
not send more calls a minute than the free tier allows: `llm.Pacer` still spaces the starts.

`calls_in_order()` is used by the pipelines that make many calls (transcript pieces, comment
batches, topic cards):

- Only the calls run in threads. Results come back to the main thread, in the order the calls
  were given and not the order they finished, so saving to the database, counting and
  progress lines stay on the main thread and look the same on every run.
- At most `workers` calls run at once, and at most `2 * workers` are started and not yet
  handed back, so a run that stops wastes few calls. One worker works exactly like a plain
  loop: the next call starts only when the next result is asked for.
- Leaving the block early (Ctrl+C, a database error) calls `stop`, which must make sure no new
  call starts, and does not wait for the calls already sent. That is why plain daemon threads
  are used: Python waits for `ThreadPoolExecutor` threads before it exits, up to 90 s here.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, wait
from contextlib import contextmanager
from threading import Thread
from typing import TypeVar

T = TypeVar("T")

# Gemini allows a start every 4 s and mostly answers in 5 to 15 s, so 4 calls keep it busy.
LLM_WORKERS = 4
POLL_S = 0.2  # on Windows, Ctrl+C is only noticed between waits


def _start(task: Callable[[], T]) -> Future[T]:
    future: Future[T] = Future()

    def work() -> None:
        try:
            result = task()
        except BaseException as exc:  # handed to the main thread by `future.result()`
            future.set_exception(exc)
        else:
            future.set_result(result)

    Thread(target=work, name="llm-call", daemon=True).start()
    return future


def _in_order(
    tasks: Iterator[Callable[[], T]], workers: int, started: deque[Future[T]]
) -> Iterator[Future[T]]:
    ahead = 1 if workers == 1 else 2 * workers
    more = True
    while True:
        running = [f for f in started if not f.done()]
        while more and len(running) < workers and len(started) < ahead:
            task = next(tasks, None)
            if task is None:
                more = False
            else:
                started.append(_start(task))
                running.append(started[-1])
        if not started:
            return
        if started[0].done():
            yield started.popleft()
        else:
            wait(running, timeout=POLL_S, return_when=FIRST_COMPLETED)


@contextmanager
def calls_in_order(
    tasks: Iterable[Callable[[], T]],
    *,
    workers: int = LLM_WORKERS,
    stop: Callable[[], None] = lambda: None,
) -> Iterator[Iterator[Future[T]]]:
    """Run `tasks` in up to `workers` threads; gives their finished futures in task order.

    A task's own error is raised by `result()` and never affects the others.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    started: deque[Future[T]] = deque()
    finished = False
    try:
        yield _in_order(iter(tasks), workers, started)
        finished = not started  # every result was handed back
    finally:
        if not finished:
            stop()
