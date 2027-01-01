import _thread
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial

import pytest

from launch_radar.parallel import LLM_WORKERS, calls_in_order


def numbers(count: int, pulled: list[int]) -> Iterator[Callable[[], int]]:
    for n in range(count):
        pulled.append(n)
        yield partial(int, n)


def test_results_come_back_in_task_order_from_overlapping_calls() -> None:
    finished = [threading.Event() for _ in range(LLM_WORKERS)]

    def task(n: int) -> int:
        if n + 1 < LLM_WORKERS:
            assert finished[n + 1].wait(10)  # the later call must run at the same time
        finished[n].set()
        return n

    with calls_in_order([partial(task, n) for n in range(LLM_WORKERS)]) as results:
        assert [f.result() for f in results] == list(range(LLM_WORKERS))


def test_one_worker_is_a_plain_loop() -> None:
    pulled: list[int] = []
    with calls_in_order(numbers(3, pulled), workers=1) as results:
        for n in range(3):
            assert next(results).result() == n
            assert pulled == list(range(n + 1))  # nothing is started ahead
        assert next(results, None) is None


def test_few_calls_are_started_ahead() -> None:
    pulled: list[int] = []
    running: list[int] = []
    most: list[int] = []
    lock = threading.Lock()

    def counted(task: Callable[[], int]) -> Callable[[], int]:
        def call() -> int:
            with lock:
                running.append(1)
                most.append(len(running))
            time.sleep(0.001)
            with lock:
                running.pop()
            return task()

        return call

    with calls_in_order((counted(t) for t in numbers(40, pulled)), workers=3) as results:
        for n, done in enumerate(results):
            assert done.result() == n
            assert len(pulled) <= n + 6
    assert max(most) <= 3


def test_an_error_belongs_to_its_own_call() -> None:
    def fail() -> int:
        raise ValueError("broken")

    stopped: list[bool] = []
    with calls_in_order([lambda: 1, fail, lambda: 3],
                        stop=lambda: stopped.append(True)) as results:
        first, second, third = results
    assert (first.result(), third.result()) == (1, 3)
    with pytest.raises(ValueError, match="broken"):
        second.result()
    assert stopped == []  # everything was handed back


def test_no_tasks_and_bad_worker_count() -> None:
    none: list[Callable[[], int]] = []
    with calls_in_order(none) as results:
        assert list(results) == []
    with pytest.raises(ValueError), calls_in_order(none, workers=0):
        pass


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_leaving_early_stops_without_waiting(error: type[BaseException]) -> None:
    release = threading.Event()
    stopped: list[bool] = []
    tasks = [lambda: True, *[lambda: release.wait(30)] * 20]
    began = time.monotonic()
    with pytest.raises(error):
        with calls_in_order(tasks, stop=lambda: stopped.append(True)) as results:
            next(results)
            raise error
    assert time.monotonic() - began < 10
    assert stopped == [True]
    release.set()


def test_ctrl_c_is_noticed_while_waiting_for_an_answer() -> None:
    release = threading.Event()

    def task() -> None:
        _thread.interrupt_main()  # what Ctrl+C does
        release.wait(30)

    with pytest.raises(KeyboardInterrupt), calls_in_order([task]) as results:
        next(results)
    release.set()


def test_the_program_exits_without_waiting_for_a_call() -> None:
    code = (
        "import _thread, time\n"
        "from launch_radar.parallel import calls_in_order\n"
        "try:\n"
        "    with calls_in_order([lambda: (_thread.interrupt_main(), time.sleep(60))]) as r:\n"
        "        next(r)\n"
        "except KeyboardInterrupt:\n"
        "    print('stopped')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert (done.returncode, done.stdout.strip()) == (0, "stopped")
