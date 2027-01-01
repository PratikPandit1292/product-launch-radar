"""The one socket every LLM provider plugs into, and the rules for using it (M2, ADR-0004).

- `LLMClient`: what a provider adapter (Groq, later Gemini) must offer. The rest of the
  code only talks to this shape, so providers can be swapped or compared freely.
- `Pacer`: keeps calls at least `min_interval_s` apart, to stay under per-minute limits, also
  when several threads share a provider (M4, `parallel.calls_in_order()`).
- `call_with_backoff()`: what to do when a call fails. A short "slow down" is waited out;
  a long one (the free limit is used up) stops this provider for the run, because the
  project never pays and never sleeps for hours (NFR-06). Server errors get 2, 4, 8 s waits.
- `ask_until_valid()`: sends one request, checks the answer with a parser and, if it does
  not fit, sends the problems back, up to 3 times (FR-13). Shared by transcripts and
  comments.
- `Extractor`: one transcript piece through `ask_until_valid()` with the video form.
- `Failover`: main provider first, backup second (ADR-0004), for any kind of worker.

Failures raise an `LLMError`; the caller logs it and moves on (NFR-04).
"""

from __future__ import annotations

import copy
import logging
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

from launch_radar import prompts
from launch_radar.extraction import (
    Extraction,
    ExtractionFormatError,
    extraction_json_schema,
    parse_extraction,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")
W = TypeVar("W")

MAX_FORMAT_RETRIES = 3  # FR-13: up to 3 retries after the first answer
MAX_ATTEMPTS = 4  # tries per call when rate-limited or the server fails
MAX_WAIT_S = 60.0  # longer "wait" requests mean the free limit is used up
BACKOFF_BASE_S = 2.0  # server errors wait 2, 4, 8 s (plus up to 1 s of jitter)

Role = Literal["user", "assistant"]


@dataclass(frozen=True)
class Turn:
    """One message in the conversation after the system instructions."""

    role: Role
    text: str


@dataclass(frozen=True)
class LLMReply:
    """The model's raw answer, with the numbers step 4 compares providers on."""

    text: str
    provider: str
    model: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float


class LLMClient(Protocol):
    """A provider adapter. `complete` sends one request; it never retries by itself."""

    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def min_interval_s(self) -> float:
        """The smallest safe gap between calls on this provider's free tier."""
        ...

    def complete(self, system: str, turns: list[Turn], schema: dict[str, Any]) -> LLMReply: ...


# --- errors ------------------------------------------------------------------------
# Messages are built from status codes and short reasons only, never from the request,
# so an API key can never end up in an error, a traceback or a log.


class LLMError(Exception):
    """Base class: one LLM call or extraction failed."""


class RateLimitedError(LLMError):
    """The provider said "too many requests". `wait_s` is how long it asked us to wait."""

    def __init__(self, message: str, wait_s: float | None = None) -> None:
        super().__init__(message)
        self.wait_s = wait_s


class ProviderUnavailableError(LLMError):
    """A server error, timeout or network problem: worth trying again later."""


class LLMRequestError(LLMError):
    """The provider refused the request itself (bad key, too large): retrying won't help."""


class ProviderAuthError(LLMRequestError):
    """The API key was rejected: this provider is unusable for the whole run."""


class ProviderExhaustedError(LLMError):
    """The free limit is used up for now: stop using this provider for this run."""


class ExtractionFailedError(LLMError):
    """The answer still did not fit the form after all retries."""

    def __init__(self, source_id: str, problems: list[str], attempts: int) -> None:
        super().__init__(
            f"{source_id}: answer did not fit the form after {attempts} tries: "
            + "; ".join(problems)
        )
        self.source_id = source_id
        self.problems = problems
        self.attempts = attempts


# --- pacing and backoff ------------------------------------------------------------


class Pacer:
    """Waits, if needed, so calls start at least `min_interval_s` apart, in every thread.

    Threads that share a provider share its pacer and take turns at the gate. Nothing is held
    while a call is running. Two things keep other threads away from the provider:

    - `hold()`: a call was rate limited. No new call starts until it has tried again, and
      rate-limited calls try again in the order they were refused.
    - `close()`: the provider must not be used any more. Every waiting and later `wait()`
      raises that error instead of letting a call start.
    """

    def __init__(
        self,
        min_interval_s: float,
        timer: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval_s < 0:
            raise ValueError("min_interval_s must be at least 0")
        self.min_interval_s = min_interval_s
        self._timer = timer
        self._sleep = sleep
        self._last: float | None = None
        self._changed = threading.Condition()  # guards everything below, never held in a sleep
        self._at_gate = False  # a thread is sleeping out the gap before its start
        self._held: list[int] = []  # rate-limited calls that must go first, in order
        self._tickets = 0
        self._closed: LLMError | None = None

    def wait(self, ticket: int | None = None) -> None:
        """Return when a call may start. `ticket` comes from `hold()`, for a second try."""
        while True:
            with self._changed:
                self._changed.wait_for(
                    lambda: self._closed is not None
                    or (not self._at_gate and self._is_next(ticket))
                )
                if self._closed is not None:
                    raise copy.copy(self._closed)  # each thread raises its own
                self._at_gate = True
            rested = False
            try:
                if self._last is not None:
                    gap = self._timer() - self._last
                    if gap < self.min_interval_s:
                        self._sleep(self.min_interval_s - gap)
                rested = True
            finally:
                with self._changed:
                    self._at_gate = False
                    self._changed.notify_all()
                    # While this thread slept, a call may have been held or the pacer closed.
                    started = rested and self._closed is None and self._is_next(ticket)
                    if started:
                        self._last = self._timer()
                        if ticket in self._held:
                            self._held.remove(ticket)
            if started:
                return

    def _is_next(self, ticket: int | None) -> bool:
        return not self._held or self._held[0] == ticket

    def hold(self, ticket: int | None = None) -> int:
        """Keep new calls back until this rate-limited call has started again with the
        returned ticket, or given it up with `release()`."""
        with self._changed:
            if ticket is None:
                self._tickets += 1
                ticket = self._tickets
            self._held = sorted({*self._held, ticket})
            return ticket

    def release(self, ticket: int) -> None:
        with self._changed:
            if ticket in self._held:
                self._held.remove(ticket)
                self._changed.notify_all()

    def close(self, error: LLMError) -> None:
        """Let no call start any more; the first reason is kept."""
        with self._changed:
            if self._closed is None:
                self._closed = error
            self._changed.notify_all()


def call_with_backoff(
    client: LLMClient,
    system: str,
    turns: list[Turn],
    schema: dict[str, Any],
    *,
    pacer: Pacer | None = None,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
    max_attempts: int = MAX_ATTEMPTS,
    max_wait_s: float = MAX_WAIT_S,
) -> LLMReply:
    """One call, retried on rate limits and server errors; other errors are raised at once."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    ticket: int | None = None  # set while this call is rate limited, so it goes first
    try:
        for attempt in range(1, max_attempts + 1):
            if pacer is not None:
                pacer.wait(ticket)
            try:
                return client.complete(system, turns, schema)
            except RateLimitedError as exc:
                if exc.wait_s is not None and exc.wait_s > max_wait_s:
                    raise ProviderExhaustedError(
                        f"{client.provider}: free limit used up (asked to wait "
                        f"{exc.wait_s:.0f} s); not using it again in this run"
                    ) from None
                if attempt == max_attempts:
                    raise ProviderExhaustedError(
                        f"{client.provider}: still rate limited after {max_attempts} tries; "
                        "not using it again in this run"
                    ) from None
                if pacer is not None:
                    ticket = pacer.hold(ticket)
                delay = exc.wait_s if exc.wait_s is not None else _backoff(attempt, jitter)
                problem: LLMError = exc
            except ProviderUnavailableError as exc:
                if attempt == max_attempts:
                    raise
                delay = _backoff(attempt, jitter)
                problem = exc
            logger.warning(
                "%s; waiting %.1f s (try %d of %d)", problem, delay, attempt, max_attempts
            )
            sleep(delay)
    finally:
        if pacer is not None and ticket is not None:
            pacer.release(ticket)
    raise AssertionError("unreachable")  # pragma: no cover


def _backoff(attempt: int, jitter: Callable[[], float]) -> float:
    """2, 4, 8 ... seconds, plus a little randomness so retries don't line up."""
    return float(BACKOFF_BASE_S * 2 ** (attempt - 1) + jitter())


# --- asking until the answer fits ------------------------------------------------


def ask_until_valid(
    client: LLMClient,
    system: str,
    schema: dict[str, Any],
    user: str,
    parse: Callable[[str], T],
    *,
    source_id: str,
    pacer: Pacer | None = None,
    sleep: Callable[[float], None] = time.sleep,
    jitter: Callable[[], float] = random.random,
    max_format_retries: int = MAX_FORMAT_RETRIES,
) -> tuple[T, tuple[LLMReply, ...]]:
    """Ask once; if `parse` raises `ExtractionFormatError`, send its problems back and ask
    again, up to `max_format_retries` more times (FR-13). Returns the parsed answer and every
    reply it took; raises `ExtractionFailedError` if it never fits."""
    turns = [Turn("user", user)]
    replies: list[LLMReply] = []
    problems: list[str] = []
    for _ in range(1 + max_format_retries):
        reply = call_with_backoff(
            client, system, turns, schema, pacer=pacer, sleep=sleep, jitter=jitter
        )
        replies.append(reply)
        try:
            return parse(reply.text), tuple(replies)
        except ExtractionFormatError as exc:
            problems = exc.problems
            logger.warning(
                "%s: answer did not fit the form (try %d): %s",
                source_id,
                len(replies),
                "; ".join(problems),
            )
            turns = [
                *turns,
                Turn("assistant", reply.text),
                Turn("user", prompts.build_fix_prompt(problems)),
            ]
    raise ExtractionFailedError(source_id, problems, len(replies))


# --- main provider first, backup second (ADR-0004) --------------------------------


class AllProvidersDownError(LLMError):
    """Every provider is used up or has a rejected key: nothing more can be done this run."""


class CallsStoppedError(LLMError):
    """The run is stopping (Ctrl+C, a database error): no new call may start."""


@runtime_checkable
class Stoppable(Protocol):
    """A worker whose calls can be stopped: later ones raise `error` instead of starting."""

    def stop(self, error: LLMError) -> None: ...


class Failover(Generic[W]):
    """Runs a task with the first usable provider's worker (an `Extractor`, a comment
    classifier, ...). Tasks may run in several threads at once.

    - Free limit used up, or key rejected: that provider is not used again this run. Calls
      already sent to it may fail too, and then also move to the next provider; calls still
      waiting for their turn move without being sent.
    - Server problem (after its own retries): only this task moves to the next provider.
    - Answer never fits the form, or the request is refused: the error is raised (no failover).
    """

    def __init__(self, workers: Sequence[tuple[str, W]]) -> None:
        if not workers:
            raise ValueError("at least one provider is needed")
        self._workers = list(workers)
        self._down: dict[str, str] = {}
        self._lock = threading.Lock()  # guards `_down`; never held during a task

    def call(self, source_id: str, task: Callable[[W], T]) -> T:
        unavailable: ProviderUnavailableError | None = None
        for name, worker in self._workers:
            with self._lock:
                if name in self._down:
                    continue
            try:
                return task(worker)
            except (ProviderExhaustedError, ProviderAuthError) as exc:
                self._mark_down(name, worker, exc)
            except ProviderUnavailableError as exc:
                unavailable = exc
                logger.warning("%s: %s; trying the next provider for this task", source_id, exc)
        with self._lock:
            if len(self._down) == len(self._workers):
                raise AllProvidersDownError("; ".join(self._down[n] for n, _ in self._workers))
        assert unavailable is not None  # every provider was either down or unavailable
        raise unavailable

    def _mark_down(self, name: str, worker: W, error: LLMError) -> None:
        with self._lock:
            if name in self._down:
                return
            self._down[name] = str(error)
        if isinstance(worker, Stoppable):
            worker.stop(error)
        logger.warning("%s; not using %s again in this run", error, name)

    def stop(self) -> None:
        """Let no new call start, with any provider: the run is stopping."""
        for _, worker in self._workers:
            if isinstance(worker, Stoppable):
                worker.stop(CallsStoppedError("the run was stopped"))


# --- extraction --------------------------------------------------------------------


@dataclass(frozen=True)
class ExtractionOutcome:
    """A checked form plus every reply it took to get it (for logs and step 4)."""

    extraction: Extraction
    replies: tuple[LLMReply, ...] = field(default_factory=tuple)

    @property
    def attempts(self) -> int:
        return len(self.replies)

    @property
    def input_tokens(self) -> int:
        return sum(r.input_tokens or 0 for r in self.replies)

    @property
    def output_tokens(self) -> int:
        return sum(r.output_tokens or 0 for r in self.replies)

    @property
    def seconds(self) -> float:
        return sum(r.seconds for r in self.replies)


class Extractor:
    """Fills in the form for one piece of text with one provider (FR-13)."""

    def __init__(
        self,
        client: LLMClient,
        *,
        pacer: Pacer | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        timer: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
        max_format_retries: int = MAX_FORMAT_RETRIES,
        prompt_version: str = prompts.PROMPT_VERSION,
    ) -> None:
        if max_format_retries < 0:
            raise ValueError("max_format_retries must be at least 0")
        self._client = client
        self._pacer = pacer or Pacer(client.min_interval_s, timer=timer, sleep=sleep)
        self._clock = clock
        self._sleep = sleep
        self._jitter = jitter
        self._max_format_retries = max_format_retries
        self._schema = extraction_json_schema()
        self._system = prompts.build_system_prompt(self._schema, prompt_version)
        self._prompt_version = prompt_version

    def stop(self, error: LLMError) -> None:
        """Let no new call start: each raises `error` instead (`llm.Stoppable`)."""
        self._pacer.close(error)

    def extract(
        self,
        source_id: str,
        text: str,
        *,
        product: str = "",
        title: str = "",
        part: int = 1,
        parts: int = 1,
    ) -> ExtractionOutcome:
        """Return a checked form for `text`, or raise an `LLMError`.

        The evidence quotes are not checked here: the caller runs
        `extraction.check_evidence()` against the same text.
        """
        user = prompts.build_user_prompt(
            text, product=product, title=title, part=part, parts=parts
        )
        result, replies = ask_until_valid(
            self._client,
            self._system,
            self._schema,
            user,
            parse_extraction,
            source_id=source_id,
            pacer=self._pacer,
            sleep=self._sleep,
            jitter=self._jitter,
            max_format_retries=self._max_format_retries,
        )
        extraction = Extraction(
            source_type="video",
            source_id=source_id,
            result=result,
            model=f"{replies[-1].provider}:{replies[-1].model}",
            prompt_version=self._prompt_version,
            created_at=self._clock(),
        )
        return ExtractionOutcome(extraction, replies)
