"""The one socket every LLM provider plugs into, and the rules for using it (M2, ADR-0004).

- `LLMClient`: what a provider adapter (Groq, later Gemini) must offer. The rest of the
  code only talks to this shape, so providers can be swapped or compared freely.
- `Pacer`: keeps calls at least `min_interval_s` apart, to stay under per-minute limits.
- `call_with_backoff()`: what to do when a call fails. A short "slow down" is waited out;
  a long one (the free limit is used up) stops this provider for the run, because the
  project never pays and never sleeps for hours (NFR-06). Server errors get 2, 4, 8 s waits.
- `Extractor`: sends one piece of text, checks the answer against the form and, if it does
  not fit, sends the problems back, up to 3 times (FR-13).

Failures raise an `LLMError`; the caller logs it and moves on (NFR-04).
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol

from launch_radar import prompts
from launch_radar.extraction import (
    Extraction,
    ExtractionFormatError,
    extraction_json_schema,
    parse_extraction,
)

logger = logging.getLogger(__name__)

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
    """Waits, if needed, so calls start at least `min_interval_s` apart."""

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

    def wait(self) -> None:
        if self._last is not None:
            gap = self._timer() - self._last
            if gap < self.min_interval_s:
                self._sleep(self.min_interval_s - gap)
        self._last = self._timer()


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
    for attempt in range(1, max_attempts + 1):
        if pacer is not None:
            pacer.wait()
        try:
            return client.complete(system, turns, schema)
        except RateLimitedError as exc:
            if exc.wait_s is not None and exc.wait_s > max_wait_s:
                raise ProviderExhaustedError(
                    f"{client.provider}: free limit used up (asked to wait {exc.wait_s:.0f} s); "
                    "not using it again in this run"
                ) from None
            if attempt == max_attempts:
                raise ProviderExhaustedError(
                    f"{client.provider}: still rate limited after {max_attempts} tries; "
                    "not using it again in this run"
                ) from None
            delay = exc.wait_s if exc.wait_s is not None else _backoff(attempt, jitter)
            logger.warning("%s; waiting %.1f s (try %d of %d)", exc, delay, attempt, max_attempts)
        except ProviderUnavailableError as exc:
            if attempt == max_attempts:
                raise
            delay = _backoff(attempt, jitter)
            logger.warning("%s; waiting %.1f s (try %d of %d)", exc, delay, attempt, max_attempts)
        sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover


def _backoff(attempt: int, jitter: Callable[[], float]) -> float:
    """2, 4, 8 ... seconds, plus a little randomness so retries don't line up."""
    return float(BACKOFF_BASE_S * 2 ** (attempt - 1) + jitter())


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
        turns = [
            Turn(
                "user",
                prompts.build_user_prompt(
                    text, product=product, title=title, part=part, parts=parts
                ),
            )
        ]
        replies: list[LLMReply] = []
        problems: list[str] = []
        for _ in range(1 + self._max_format_retries):
            reply = call_with_backoff(
                self._client,
                self._system,
                turns,
                self._schema,
                pacer=self._pacer,
                sleep=self._sleep,
                jitter=self._jitter,
            )
            replies.append(reply)
            try:
                result = parse_extraction(reply.text)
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
                continue
            extraction = Extraction(
                source_type="video",
                source_id=source_id,
                result=result,
                model=f"{reply.provider}:{reply.model}",
                prompt_version=self._prompt_version,
                created_at=self._clock(),
            )
            return ExtractionOutcome(extraction, tuple(replies))
        raise ExtractionFailedError(source_id, problems, len(replies))
