"""The form an LLM must fill in for a video, and the checks we run on its answers (M2).

- `VideoExtraction`: the exact shape of a correct answer (FR-13). The field
  descriptions hold the labelling rules; they travel to the LLM inside the JSON Schema
  (`extraction_json_schema()`), so every answer follows the same definitions.
- `parse_extraction()`: turns the LLM's raw text into a checked form, or raises
  `ExtractionFormatError` with short, readable problems to send back on a retry.
- `check_evidence()`: keeps only items whose evidence quote really appears in the
  source text (test plan 7.4, risk R5) and reports how many quotes were fake.
- `CommentBatch` / `parse_comment_batch()` (M3, FR-14): one row per numbered comment of a
  batch. No evidence quote: the comment itself is the evidence. The parser also checks
  that every comment number appears exactly once.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

Sentiment = Literal["positive", "neutral", "negative"]
RedFlagType = Literal["counterfeit", "safety", "defect"]  # decision D4
SourceType = Literal["video", "comment"]

MAX_ASPECTS = 12
MAX_CLAIMS = 10
MAX_RED_FLAGS = 5
MAX_ASPECT_NAME_CHARS = 40
MIN_QUOTE_WORDS = 3
MAX_QUOTE_CHARS = 300
MAX_COMMENT_ASPECTS = 3

SENTIMENT_RULES = (
    "How the speaker feels about this aspect, judged from the meaning, not single words. "
    "positive: likes, praises or recommends it. "
    "negative: dislikes or criticises it, or reports a problem. "
    "neutral: only states a fact without an opinion, or praise and criticism are truly "
    "balanced. "
    "Rules: if one aspect gets praise and criticism for different things, split it into "
    "two aspects (e.g. 'camera daylight' positive, 'camera low light' negative). "
    "Judge negation by meaning ('not bad at all' is positive). Judge sarcasm by what is "
    "meant ('wow, only 2 hours of battery' is negative). A comparison is judged for this "
    "product ('better than the old model' is positive). A question or a guess is neutral. "
    "Hindi and Hinglish follow the same rules ('camera ekdum mast hai' is positive)."
)
OVERALL_RULES = (
    "The reviewer's final verdict on the whole product: would they recommend it? "
    "This is not a count of aspects: several small positives and one serious problem "
    "(for example overheating) can be negative overall. Uses the same labels as aspects."
)
COMMENT_RULES = (
    "How the commenter feels about the product, judged from the meaning. "
    "positive: likes, praises, wants or recommends it. "
    "negative: dislikes or criticises it, or reports a problem. "
    "neutral: no opinion about the product: a question, a plain fact, a joke, praise or "
    "criticism of the video or creator only ('nice video bro'), or praise and criticism "
    "truly balanced. "
    "A question that carries a feeling is judged by the feeling ('why is the battery so "
    "bad?' is negative). Mixed: the stronger feeling wins. Judge negation and sarcasm by "
    "meaning. Hindi and Hinglish follow the same rules ('camera ekdum mast hai' is "
    "positive, 'paisa barbaad' is negative)."
)
EVIDENCE_RULES = (
    f"An exact quote copied from the source text, in its original language (do not "
    f"translate), {MIN_QUOTE_WORDS} or more words and at most {MAX_QUOTE_CHARS} "
    "characters. You may shorten a long quote with '...' between copied parts."
)


def _check_quote(value: str) -> str:
    value = " ".join(value.split())
    if len(value.split()) < MIN_QUOTE_WORDS:
        raise ValueError(f"quote must be at least {MIN_QUOTE_WORDS} words")
    if len(value) > MAX_QUOTE_CHARS:
        raise ValueError(f"quote must be at most {MAX_QUOTE_CHARS} characters")
    return value


Evidence = Annotated[str, AfterValidator(_check_quote), Field(description=EVIDENCE_RULES)]


class _Form(BaseModel):
    """Strict and read-only: unknown fields are rejected, so typos never pass silently."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


def _clean_aspect_name(value: str) -> str:
    value = " ".join(value.lower().split())
    if len(value) > MAX_ASPECT_NAME_CHARS:
        raise ValueError(f"aspect name must be at most {MAX_ASPECT_NAME_CHARS} characters")
    return value


class Aspect(_Form):
    name: str = Field(
        min_length=1,
        description=(
            "Short, simple, lowercase topic name in English, 1 to 3 words, "
            "e.g. 'camera', 'battery', 'price', 'build quality'."
        ),
    )
    sentiment: Sentiment = Field(description=SENTIMENT_RULES)
    evidence: Evidence

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        return _clean_aspect_name(value)


class Claim(_Form):
    text: str = Field(
        min_length=1,
        max_length=MAX_QUOTE_CHARS,
        description="A factual statement the speaker makes, e.g. 'battery lasts 1.5 days'.",
    )
    evidence: Evidence


class RedFlag(_Form):
    type: RedFlagType = Field(
        description=(
            "counterfeit: fake or duplicate product. safety: risk of harm (overheating, "
            "fire, injury). defect: something broken or faulty on a real unit."
        )
    )
    description: str = Field(
        min_length=1, max_length=MAX_QUOTE_CHARS, description="Short explanation."
    )
    evidence: Evidence


class VideoExtraction(_Form):
    """What the LLM must return for one video (or one chunk of its transcript)."""

    overall_sentiment: Sentiment = Field(description=OVERALL_RULES)
    aspects: list[Aspect] = Field(
        default_factory=list,
        max_length=MAX_ASPECTS,
        description="The product aspects the speaker gives an opinion on, each once.",
    )
    claims: list[Claim] = Field(default_factory=list, max_length=MAX_CLAIMS)
    red_flags: list[RedFlag] = Field(
        default_factory=list,
        max_length=MAX_RED_FLAGS,
        description="Only real reports of counterfeit, safety or defect problems.",
    )

    @model_validator(mode="after")
    def _unique_aspects(self) -> VideoExtraction:
        names = [aspect.name for aspect in self.aspects]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"each aspect must appear once; repeated: {', '.join(repeated)}")
        return self


class Extraction(_Form):
    """The stored record (the Extraction entity in the data model)."""

    source_type: SourceType
    source_id: str = Field(min_length=1)
    result: VideoExtraction
    model: str = Field(min_length=1)  # which LLM produced it
    prompt_version: str = Field(min_length=1)  # so results can be redone after a change
    created_at: AwareDatetime


class CommentAspect(_Form):
    name: str = Field(
        min_length=1,
        description=(
            "A product topic the comment gives an opinion on: short, simple, lowercase, in "
            "English, 1 to 3 words, e.g. 'camera', 'battery', 'price', 'mileage'."
        ),
    )
    sentiment: Sentiment = Field(description="How the commenter feels about this topic.")

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        return _clean_aspect_name(value)


class CommentLabel(_Form):
    n: int = Field(ge=1, description="The comment's number in the list.")
    sentiment: Sentiment = Field(description=COMMENT_RULES)
    aspects: list[CommentAspect] = Field(
        default_factory=list,
        max_length=MAX_COMMENT_ASPECTS,
        description="Only topics the comment really mentions; empty if none.",
    )
    red_flag: RedFlagType | None = Field(
        default=None,
        description=(
            "Only for a real report of a counterfeit product, a safety risk (overheating, "
            "fire, injury) or a defect on a real unit; otherwise null."
        ),
    )

    @field_validator("aspects", mode="before")
    @classmethod
    def _keep_first_topics(cls, value: Any) -> Any:
        # Models often list a 4th or 5th topic. That is not wrong, only too much, and a
        # re-ask would resend the whole batch, so the first (most important) ones are kept.
        return value[:MAX_COMMENT_ASPECTS] if isinstance(value, list) else value


class CommentBatch(_Form):
    """What the LLM must return for one batch of numbered comments."""

    items: list[CommentLabel] = Field(description="One entry per comment, every number once.")


def comment_batch_json_schema() -> dict[str, Any]:
    return CommentBatch.model_json_schema()


def extraction_json_schema() -> dict[str, Any]:
    """The form as JSON Schema, to send to the LLM so it answers in exactly this shape."""
    return VideoExtraction.model_json_schema()


# --- reading the LLM's answer ---------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class ExtractionFormatError(ValueError):
    """The answer does not fit the form. `problems` are short lines for a retry prompt."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Answer does not fit the form:\n" + "\n".join(problems))


def _describe(error: Any) -> str:
    location = ".".join(str(part) for part in error["loc"]) or "answer"
    message = str(error["msg"]).removeprefix("Value error, ")
    if error["type"] == "json_invalid":
        return f"answer: not valid JSON ({error.get('ctx', {}).get('error', message)})"
    if error["type"] == "literal_error":
        return f"{location}: {message.lower()} (got {error['input']!r})"
    return f"{location}: {message[:1].lower() + message[1:]}"


def _unfence(text: str) -> str:
    stripped = text.strip()
    fenced = _FENCE.match(stripped)
    return fenced.group(1) if fenced else stripped


FormT = TypeVar("FormT", bound=BaseModel)


def parse_json_form(form: type[FormT], text: str) -> FormT:
    """Read an LLM answer into any form, tolerating a ```json fence around it. Raises
    `ExtractionFormatError` with short problems for a retry prompt."""
    try:
        return form.model_validate_json(_unfence(text))
    except ValidationError as exc:
        raise ExtractionFormatError([_describe(e) for e in exc.errors()]) from None


def parse_extraction(text: str) -> VideoExtraction:
    """Read the LLM's raw answer. Tolerates a ```json fence around it."""
    return parse_json_form(VideoExtraction, text)


def _numbers(values: list[int]) -> str:
    return ", ".join(str(v) for v in values)


def parse_comment_batch(text: str, count: int) -> CommentBatch:
    """Read the answer for a batch of `count` numbered comments: the form must fit, and
    every number from 1 to `count` must appear exactly once. Items come back sorted."""
    batch = parse_json_form(CommentBatch, text)
    numbers = [item.n for item in batch.items]
    problems: list[str] = []
    missing = sorted(set(range(1, count + 1)) - set(numbers))
    extra = sorted({n for n in numbers if n > count})
    repeated = sorted({n for n in numbers if numbers.count(n) > 1})
    if missing:
        problems.append(f"items: missing comment number(s) {_numbers(missing)}")
    if extra:
        problems.append(
            f"items: number(s) {_numbers(extra)} do not exist (there are {count} comments)"
        )
    if repeated:
        problems.append(f"items: number(s) {_numbers(repeated)} appear more than once")
    if problems:
        raise ExtractionFormatError(problems)
    return batch.model_copy(update={"items": sorted(batch.items, key=lambda i: i.n)})


# --- the fact-checker ------------------------------------------------------------

_ELLIPSIS = re.compile(r"\.{3,}|…")


def normalize(text: str) -> str:
    """Make harmless differences disappear before comparing quotes with the source.

    Unicode NFKC (so the same Hindi letter stored two ways matches), lower case,
    punctuation (including the Hindi danda and curly quotes) turned into spaces, and
    repeated spaces collapsed.
    """
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in text)
    return " ".join(text.split())


def _found(quote: str, normalized_source: str) -> bool:
    parts = [normalize(part) for part in _ELLIPSIS.split(quote)]
    parts = [part for part in parts if part]
    if not parts:
        return False
    haystack = f" {normalized_source} "
    position = 0
    for part in parts:  # every part must appear, as whole words, in this order
        index = haystack.find(f" {part} ", position)
        if index < 0:
            return False
        position = index + len(part) + 1
    return True


def quote_in_source(quote: str, source: str) -> bool:
    """True if the quote (or each '...'-separated part, in order) appears in the source."""
    return _found(quote, normalize(source))


@dataclass(frozen=True)
class EvidenceReport:
    """The answer with only verified items, plus how many quotes were fake."""

    extraction: VideoExtraction
    checked: int
    verified: int
    dropped: list[str]

    @property
    def fake_ratio(self) -> float:
        return 0.0 if self.checked == 0 else (self.checked - self.verified) / self.checked


def check_evidence(extraction: VideoExtraction, source: str) -> EvidenceReport:
    """Drop every aspect, claim and red flag whose evidence is not in the source text."""
    normalized_source = normalize(source)
    dropped: list[str] = []

    def keep(evidence: str) -> bool:
        if _found(evidence, normalized_source):
            return True
        dropped.append(evidence)
        return False

    aspects = [a for a in extraction.aspects if keep(a.evidence)]
    claims = [c for c in extraction.claims if keep(c.evidence)]
    red_flags = [r for r in extraction.red_flags if keep(r.evidence)]
    checked = len(extraction.aspects) + len(extraction.claims) + len(extraction.red_flags)
    cleaned = extraction.model_copy(
        update={"aspects": aspects, "claims": claims, "red_flags": red_flags}
    )
    return EvidenceReport(cleaned, checked, checked - len(dropped), dropped)
