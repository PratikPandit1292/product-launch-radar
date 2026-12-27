import json
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from launch_radar.extraction import (
    SENTIMENT_RULES,
    Extraction,
    ExtractionFormatError,
    VideoExtraction,
    check_evidence,
    comment_batch_json_schema,
    extraction_json_schema,
    normalize,
    parse_comment_batch,
    parse_extraction,
    quote_in_source,
)

SOURCE = (
    "Honestly, the low-light photos are stunning! But it heats up while gaming, "
    "and the battery lasts about a day and a half. My unit's screen flickers sometimes."
)


def answer(**changes: Any) -> dict[str, Any]:
    """A complete, correct answer; `changes` replace top-level fields."""
    data: dict[str, Any] = {
        "overall_sentiment": "positive",
        "aspects": [
            {
                "name": "Camera",
                "sentiment": "positive",
                "evidence": "low-light photos are stunning",
            },
            {"name": "heat", "sentiment": "negative", "evidence": "it heats up while gaming"},
        ],
        "claims": [
            {"text": "battery lasts 1.5 days", "evidence": "battery lasts about a day and a half"}
        ],
        "red_flags": [
            {
                "type": "defect",
                "description": "screen flicker",
                "evidence": "my unit's screen flickers",
            }
        ],
    }
    data.update(changes)
    return data


def problems(data: dict[str, Any]) -> list[str]:
    with pytest.raises(ExtractionFormatError) as caught:
        parse_extraction(json.dumps(data))
    return caught.value.problems


# --- the form ----------------------------------------------------------------


def test_complete_answer_is_accepted() -> None:
    form = parse_extraction(json.dumps(answer()))
    assert form.overall_sentiment == "positive"
    assert [a.name for a in form.aspects] == ["camera", "heat"]
    assert form.red_flags[0].type == "defect"


def test_lists_may_be_empty_or_missing() -> None:
    form = parse_extraction('{"overall_sentiment": "neutral"}')
    assert (form.aspects, form.claims, form.red_flags) == ([], [], [])


def test_aspect_names_are_cleaned() -> None:
    aspect = {"name": "  Build   QUALITY ", "sentiment": "neutral", "evidence": "a b c"}
    form = parse_extraction(json.dumps(answer(aspects=[aspect])))
    assert form.aspects[0].name == "build quality"


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        (
            answer(overall_sentiment="amazing"),
            "overall_sentiment: input should be 'positive', 'neutral' or 'negative' "
            "(got 'amazing')",
        ),
        (
            answer(aspects=[{"name": "camera", "sentiment": "good", "evidence": "a b c"}]),
            "aspects.0.sentiment: input should be",
        ),
        (
            answer(red_flags=[{"type": "rude", "description": "x", "evidence": "a b c"}]),
            "red_flags.0.type: input should be 'counterfeit', 'safety' or 'defect'",
        ),
        (
            answer(aspects=[{"name": "camera", "sentiment": "positive", "evidence": "good"}]),
            "aspects.0.evidence: quote must be at least 3 words",
        ),
        (
            answer(claims=[{"text": "x", "evidence": "word " * 70}]),
            "claims.0.evidence: quote must be at most 300 characters",
        ),
        (
            answer(aspects=[{"name": "x" * 41, "sentiment": "neutral", "evidence": "a b c"}]),
            "aspects.0.name: aspect name must be at most 40 characters",
        ),
        (
            answer(
                aspects=[
                    {"name": "Camera", "sentiment": "positive", "evidence": "a b c"},
                    {"name": "camera", "sentiment": "negative", "evidence": "d e f"},
                ]
            ),
            "answer: each aspect must appear once; repeated: camera",
        ),
        (answer(mood="happy"), "mood: extra inputs are not permitted"),
        (
            answer(aspects=[{"name": f"a{i}", "sentiment": "neutral", "evidence": "a b c"}
                            for i in range(13)]),
            "aspects: list should have at most 12 items",
        ),
        ({"aspects": []}, "overall_sentiment: field required"),
    ],
    ids=[
        "overall-word", "aspect-word", "red-flag-type", "quote-short", "quote-long",
        "name-long", "duplicate", "extra-field", "too-many", "missing-field",
    ],
)
def test_broken_rules_give_readable_problems(data: dict[str, Any], expected: str) -> None:
    found = problems(data)
    assert any(p.startswith(expected) for p in found), found


def test_form_is_read_only() -> None:
    form = parse_extraction(json.dumps(answer()))
    with pytest.raises(ValidationError):
        form.overall_sentiment = "negative"  # type: ignore[misc]


def test_stored_record_needs_a_timezone_and_prompt_version() -> None:
    form = parse_extraction(json.dumps(answer()))
    record = Extraction(
        source_type="video",
        source_id="Ab12Cd34Ef5",
        result=form,
        model="test-model",
        prompt_version="v1",
        created_at=datetime(2026, 12, 15, tzinfo=UTC),
    )
    assert Extraction.model_validate_json(record.model_dump_json()) == record
    with pytest.raises(ValidationError):
        Extraction(
            source_type="video",
            source_id="Ab12Cd34Ef5",
            result=form,
            model="test-model",
            prompt_version="v1",
            created_at=datetime(2026, 12, 15),  # no timezone
        )


def test_json_schema_carries_fields_and_labelling_rules() -> None:
    schema = json.dumps(extraction_json_schema())
    for word in ("overall_sentiment", "aspects", "claims", "red_flags", "evidence"):
        assert word in schema
    for label in ("positive", "neutral", "negative", "counterfeit", "safety", "defect"):
        assert f'"{label}"' in schema
    assert "not bad at all" in SENTIMENT_RULES
    assert "not bad at all" in schema  # the definitions travel to the LLM
    assert "camera ekdum mast hai" in schema


# --- the reader --------------------------------------------------------------


def test_reader_accepts_a_json_fence() -> None:
    text = "```json\n" + json.dumps(answer()) + "\n```"
    assert parse_extraction(text).overall_sentiment == "positive"


def test_reader_accepts_a_plain_fence() -> None:
    assert parse_extraction("```\n{\"overall_sentiment\": \"neutral\"}\n```").aspects == []


def test_broken_json_gives_a_clear_problem() -> None:
    with pytest.raises(ExtractionFormatError) as caught:
        parse_extraction('{"overall_sentiment": "positive",')
    assert caught.value.problems[0].startswith("answer: not valid JSON")
    assert "Answer does not fit the form" in str(caught.value)


def test_chatty_answer_is_rejected() -> None:
    with pytest.raises(ExtractionFormatError):
        parse_extraction("Sure! Here is the analysis: the camera is great.")


# --- the fact-checker ----------------------------------------------------------


@pytest.mark.parametrize(
    "quote",
    [
        "the low-light photos are stunning",  # exact
        "THE LOW-LIGHT   PHOTOS are Stunning",  # capitals and spaces
        "honestly the low light photos",  # punctuation ignored
        "my unit’s screen flickers",  # curly apostrophe
        "low-light photos ... heats up while gaming",  # shortened, parts in order
        "low-light photos … battery lasts",  # unicode ellipsis
    ],
)
def test_real_quotes_are_found(quote: str) -> None:
    assert quote_in_source(quote, SOURCE)


@pytest.mark.parametrize(
    "quote",
    [
        "the camera is the best ever",  # invented
        "heats up while gaming ... low-light photos",  # real parts, wrong order
        "light photos are stun",  # partial words don't count
        "...",  # nothing to check
    ],
)
def test_fake_quotes_are_not_found(quote: str) -> None:
    assert not quote_in_source(quote, SOURCE)


def test_hindi_quote_with_danda_is_found() -> None:
    source = "कैमरा बहुत अच्छा है। बैटरी जल्दी खत्म हो जाती है।"
    assert quote_in_source("बैटरी जल्दी खत्म हो जाती है", source)
    assert quote_in_source("कैमरा बहुत अच्छा है।", source)
    assert not quote_in_source("कैमरा बहुत खराब है", source)


def test_hindi_letters_stored_two_ways_still_match() -> None:
    composed = "क़"  # क़ as one code point
    decomposed = "क़"  # क + nukta
    assert composed != decomposed
    assert normalize(composed) == normalize(decomposed)
    assert quote_in_source(f"यह {composed}िला बहुत", f"यह {decomposed}िला बहुत सुंदर है")


def test_hinglish_quote_is_found() -> None:
    source = "Bhai, camera ekdum mast hai!! Price thoda zyada"
    assert quote_in_source("camera ekdum mast hai", source)


def test_check_evidence_drops_fake_items_and_reports() -> None:
    data = answer()
    data["aspects"].append(
        {"name": "speakers", "sentiment": "positive", "evidence": "speakers are really loud"}
    )
    data["claims"].append({"text": "made in india", "evidence": "it is made in India"})
    form = parse_extraction(json.dumps(data))

    report = check_evidence(form, SOURCE)

    assert [a.name for a in report.extraction.aspects] == ["camera", "heat"]
    assert len(report.extraction.claims) == 1
    assert len(report.extraction.red_flags) == 1
    assert report.checked == 6
    assert report.verified == 4
    assert report.dropped == ["speakers are really loud", "it is made in India"]
    assert report.fake_ratio == pytest.approx(2 / 6)
    assert report.extraction.overall_sentiment == "positive"  # kept as is
    assert len(form.aspects) == 3  # the original is unchanged


def test_check_evidence_with_nothing_to_check() -> None:
    report = check_evidence(VideoExtraction(overall_sentiment="neutral"), SOURCE)
    assert (report.checked, report.verified, report.fake_ratio) == (0, 0, 0.0)


def test_all_quotes_real_gives_zero_fake_ratio() -> None:
    report = check_evidence(parse_extraction(json.dumps(answer())), SOURCE)
    assert (report.checked, report.verified, report.dropped) == (4, 4, [])
    assert report.fake_ratio == 0.0


# --- comment batches (M3) ----------------------------------------------------------


def batch_answer(*numbers: int, **extra: Any) -> str:
    items = [{"n": n, "sentiment": "positive", **extra} for n in numbers]
    return json.dumps({"items": items})


def test_comment_batch_is_read_and_sorted() -> None:
    answer = json.dumps(
        {
            "items": [
                {"n": 2, "sentiment": "negative", "red_flag": "defect"},
                {"n": 1, "sentiment": "positive",
                 "aspects": [{"name": " Camera  Quality ", "sentiment": "positive"}]},
            ]
        }
    )
    batch = parse_comment_batch(f"```json\n{answer}\n```", 2)
    assert [i.n for i in batch.items] == [1, 2]
    assert batch.items[0].aspects[0].name == "camera quality"
    assert batch.items[0].red_flag is None
    assert batch.items[1].red_flag == "defect"


def test_comment_batch_numbers_are_checked() -> None:
    with pytest.raises(ExtractionFormatError) as caught:
        parse_comment_batch(batch_answer(1, 2, 2, 5), 4)
    assert caught.value.problems == [
        "items: missing comment number(s) 3, 4",
        "items: number(s) 5 do not exist (there are 4 comments)",
        "items: number(s) 2 appear more than once",
    ]


def test_comment_batch_form_problems_are_listed() -> None:
    with pytest.raises(ExtractionFormatError) as caught:
        parse_comment_batch(json.dumps({"items": [{"n": 1, "sentiment": "great"}]}), 1)
    assert "items.0.sentiment" in caught.value.problems[0]
    with pytest.raises(ExtractionFormatError):
        parse_comment_batch("not json", 1)



def test_comment_batch_keeps_the_first_three_topics() -> None:
    too_many = [{"name": f"t{i}", "sentiment": "neutral"} for i in range(5)]
    batch = parse_comment_batch(batch_answer(1, aspects=too_many), 1)
    assert [a.name for a in batch.items[0].aspects] == ["t0", "t1", "t2"]


def test_comment_schema_carries_the_rules() -> None:
    schema = json.dumps(comment_batch_json_schema())
    assert "nice video bro" in schema
    assert "paisa barbaad" in schema
