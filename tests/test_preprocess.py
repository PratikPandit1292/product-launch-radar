import pytest

from launch_radar.extraction import quote_in_source
from launch_radar.preprocess import (
    Chunk,
    PreparedComment,
    chunk_text,
    clean_text,
    detect_language,
    find_duplicates,
    prepare_run,
    sponsor_hint,
)


def numbered(count: int) -> str:
    """`count` distinct words with no sentence ends: w0 w1 w2 ..."""
    return " ".join(f"w{i}" for i in range(count))


# --- clean_text --------------------------------------------------------------


def test_removes_english_caption_tags() -> None:
    assert clean_text("[Music] the camera is great [laughter] really") == (
        "the camera is great really"
    )


def test_removes_hindi_caption_tags() -> None:
    assert clean_text("[संगीत] कैमरा बहुत अच्छा है [प्रशंसा]") == "कैमरा बहुत अच्छा है"


def test_removes_profanity_placeholder_tag() -> None:
    assert clean_text("this is [ __ ] amazing") == "this is amazing"


def test_decodes_html_entities() -> None:
    assert clean_text("battery &amp; camera, it&#39;s &quot;fine&quot;") == (
        "battery & camera, it's \"fine\""
    )


def test_removes_tags_written_as_html_entities() -> None:
    assert clean_text("&#91;Music&#93; hello there") == "hello there"


def test_joins_lines_and_collapses_spaces() -> None:
    assert clean_text("  first line\n\nsecond\tline   here  ") == "first line second line here"


def test_keeps_everything_else_unchanged() -> None:
    text = "Honestly, the LOW-light photos are stunning! ₹79,900 — worth it? हाँ।"
    assert clean_text(text) == text


def test_keeps_long_bracketed_text() -> None:
    text = "he said [and I really mean this, the battery is the best part] twice"
    assert clean_text(text) == text


def test_keeps_text_with_unbalanced_brackets() -> None:
    assert clean_text("rating: 9/10 [best phone") == "rating: 9/10 [best phone"


def test_empty_and_tag_only_text_becomes_empty() -> None:
    assert clean_text("") == ""
    assert clean_text("[Music] [संगीत]") == ""


def test_quote_from_original_is_still_found_after_cleaning() -> None:
    original = "[Music]\nHonestly the low-light   photos are stunning! [laughter] But it heats up."
    cleaned = clean_text(original)
    assert quote_in_source("the low-light photos are stunning", cleaned)
    assert quote_in_source("But it heats up", cleaned)
    assert quote_in_source("the low-light photos are stunning", original)


# --- chunk_text --------------------------------------------------------------


def test_empty_text_gives_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n ") == []


def test_short_text_gives_one_chunk() -> None:
    assert chunk_text("great camera, bad battery") == [
        Chunk(index=0, text="great camera, bad battery", start_word=0, end_word=4)
    ]


def test_text_just_over_the_limit_stays_one_chunk() -> None:
    chunks = chunk_text(numbered(1300), max_words=1200, overlap_words=60, min_tail_words=200)
    assert len(chunks) == 1
    assert chunks[0].word_count == 1300


def test_long_text_is_cut_with_overlap() -> None:
    chunks = chunk_text(numbered(4000))
    assert [(c.start_word, c.end_word) for c in chunks] == [
        (0, 1200),
        (1140, 2340),
        (2280, 3480),
        (3420, 4000),
    ]
    assert [c.index for c in chunks] == [0, 1, 2, 3]
    for before, after in zip(chunks, chunks[1:], strict=False):
        assert before.text.split()[-60:] == after.text.split()[:60]


def test_chunk_text_matches_its_word_positions() -> None:
    text = numbered(2500)
    words = text.split()
    for chunk in chunk_text(text, max_words=700, overlap_words=50):
        assert chunk.text.split() == words[chunk.start_word : chunk.end_word]


def test_every_word_is_in_some_chunk_and_chunks_respect_the_size_limit() -> None:
    text = numbered(5321)
    chunks = chunk_text(text, max_words=500, overlap_words=40, min_tail_words=100)
    covered: set[int] = set()
    for chunk in chunks:
        covered.update(range(chunk.start_word, chunk.end_word))
        assert chunk.word_count <= 500 + 100
    assert covered == set(range(5321))
    assert chunks[0].start_word == 0
    assert chunks[-1].end_word == 5321


def test_tiny_tail_is_merged_into_the_last_chunk() -> None:
    # 250 words past the limit is under the 300-word tail minimum: one longer piece.
    chunks = chunk_text(numbered(1250), max_words=1000, overlap_words=60, min_tail_words=300)
    assert [(c.start_word, c.end_word) for c in chunks] == [(0, 1250)]
    # 350 words past the limit is enough for its own piece.
    chunks = chunk_text(numbered(1350), max_words=1000, overlap_words=60, min_tail_words=300)
    assert [(c.start_word, c.end_word) for c in chunks] == [(0, 1000), (940, 1350)]


def test_cuts_at_a_sentence_end_near_the_limit() -> None:
    words = numbered(300).split()
    words[89] += "."  # a sentence ends after word 90, inside the last fifth of 100
    words[50] += "."  # too early: outside the last fifth, so ignored
    chunks = chunk_text(" ".join(words), max_words=100, overlap_words=10, min_tail_words=0)
    assert chunks[0].end_word == 90
    assert chunks[0].text.endswith("w89.")
    assert chunks[1].start_word == 80


def test_cuts_at_a_hindi_danda() -> None:
    words = ["शब्द"] * 300
    words[94] = "है।"
    chunks = chunk_text(" ".join(words), max_words=100, overlap_words=10, min_tail_words=0)
    assert chunks[0].end_word == 95
    assert chunks[0].text.endswith("है।")


@pytest.mark.parametrize("ending", ["right?", "wow!", 'said."', "(done.)", "ठीक॥"])
def test_recognises_other_sentence_endings(ending: str) -> None:
    words = numbered(300).split()
    words[84] = ending
    chunks = chunk_text(" ".join(words), max_words=100, overlap_words=10, min_tail_words=0)
    assert chunks[0].end_word == 85


def test_uses_the_last_sentence_end_when_there_are_several() -> None:
    words = numbered(300).split()
    words[84] += "."
    words[96] += "?"
    chunks = chunk_text(" ".join(words), max_words=100, overlap_words=10, min_tail_words=0)
    assert chunks[0].end_word == 97


def test_without_punctuation_cuts_exactly_at_the_limit() -> None:
    chunks = chunk_text(numbered(300), max_words=100, overlap_words=10, min_tail_words=0)
    assert [(c.start_word, c.end_word) for c in chunks] == [
        (0, 100),
        (90, 190),
        (180, 280),
        (270, 300),
    ]


def test_large_overlap_still_moves_forward() -> None:
    words = numbered(400).split()
    words[85] += "."  # in the last fifth, but cutting here would not pass the overlap
    chunks = chunk_text(" ".join(words), max_words=100, overlap_words=90, min_tail_words=0)
    assert chunks[0].end_word == 100
    starts = [c.start_word for c in chunks]
    assert starts == sorted(set(starts))
    assert chunks[-1].end_word == 400


def test_hindi_words_are_never_split() -> None:
    text = " ".join(["कैमरा", "बैटरी", "डिस्प्ले", "प्रदर्शन"] * 400)
    pieces = {w for c in chunk_text(text, max_words=300) for w in c.text.split()}
    assert pieces == {"कैमरा", "बैटरी", "डिस्प्ले", "प्रदर्शन"}


@pytest.mark.parametrize(
    ("max_words", "overlap_words", "min_tail_words"),
    [(0, 0, 0), (100, 100, 0), (100, 150, 0), (100, -1, 0), (100, 10, -1)],
)
def test_bad_settings_are_rejected(max_words: int, overlap_words: int, min_tail_words: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("some words", max_words, overlap_words, min_tail_words)


# --- detect_language ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("The camera is amazing, best phone this year", "en"),
        ("Nice bro", "en"),
        ("कैमरा बहुत अच्छा है", "hi"),
        ("iPhone 17 का कैमरा बहुत अच्छा है", "hi"),  # mixed, but mostly Devanagari
        ("camera ekdum mast hai bhai", "hinglish"),
        ("Bhai battery backup kaisa hai?", "hinglish"),
        ("price ke hisab se ye phone sahi nahi", "hinglish"),
        ("mai ek din use kiya", "hinglish"),  # two weak Hindi words
        ("I want to buy it na", "en"),  # one weak word is not enough
        ("iPhone 17 me hi dekh rhi hu", "hinglish"),  # SMS spellings
        ("Give me one reason to buy", "en"),
        ("கேமரா மிகவும் நன்றாக உள்ளது", "other"),  # Tamil
        ("🔥🔥🔥 ❤️", "other"),  # no letters
        ("12345 !!!", "other"),
    ],
)
def test_detect_language(text: str, language: str) -> None:
    assert detect_language(text) == language


# --- find_duplicates ---------------------------------------------------------------

SPAM = "Get free iPhone 17 now visit my channel for the giveaway link"


def test_near_identical_long_comments_are_merged_keeping_the_most_liked() -> None:
    texts = [
        SPAM,
        "The battery lasts two full days for me, very happy",
        SPAM.lower() + "!!",  # small edits still match
        "get free iphone 17 now   visit my channel for the giveaway link.",
    ]
    likes = [1, 9, 5, 5]
    assert find_duplicates(texts, likes) == {0: 2, 3: 2}  # tie on likes: first one kept


def test_short_repeats_are_real_opinions_and_kept() -> None:
    assert find_duplicates(["nice video", "nice video", "Nice video!"], [0, 0, 0]) == {}
    trend = "Watching on my iPhone 17 black 🖤 🖤 🖤"  # emoji are not words
    assert find_duplicates([trend, trend], [0, 0]) == {}


def test_different_long_comments_are_not_merged() -> None:
    texts = [
        "The camera is great in daylight but weak at night",
        "The battery is great in the morning but drains at night",
    ]
    assert find_duplicates(texts, [0, 0]) == {}


def test_duplicates_are_grouped_and_work_for_hindi() -> None:
    hindi = "भाई इस फोन का कैमरा बहुत ही शानदार है सच में"
    texts = [hindi, hindi + " !", hindi + " !!", "something else entirely different here today"]
    assert find_duplicates(texts, [0, 3, 1, 0]) == {0: 1, 2: 1}


def test_find_duplicates_checks_its_input() -> None:
    assert find_duplicates([], []) == {}
    assert find_duplicates([SPAM], [0]) == {}
    with pytest.raises(ValueError):
        find_duplicates(["a"], [])


# --- sponsor_hint ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "description", "hint"),
    [
        ("iPhone 17 review #ad", "", "#ad"),
        ("Review", "This video is sponsored by Acme.", "sponsored"),
        ("Review", "Includes PAID PROMOTION", "paid promotion"),
        ("Review", "Phone was gifted by the brand", "gifted"),
        ("Review", "Made in partnership with Acme", "partnership"),
        ("Review", "First line\n#Sponsored", "#sponsored"),
        ("My #adventure trip", "", ""),  # whole words only
        ("Review", "This video is NOT sponsored", ""),
        ("Review", "No sponsorship, my own money", ""),
        ("Review", "Non-sponsored honest review", ""),
        ("Review", "For collab and partnership enquiries: me@mail.com", ""),
        ("Review", "Business contact for sponsored videos", ""),
        ("Review", "", ""),
    ],
)
def test_sponsor_hint(title: str, description: str, hint: str) -> None:
    assert sponsor_hint(title, description) == hint


# --- prepare_run -------------------------------------------------------------------


def comment(comment_id: str, text: str, likes: int = 0) -> dict[str, object]:
    return {
        "comment_id": comment_id,
        "video_id": "ignored",
        "text": text,
        "like_count": likes,
        "published_at": "2026-12-20T10:00:00Z",
    }


def test_prepare_run_filters_labels_and_counts() -> None:
    run = {
        "videos": [
            {
                "details": {"video_id": "v1", "title": "Review #ad", "description": ""},
                "comments": {
                    "comments": [
                        comment("c1", "Great camera, love it &amp; the battery"),
                        comment("c2", "camera mast hai bhai"),
                        comment("c3", "कैमरा बहुत अच्छा है"),
                        comment("c4", "🔥🔥"),
                        comment("c5", "[Music]"),
                        comment("c6", SPAM, likes=2),
                    ]
                },
            },
            {
                "details": {"video_id": "v2", "title": "Review", "description": None},
                "comments": {"comments": [comment("c7", SPAM, likes=7), comment("c1", "again")]},
            },
            {"details": {"video_id": "v3"}, "comments": None},
        ]
    }
    prepared = prepare_run(run)
    assert [c.comment_id for c in prepared.comments] == ["c1", "c2", "c3", "c7"]
    first = prepared.comments[0]
    assert first == PreparedComment(
        "c1", "v1", "Great camera, love it & the battery", 0, "2026-12-20T10:00:00Z", "en"
    )
    assert [c.language for c in prepared.comments] == ["en", "hinglish", "hi", "en"]
    assert prepared.comments[3].copies == 1
    assert prepared.comments[3].video_id == "v2"
    assert prepared.sponsor_hints == {"v1": "#ad"}
    assert prepared.counts == {
        "videos": 3,
        "comments": 8,
        "repeated_id": 1,
        "empty": 1,
        "lang_en": 3,
        "lang_hinglish": 1,
        "lang_hi": 1,
        "lang_other": 1,
        "duplicates_removed": 1,
        "kept": 4,
        "sponsored_videos": 1,
    }


def test_prepare_run_with_no_videos() -> None:
    prepared = prepare_run({})
    assert prepared.comments == [] and prepared.sponsor_hints == {}
    assert prepared.counts == {"duplicates_removed": 0, "kept": 0, "sponsored_videos": 0}
