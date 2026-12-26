"""Get transcripts and comments ready for the LLM (M2).

- `clean_text()` (FR-08): removes caption tags such as `[Music]` or `[संगीत]`, decodes
  HTML entities and collapses whitespace. It changes nothing else (no case, punctuation
  or word changes), so evidence quotes can still be checked against the text.
- `chunk_text()` (FR-12): cuts a long text into overlapping pieces of about
  `max_words` words, preferring to cut at a sentence end, so each LLM call gets a
  right-sized piece and an opinion on a border is seen whole in at least one piece.

For comments (M3):

- `detect_language()` (FR-09): `en`, `hi` (Devanagari), `hinglish` (Hindi in Latin letters)
  or `other`, from the script and a short list of common Hinglish words.
- `find_duplicates()` (FR-10): near-identical long comments (TF-IDF cosine), so a message
  pasted many times counts once. Comments under 8 words ("nice video", "watching on my
  iPhone 17") are never merged: many people writing the same short thing are many real
  opinions.
- `sponsor_hint()` (FR-11): the sponsorship phrase in a title or description, if any.
- `prepare_run()`: all of the above applied to one run file's data.

All are pure functions: no network, no files, no clock.
"""

from __future__ import annotations

import html
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from sklearn.feature_extraction.text import TfidfVectorizer

MAX_TAG_CHARS = 30
DEFAULT_MAX_WORDS = 1200
DEFAULT_OVERLAP_WORDS = 60
DEFAULT_MIN_TAIL_WORDS = 200

# A short bracketed tag with no brackets inside: [Music], [संगीत], [ __ ], [laughter].
# Longer bracketed text is kept, because it is more likely to be real speech.
_TAG = re.compile(rf"\[[^\[\]]{{1,{MAX_TAG_CHARS}}}\]")
# A word that ends a sentence: . ? ! or the Hindi danda (। ॥), maybe followed by a
# closing quote or bracket.
_SENTENCE_END = re.compile(r"[.?!।॥][\"')\]”’]*$")


def clean_text(text: str) -> str:
    """Remove short `[...]` tags, decode HTML entities and collapse whitespace (FR-08).

    Entities are decoded first, so an encoded tag such as `&#91;Music&#93;` is removed too.
    """
    text = html.unescape(text)
    text = _TAG.sub(" ", text)
    return " ".join(text.split())


@dataclass(frozen=True)
class Chunk:
    """One piece of a longer text. `start_word` and `end_word` index the text's words
    (split on whitespace); `end_word` is exclusive."""

    index: int
    text: str
    start_word: int
    end_word: int

    @property
    def word_count(self) -> int:
        return self.end_word - self.start_word


def chunk_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    min_tail_words: int = DEFAULT_MIN_TAIL_WORDS,
) -> list[Chunk]:
    """Split `text` into overlapping pieces of about `max_words` words (FR-12).

    - Empty text gives no pieces; text that fits gives one piece.
    - A piece ends at the last sentence end in its final fifth when there is one,
      otherwise exactly at `max_words` (auto-captions often have no punctuation).
    - Each piece after the first starts with the last `overlap_words` words of the one before.
    - A leftover under `min_tail_words` words is kept in the last piece instead of becoming
      its own tiny piece, so no piece is longer than `max_words + min_tail_words`.

    Cuts only happen between words, never inside one, so Hindi letters are never split.
    """
    if max_words < 1:
        raise ValueError("max_words must be at least 1")
    if not 0 <= overlap_words < max_words:
        raise ValueError("overlap_words must be at least 0 and smaller than max_words")
    if min_tail_words < 0:
        raise ValueError("min_tail_words must be at least 0")

    words = text.split()
    total = len(words)
    lookback = max_words // 5
    chunks: list[Chunk] = []
    start = 0
    while start < total:
        if total - start <= max_words + min_tail_words:
            end = total  # the rest fits (a tiny tail is merged in)
        else:
            end = start + max_words
            # Search backwards for a sentence end; stay past the overlap so we always move on.
            earliest = max(end - lookback, start + overlap_words + 1)
            for i in range(end, earliest - 1, -1):
                if _SENTENCE_END.search(words[i - 1]):
                    end = i
                    break
        chunks.append(Chunk(len(chunks), " ".join(words[start:end]), start, end))
        if end == total:
            break
        start = end - overlap_words
    return chunks


# --- comments: language (FR-09) ------------------------------------------------------

Language = Literal["en", "hi", "hinglish", "other"]
HINDI_LANGUAGES: tuple[Language, ...] = ("hi", "hinglish")  # together they are "Hindi"
ANALYSED_LANGUAGES: tuple[Language, ...] = ("en", "hi", "hinglish")

# Hindi words written in Latin letters that are almost never English words. One is enough.
_HINGLISH_STRONG = frozenset(
    """
    hai hain nahi nahin nhi kya kyu kyun kyon bhai bhaiya bhi aur liye mujhe mera meri
    tera teri apna apni hum tum aap acha accha achha bahut bohot bahot bhut bekar bakwas
    mast ekdum yaar kaise kaisa kaisi kitna kitne kitni wala wali wale lekin chahiye
    raha rahi rahe gaya gayi karo karna karta karte toh matlab sahi bata batao kuch
    sabse jyada zyada hoga hogi tha thi abhi phir lagta lagti dekho dekha paisa
    rha rhi rhe dekh dekhna kiya liya diya hua hui maine mene pehle phle badhiya
    achhi acchi achi aaj kaun kon saal purana jaise isme iska uska ji
    """.split()
)
# Short Hindi words that can also be English or a typo; two Hindi words together are enough.
_HINGLISH_WEAK = frozenset("ka ki ke ko se ye wo mai me ek na kar kr ho hu".split())
_LATIN_WORD = re.compile(r"[a-z]+")


def detect_language(text: str) -> Language:
    """`hi` if Devanagari letters make up at least 30% of the letters; otherwise `hinglish`
    if Latin text has a clear Hindi word (or two weaker ones); `en` for other Latin text;
    `other` for other scripts or text without letters (emoji only)."""
    devanagari = latin = others = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if "\u0900" <= ch <= "\u097f":
            devanagari += 1
        elif ch.isascii():
            latin += 1
        else:
            others += 1
    letters = devanagari + latin + others
    if letters == 0:
        return "other"
    if devanagari / letters >= 0.3:
        return "hi"
    if latin < others:
        return "other"
    words = _LATIN_WORD.findall(text.lower())
    strong = sum(w in _HINGLISH_STRONG for w in words)
    weak = sum(w in _HINGLISH_WEAK for w in words)
    return "hinglish" if strong >= 1 or weak >= 2 else "en"


# --- comments: copy-paste duplicates (FR-10) --------------------------------------

DUPLICATE_THRESHOLD = 0.9
DUPLICATE_MIN_WORDS = 8


def _comparable(text: str) -> str:
    """Punctuation and symbols (emoji too) become spaces, so "link!!" equals "link".
    Hindi vowel signs are marks, not punctuation, so Hindi words stay whole."""
    kept = (" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text.lower())
    return " ".join("".join(kept).split())


def find_duplicates(
    texts: Sequence[str],
    likes: Sequence[int],
    *,
    threshold: float = DUPLICATE_THRESHOLD,
    min_words: int = DUPLICATE_MIN_WORDS,
) -> dict[int, int]:
    """Map each duplicate's index to the index of the copy that is kept.

    Texts with at least `min_words` real words (emoji and punctuation do not count) are
    compared, ignoring case, punctuation and
    emoji, with TF-IDF over character 3- to 5-grams (robust to small edits, works for
    Hindi too); a cosine similarity of at
    least `threshold` means the same message. Copies are grouped (if A is like B and B like
    C, all three are one group) and the most-liked copy of each group is kept (the first
    one on a tie).
    """
    if len(texts) != len(likes):
        raise ValueError("texts and likes must have the same length")
    comparable = [_comparable(text) for text in texts]
    candidates = [i for i, text in enumerate(comparable) if len(text.split()) >= min_words]
    if len(candidates) < 2:
        return {}
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
    matrix = vectorizer.fit_transform([comparable[i] for i in candidates])
    similar = (matrix @ matrix.T).tocoo()  # rows are unit length, so this is the cosine

    parent = list(range(len(candidates)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, score in zip(similar.row, similar.col, similar.data, strict=True):
        if a < b and score >= threshold:
            parent[root(int(b))] = root(int(a))

    groups: dict[int, list[int]] = {}
    for position, index in enumerate(candidates):
        groups.setdefault(root(position), []).append(index)
    duplicates: dict[int, int] = {}
    for members in groups.values():
        keep = max(members, key=lambda i: (likes[i], -i))
        duplicates.update({i: keep for i in members if i != keep})
    return duplicates


# --- videos: sponsorship hint (FR-11) ---------------------------------------------

_SPONSOR = re.compile(
    r"(?<![\w#])(#ad|#sponsored|sponsored|sponsorship|paid promotion|paid partnership"
    r"|partnership|gifted)(?![\w])",
    re.IGNORECASE,
)
_NOT_SPONSORED = re.compile(
    r"\b(not|no|non|un|isn'?t|wasn'?t|without)[\s-]*(a\s+)?"
    r"(sponsored|sponsorship|paid promotion|paid partnership|partnership)",
    re.IGNORECASE,
)
# Lines like "For collaboration or partnership enquiries: name@mail.com" are about doing
# business with the channel, not about this video.
_CONTACT_LINE = re.compile(r"@|e-?mail|contact|enquir|inquir|business|reach (me|us)", re.I)


def sponsor_hint(title: str, description: str) -> str:
    """The first sponsorship phrase in the title or description (lower case), or "".

    Whole words only (so "#adventure" is not "#ad"), negations are ignored ("not
    sponsored"), and so are contact lines. It is a hint, not a fact (`is_sponsored_hint`).
    """
    for line in [title, *description.splitlines()]:
        if _CONTACT_LINE.search(line):
            continue
        line = _NOT_SPONSORED.sub(" ", line)
        match = _SPONSOR.search(line)
        if match:
            return match.group(1).lower()
    return ""


# --- one run file ------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedComment:
    comment_id: str
    video_id: str
    text: str  # cleaned
    like_count: int
    published_at: str
    language: Language
    copies: int = 0  # how many duplicates of this comment were removed


@dataclass(frozen=True)
class PreparedRun:
    comments: list[PreparedComment]  # English and Hindi only, duplicates removed
    sponsor_hints: dict[str, str]  # video_id -> phrase, only flagged videos
    counts: dict[str, int] = field(default_factory=dict)


def prepare_run(run: dict[str, Any]) -> PreparedRun:
    """Comments ready for the LLM, plus sponsorship hints, from a run file's parsed JSON.

    counts: `comments` (all), `empty` (nothing left after cleaning), `repeated_id`,
    `lang_en` / `lang_hi` / `lang_hinglish` / `lang_other`, `duplicates_removed`, `kept`,
    `videos`, `sponsored_videos`.
    """
    counts: Counter[str] = Counter()
    hints: dict[str, str] = {}
    candidates: list[PreparedComment] = []
    seen: set[str] = set()
    for record in run.get("videos", []):
        details = record.get("details") or {}
        video_id = str(details.get("video_id") or "")
        counts["videos"] += 1
        hint = sponsor_hint(str(details.get("title") or ""), str(details.get("description") or ""))
        if hint:
            hints[video_id] = hint
        for comment in (record.get("comments") or {}).get("comments") or []:
            counts["comments"] += 1
            comment_id = str(comment.get("comment_id") or "")
            if comment_id in seen:
                counts["repeated_id"] += 1
                continue
            seen.add(comment_id)
            text = clean_text(str(comment.get("text") or ""))
            if not text:
                counts["empty"] += 1
                continue
            language = detect_language(text)
            counts[f"lang_{language}"] += 1
            if language not in ANALYSED_LANGUAGES:
                continue
            candidates.append(
                PreparedComment(
                    comment_id=comment_id,
                    video_id=video_id,
                    text=text,
                    like_count=int(comment.get("like_count") or 0),
                    published_at=str(comment.get("published_at") or ""),
                    language=language,
                )
            )
    duplicates = find_duplicates([c.text for c in candidates], [c.like_count for c in candidates])
    copies = Counter(duplicates.values())
    kept = [
        replace(c, copies=copies.get(i, 0))
        for i, c in enumerate(candidates)
        if i not in duplicates
    ]
    counts["duplicates_removed"] = len(duplicates)
    counts["kept"] = len(kept)
    counts["sponsored_videos"] = len(hints)
    return PreparedRun(kept, hints, dict(counts))
