"""Get transcripts and comments ready for the LLM (M2).

- `clean_text()` (FR-08): removes caption tags such as `[Music]` or `[संगीत]`, decodes
  HTML entities and collapses whitespace. It changes nothing else (no case, punctuation
  or word changes), so evidence quotes can still be checked against the text.
- `chunk_text()` (FR-12): cuts a long text into overlapping pieces of about
  `max_words` words, preferring to cut at a sentence end, so each LLM call gets a
  right-sized piece and an opinion on a border is seen whole in at least one piece.

Both are pure functions: no network, no files, no clock.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass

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
