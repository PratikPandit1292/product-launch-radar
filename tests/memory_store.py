"""An in-memory stand-in for `db.store.Store`, for the modules that read saved analyses."""

from collections.abc import Iterable
from datetime import datetime
from typing import Any

Record = dict[str, Any]


class MemoryStore:
    """Takes and returns the same records as the real store, one product at a time."""

    def __init__(self) -> None:
        self.extractions: dict[str, dict[tuple[str, str], Record]] = {}
        self.topic_maps: dict[str, Record] = {}
        self.scores: dict[str, tuple[list[Record], list[Record]]] = {}
        self.cards: dict[str, list[Record]] = {}
        self.purged_at: list[datetime] = []

    def add_video(self, product: str, video_id: str, aspects: list[Record], *,
                  overall: str = "positive", status: str = "ok", language: str = "en",
                  red_flags: Iterable[Record] = (), published_at: str = "",
                  sponsor_group: str = "organic") -> None:
        self.extractions.setdefault(product, {})["video", video_id] = {
            "source_type": "video", "product": product, "video_id": video_id,
            "language": language, "status": status, "prompt_version": "v2",
            "published_at": published_at, "sponsor_group": sponsor_group,
            "combined": {"overall_sentiment": overall, "aspects": aspects, "claims": [],
                         "red_flags": list(red_flags)},
        }

    def add_comments(self, product: str, video_id: str, rows: list[Record], *,
                     sponsor_group: str = "organic") -> None:
        self.extractions.setdefault(product, {})["comments", video_id] = {
            "source_type": "comments", "product": product, "video_id": video_id,
            "sponsor_group": sponsor_group, "comments": rows,
        }

    def load_extractions(self, product: str) -> list[Record]:
        """Videos first, then comments, like the real store."""
        found = self.extractions.get(product, {})
        return [found[key] for key in sorted(found, key=lambda k: (k[0] != "video", k[1]))]

    def save_topic_map(self, record: Record) -> None:
        self.topic_maps[record["product"]] = record

    def load_topic_map(self, product: str) -> Record | None:
        return self.topic_maps.get(product)

    def save_scores(self, product: str, aspect_rows: Iterable[Record],
                    overall_rows: Iterable[Record]) -> None:
        self.scores[product] = (list(aspect_rows), list(overall_rows))

    def save_cards(self, product: str, cards: Iterable[Record]) -> None:
        self.cards[product] = list(cards)

    def load_cards(self, product: str) -> list[Record]:
        return self.cards.get(product, [])

    def purge(self, now: datetime) -> dict[str, int]:
        self.purged_at.append(now)
        return {}
