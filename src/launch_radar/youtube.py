"""Small client for the YouTube Data API v3."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

from launch_radar.quota import QuotaTracker

logger = logging.getLogger(__name__)

BASE_URL = "https://www.googleapis.com/youtube/v3"
MAX_RESULTS_PER_PAGE = 50

# ISO 8601 durations as YouTube returns them, e.g. PT1H2M3S, P1DT2H, P0D.
_DURATION_RE = re.compile(
    r"P(?:(?P<weeks>\d+)W)?(?:(?P<days>\d+)D)?"
    r"(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?"
)
_DURATION_SECONDS = {"weeks": 604_800, "days": 86_400, "hours": 3_600, "minutes": 60, "seconds": 1}


def parse_duration(value: str) -> int:
    """Convert a YouTube ISO 8601 duration such as "PT1H2M3S" to seconds."""
    match = _DURATION_RE.fullmatch(value)
    parts = match.groupdict() if match else {}
    if not any(parts.values()):
        raise ValueError(f"Invalid duration: {value!r}")
    return sum(int(n) * _DURATION_SECONDS[unit] for unit, n in parts.items() if n)


@dataclass(frozen=True)
class VideoHit:
    """One search result: just enough to fetch details later."""

    video_id: str
    title: str
    channel_title: str
    published_at: str


@dataclass(frozen=True)
class VideoDetails:
    """Metadata and statistics for one video (the Video entity in the data model)."""

    video_id: str
    title: str
    description: str
    channel_title: str
    published_at: str
    duration_s: int
    views: int
    likes: int | None  # None when the creator hides the count
    comment_count: int | None  # None when comments are disabled or hidden

    @classmethod
    def from_api(cls, item: dict[str, Any]) -> VideoDetails:
        snippet = item["snippet"]
        stats = item["statistics"]
        return cls(
            video_id=item["id"],
            title=snippet["title"],
            description=snippet.get("description", ""),
            channel_title=snippet["channelTitle"],
            published_at=snippet["publishedAt"],
            duration_s=parse_duration(item["contentDetails"]["duration"]),
            views=int(stats["viewCount"]),
            likes=_optional_int(stats.get("likeCount")),
            comment_count=_optional_int(stats.get("commentCount")),
        )


def _optional_int(value: str | None) -> int | None:
    return None if value is None else int(value)


class YouTubeClient:
    def __init__(
        self,
        api_key: str,
        quota: QuotaTracker,
        http: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._quota = quota
        self._http = http or httpx.Client(timeout=30.0)

    @property
    def quota(self) -> QuotaTracker:
        """The tracker this client charges, for pre-run checks on the same counters."""
        return self._quota

    def search_videos(self, query: str, max_results: int = 20) -> list[VideoHit]:
        if not 1 <= max_results <= MAX_RESULTS_PER_PAGE:
            raise ValueError(f"max_results must be 1 to {MAX_RESULTS_PER_PAGE}")
        self._quota.charge("search.list")
        response = self._http.get(
            f"{BASE_URL}/search",
            params={
                "part": "snippet",
                "q": query,
                "type": "video",
                "maxResults": max_results,
                "key": self._api_key,
            },
        )
        response.raise_for_status()
        items = response.json().get("items", [])
        return [
            VideoHit(
                video_id=item["id"]["videoId"],
                title=item["snippet"]["title"],
                channel_title=item["snippet"]["channelTitle"],
                published_at=item["snippet"]["publishedAt"],
            )
            for item in items
        ]

    def get_video_details(self, video_ids: list[str]) -> list[VideoDetails]:
        """Fetch details in batches of 50, charging one videos.list unit per batch.

        Videos YouTube does not return (deleted or private) and items that cannot be
        parsed are skipped with a log line, so one bad video never stops a run (FR-07).
        """
        unique_ids = list(dict.fromkeys(video_ids))
        details: list[VideoDetails] = []
        for start in range(0, len(unique_ids), MAX_RESULTS_PER_PAGE):
            batch = unique_ids[start : start + MAX_RESULTS_PER_PAGE]
            self._quota.charge("videos.list")
            response = self._http.get(
                f"{BASE_URL}/videos",
                params={
                    "part": "snippet,contentDetails,statistics",
                    "id": ",".join(batch),
                    "key": self._api_key,
                },
            )
            response.raise_for_status()
            for item in response.json().get("items", []):
                try:
                    details.append(VideoDetails.from_api(item))
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning(
                        "Skipping video %s: unparseable details (%r)", item.get("id"), exc
                    )
        missing = set(unique_ids) - {d.video_id for d in details}
        if missing:
            logger.info("%d video(s) skipped (not returned or unparseable)", len(missing))
        return details
