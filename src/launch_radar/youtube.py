"""Small client for the YouTube Data API v3."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from launch_radar.quota import QuotaTracker

logger = logging.getLogger(__name__)

BASE_URL = "https://www.googleapis.com/youtube/v3"
API_KEY_HEADER = "X-goog-api-key"  # Google's documented header for API keys
MAX_RESULTS_PER_PAGE = 50
MAX_COMMENTS_PER_VIDEO = 100  # FR-04, and YouTube's maximum for one commentThreads.list call

# Values of Video.comments_status in the data model.
CommentsStatus = Literal["ok", "disabled", "not_found", "error"]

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


@dataclass(frozen=True)
class Comment:
    """One top-level comment. Author fields are dropped on purpose (D5)."""

    comment_id: str
    video_id: str
    text: str
    like_count: int
    published_at: str

    @classmethod
    def from_api(cls, item: dict[str, Any], video_id: str) -> Comment:
        top = item["snippet"]["topLevelComment"]
        snippet = top["snippet"]
        return cls(
            comment_id=top["id"],
            video_id=video_id,
            text=snippet["textDisplay"],
            like_count=int(snippet.get("likeCount", 0)),
            published_at=snippet["publishedAt"],
        )


@dataclass(frozen=True)
class CommentsResult:
    """What happened when fetching one video's comments, plus the comments themselves."""

    video_id: str
    status: CommentsStatus
    comments: list[Comment] = field(default_factory=list)


@dataclass(frozen=True)
class CommentLookup:
    """Comments fetched again by ID. An ID in neither `comments` nor `failed` is one
    YouTube no longer has (deleted or made private)."""

    comments: list[Comment] = field(default_factory=list)
    updated_at: dict[str, str] = field(default_factory=dict)  # comment ID -> last edit
    failed: list[str] = field(default_factory=list)  # IDs whose request or answer failed


def error_reason(response: httpx.Response) -> str | None:
    """The `reason` YouTube puts in an error body, e.g. "commentsDisabled"."""
    try:
        return str(response.json()["error"]["errors"][0]["reason"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None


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

    def _get(self, endpoint: str, params: dict[str, str | int]) -> httpx.Response:
        """Every API request goes through here.

        The key travels in the X-goog-api-key header, never in the URL, so it cannot
        leak through error messages, tracebacks or logs (they all include the URL).
        """
        return self._http.get(
            f"{BASE_URL}/{endpoint}",
            params=params,
            headers={API_KEY_HEADER: self._api_key},
        )

    def search_videos(
        self, query: str, max_results: int = 20, published_after: datetime | None = None
    ) -> list[VideoHit]:
        """One search.list call, optionally only for videos published after a moment."""
        if not 1 <= max_results <= MAX_RESULTS_PER_PAGE:
            raise ValueError(f"max_results must be 1 to {MAX_RESULTS_PER_PAGE}")
        self._quota.charge("search.list")
        params: dict[str, str | int] = {
            "part": "snippet", "q": query, "type": "video", "maxResults": max_results}
        if published_after is not None:
            params["publishedAfter"] = published_after.astimezone(UTC).strftime(
                "%Y-%m-%dT%H:%M:%SZ")
        response = self._get("search", params)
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
            response = self._get(
                "videos",
                {"part": "snippet,contentDetails,statistics", "id": ",".join(batch)},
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

    def get_comments(
        self, video_id: str, max_results: int = MAX_COMMENTS_PER_VIDEO, *,
        newest_first: bool = False,
    ) -> CommentsResult:
        """Fetch a video's top (or newest) comments with one commentThreads.list call (1 unit).

        Comments turned off, a missing video, a server error or a timeout give a status
        instead of an exception, so one video never stops a run (NFR-04). Other errors,
        such as an invalid API key, raise because they would fail for every video.
        """
        if not 1 <= max_results <= MAX_COMMENTS_PER_VIDEO:
            raise ValueError(f"max_results must be 1 to {MAX_COMMENTS_PER_VIDEO}")
        self._quota.charge("commentThreads.list")
        try:
            response = self._get(
                "commentThreads",
                {
                    "part": "snippet",
                    "videoId": video_id,
                    "maxResults": max_results,
                    "order": "time" if newest_first else "relevance",
                    "textFormat": "plainText",
                },
            )
        except httpx.TransportError as exc:
            logger.warning("Comments for %s failed: %r", video_id, exc)
            return CommentsResult(video_id, "error")

        if response.status_code == 403 and error_reason(response) == "commentsDisabled":
            return CommentsResult(video_id, "disabled")
        if response.status_code == 404:
            return CommentsResult(video_id, "not_found")
        if response.is_server_error:
            logger.warning("Comments for %s failed: HTTP %d", video_id, response.status_code)
            return CommentsResult(video_id, "error")
        response.raise_for_status()

        comments: list[Comment] = []
        for item in response.json().get("items", []):
            try:
                comments.append(Comment.from_api(item, video_id))
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping a comment on %s: unparseable (%r)", video_id, exc)
        return CommentsResult(video_id, "ok", comments)

    def get_comments_by_id(self, video_of: Mapping[str, str]) -> CommentLookup:
        """Fetch known comments again with comments.list, 50 IDs and 1 unit per request.

        `video_of` maps each comment ID to its video ID. Only the text, likes and dates are
        requested, never the author (D5). YouTube may leave out a deleted comment or answer
        404 for the whole batch; then the batch is halved until only the missing ones are
        left out. A server error or timeout marks that batch failed and the rest go on
        (NFR-04). Other errors, such as an invalid API key, raise.
        """
        ids = list(video_of)
        pending = [
            ids[start : start + MAX_RESULTS_PER_PAGE]
            for start in range(0, len(ids), MAX_RESULTS_PER_PAGE)
        ]
        found = CommentLookup()
        while pending:
            batch = pending.pop(0)
            self._quota.charge("comments.list")
            try:
                response = self._get(
                    "comments",
                    {
                        "part": "id,snippet",
                        "id": ",".join(batch),
                        "textFormat": "plainText",
                        "fields": "items(id,snippet(textDisplay,likeCount,publishedAt,updatedAt))",
                    },
                )
            except httpx.TransportError as exc:
                logger.warning("%d comment(s) by ID failed: %r", len(batch), exc)
                found.failed.extend(batch)
                continue
            if response.status_code == 404:
                if len(batch) > 1:
                    middle = len(batch) // 2
                    pending[:0] = [batch[:middle], batch[middle:]]
                continue
            if response.is_server_error:
                logger.warning(
                    "%d comment(s) by ID failed: HTTP %d", len(batch), response.status_code
                )
                found.failed.extend(batch)
                continue
            response.raise_for_status()
            for item in response.json().get("items", []):
                try:
                    snippet = item["snippet"]
                    comment = Comment(
                        comment_id=item["id"],
                        video_id=video_of[item["id"]],
                        text=snippet["textDisplay"],
                        like_count=int(snippet.get("likeCount", 0)),
                        published_at=snippet["publishedAt"],
                    )
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("Skipping a comment fetched by ID: unparseable (%r)", exc)
                    if isinstance(item, dict) and str(item.get("id")) in video_of:
                        found.failed.append(str(item["id"]))
                    continue
                found.comments.append(comment)
                found.updated_at[comment.comment_id] = str(snippet.get("updatedAt") or "")
        return found
