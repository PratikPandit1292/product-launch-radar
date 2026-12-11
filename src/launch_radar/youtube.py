"""Small client for the YouTube Data API v3."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from launch_radar.quota import QuotaTracker

BASE_URL = "https://www.googleapis.com/youtube/v3"
MAX_RESULTS_PER_PAGE = 50


@dataclass(frozen=True)
class VideoHit:
    """One search result: just enough to fetch details later."""

    video_id: str
    title: str
    channel_title: str
    published_at: str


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
