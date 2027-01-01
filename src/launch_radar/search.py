"""Find a product's videos by running several searches and merging the results (FR-02)."""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from datetime import datetime

import httpx

from launch_radar.youtube import MAX_RESULTS_PER_PAGE, VideoHit, YouTubeClient

logger = logging.getLogger(__name__)

# Generic on purpose, so they work for any product type (phones, cars, ...).
QUERY_TEMPLATES = (
    "{product} review",
    "{product} unboxing",
    "{product} first impressions",
    "{product} review hindi",
)

# Protects the daily search budget: the risk register plans 4 to 8 searches per run.
MAX_QUERIES = 8

# Decision D12: at most 50 new videos per run.
MAX_VIDEOS = 50


def _clean(text: str) -> str:
    return " ".join(text.split())


def build_queries(product_name: str, keywords: Iterable[str] = ()) -> list[str]:
    """Build the search texts for a product: 4 templates, then one per extra keyword."""
    product = _clean(product_name)
    if not product:
        raise ValueError("Product name cannot be empty")

    candidates = [template.format(product=product) for template in QUERY_TEMPLATES]
    candidates += [f"{product} {word}" for word in map(_clean, keywords) if word]

    queries: list[str] = []
    seen: set[str] = set()
    for query in candidates:
        if query.casefold() not in seen:
            seen.add(query.casefold())
            queries.append(query)

    if len(queries) > MAX_QUERIES:
        logger.warning(
            "Dropping %d extra query(s) to stay within %d: %s",
            len(queries) - MAX_QUERIES,
            MAX_QUERIES,
            queries[MAX_QUERIES:],
        )
    return queries[:MAX_QUERIES]


def _is_retryable(exc: httpx.HTTPError) -> bool:
    """A timeout or YouTube server error affects one query; anything else affects all."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.is_server_error
    return isinstance(exc, httpx.TransportError)


def _merge_round_robin(
    result_lists: Sequence[list[VideoHit]], limit: int, known: Collection[str] = ()
) -> list[VideoHit]:
    """Take rank 1 of every list, then rank 2, ..., keeping each video once and leaving out
    the known ones."""
    merged: list[VideoHit] = []
    seen: set[str] = set(known)
    longest = max((len(hits) for hits in result_lists), default=0)
    for rank in range(longest):
        for hits in result_lists:
            if rank < len(hits) and hits[rank].video_id not in seen:
                seen.add(hits[rank].video_id)
                merged.append(hits[rank])
                if len(merged) == limit:
                    return merged
    return merged


def collect_videos(
    client: YouTubeClient,
    product_name: str,
    keywords: Iterable[str] = (),
    max_videos: int = MAX_VIDEOS,
    *,
    published_after: datetime | None = None,
    known: Collection[str] = (),
) -> list[VideoHit]:
    """Run every query for the product and return up to `max_videos` unique videos that are
    not in `known`, optionally only those published after a moment (FR-06).

    Refuses to start if the search budget cannot cover all queries (NFR-03). A server
    error or timeout on one query is logged and skipped (NFR-04); other errors raise.
    """
    if max_videos < 1:
        raise ValueError("max_videos must be at least 1")
    queries = build_queries(product_name, keywords)
    client.quota.ensure_can_afford(search_calls=len(queries))

    result_lists: list[list[VideoHit]] = []
    for query in queries:
        try:
            result_lists.append(client.search_videos(
                query, max_results=MAX_RESULTS_PER_PAGE, published_after=published_after))
        except httpx.HTTPError as exc:
            if not _is_retryable(exc):
                raise
            logger.warning("Search failed for %r, continuing without it (%r)", query, exc)

    videos = _merge_round_robin(result_lists, max_videos, known)
    total = sum(len(hits) for hits in result_lists)
    unique = len({hit.video_id for hits in result_lists for hit in hits})
    logger.info(
        "Search: %d/%d queries ok, %d results, %d duplicates removed, %d videos kept (limit %d)",
        len(result_lists),
        len(queries),
        total,
        total - unique,
        len(videos),
        max_videos,
    )
    return videos
