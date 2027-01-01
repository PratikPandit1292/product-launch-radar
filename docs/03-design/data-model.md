# Part 5: Data model

## 5.1 Entities and main fields

| Entity | Main fields |
|---|---|
| **Product** | id, name, keywords, launch_date, window_start, window_end, status (`active`/`completed`) |
| **Run** | id, product_id, started_at, finished_at, search_calls_used, units_used, stats (JSON), status |
| **Video** | video_id, product_id, title, channel_title, published_at, duration_s, views, likes, comment_count, is_sponsored_hint, transcript_status (`ok`/`no_captions`/`blocked`/`error`), comments_status (`ok`/`disabled`/`not_found`/`error`), data_quality, language |
| **Transcript** | video_id, language, caption_type (`manual`/`auto`), text |
| **Comment** | comment_id, video_id, text, like_count, published_at, language (no author fields, D5) |
| **Extraction** | id, source_type (`video`/`comment`), source_id, aspects (JSON), overall_sentiment, claims (JSON), red_flags (JSON), model, prompt_version, created_at |
| **AspectMap** | product_id, aspect (standard name, or `other`), member (free-form name), model, prompt_version, created_at, updated_at (ADR-0006) |
| **AspectScore** | product_id, date, aspect, language, source (`video`/`comment`), group (`sponsored`/`organic`/`unknown`), positive, neutral, negative. Counts opinions: one per (item, aspect, sentiment). Only leaf rows are stored; totals over all languages, sources or groups are added up when read. A comment's group is its video's. Replaced from scratch on every run. A row without an aspect counts items by overall sentiment. Red flags are not stored here; they are counted from the extractions when read |
| **TopicCard** | product_id, aspect, summary, dislikes / likes / requests (JSON: point text plus the cited sources), comments_sent, comments_total, model, prompt_version, fingerprint (of the exact sources sent), created_at (FR-23; holds quotes, so purged after 30 days) |
| **Alert** | id, product_id, run_id, type, severity, message, evidence_refs, sent_at |
| **Report** | id, product_id, kind (`weekly`/`final`), period, content, sent_at |

### Tables (migrations 0001 and 0002)
Nine tables exist: `products`, `runs`, `videos`, `transcripts`, `comments`, `extractions`, `topic_map` (AspectMap), `aspect_scores`, `topic_cards`. Alert and Report follow in M5 as a new migration. The exact columns are in `src/launch_radar/db/models.py`. Differences from the list above:
- `products.slug` is the short name used in file paths, and is unique.
- `videos`, `transcripts` and `comments` have `fetched_at`, which the 30-day purge (NFR-07) will use. Deleting a video deletes its transcript and comments, but not its extractions.
- `transcripts` and `comments` point to the video row (`video_ref`), because the same YouTube video may belong to two products.
- `extractions` has `product_id`, for the same reason. It also has `video_id` (for a comment too), `status`, `language`, `published_at`, `sponsor_group` and `details` (pieces and quote checks of a video; likes and copies of a comment), so totals still work after the raw video is deleted. A comment that could not be labelled gets no row, so the next run tries it again.
- `runs.stats` holds the keywords, counts, stage times and `video_ids`, the videos of that run in search order. The purge removes `video_ids` after 30 days; the numbers stay. `launch-radar run` adds `analysed_at` and `reported_at` when the steps after that run are finished.
- `aspect_scores`: the group column is `sponsor_group` (`group` is a reserved SQL word) and the date is `day`. An empty `day` means the date is unknown; an empty `aspect` means the item's overall sentiment.
- `topic_cards` also has `notes` and `reviewer_quotes_sent`.

## 5.2 Relationships
- One Product has many Runs, Videos, AspectMap rows, AspectScores, Alerts, Reports.
- An AspectMap row maps one free-form aspect name (from Extractions) to one standard aspect.
- One Video has one Transcript (or none) and many Comments.
- One Video or Comment has zero or more Extractions (one per model version).
- An Alert points to the Run that produced it and the items that triggered it.

## 5.3 Uniqueness
The database enforces these rules, so a repeated run cannot add a row twice.
- `products.slug` is unique.
- One Run per (product, start time).
- `video_id` is unique per product.
- One Transcript per video.
- One Extraction per (product, source type, source, prompt version). When several versions exist, only the newest counts.
- `comment_id` is unique per video.
- One AspectMap row per (product, member): each free-form name belongs to exactly one standard aspect.
- One AspectScore per (product, date, aspect, language, source, group). Empty dates and aspects count as equal here, so they cannot repeat either.
- One current TopicCard per (product, aspect): it is written again only when its fingerprint changes.
- One weekly Report per (product, week number).

## 5.4 Raw versus derived
- **Raw:** API responses, transcript text, comment text. Kept for the window (and purged within 30 days of fetching) so analysis can be re-run when prompts or models improve, and so evidence quotes can be checked.
- **Derived:** Extractions, AspectScores, Alerts, Reports. Can be rebuilt from raw data.

## 5.5 Change over time
Each run writes AspectScore rows with a date, so trends are a query over dates. Runs are idempotent (running twice does not duplicate rows), which comes from the uniqueness rules above.
