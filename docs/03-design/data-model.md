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
| **AspectMap** | product_id, aspect (standard name, or `other`), member (free-form name), model, prompt_version, created_at, updated_at (ADR-0006; a JSON file per product until M4) |
| **AspectScore** | product_id, date, aspect, language, source (`video`/`comment`), group (`sponsored`/`organic`/`unknown`), positive, neutral, negative. Counts opinions: one per (item, aspect, sentiment). Only leaf rows are stored; totals over all languages, sources or groups are added up when read. A comment's group is its video's. Until M4: `data/totals/<product>.json`, rebuilt from scratch on every run, also holding the same counts per item without an aspect (overall sentiment) and red flags per type |
| **TopicCard** | product_id, aspect, summary, dislikes / likes / requests (JSON: point text plus the cited sources), comments_sent, comments_total, model, prompt_version, fingerprint (of the exact sources sent), created_at (FR-23; until M4 `data/reports/<product>/cards.json`, holding quotes, so purged after 30 days) |
| **Alert** | id, product_id, run_id, type, severity, message, evidence_refs, sent_at |
| **Report** | id, product_id, kind (`weekly`/`final`), period, content, sent_at |

## 5.2 Relationships
- One Product has many Runs, Videos, AspectMap rows, AspectScores, Alerts, Reports.
- An AspectMap row maps one free-form aspect name (from Extractions) to one standard aspect.
- One Video has one Transcript (or none) and many Comments.
- One Video or Comment has zero or more Extractions (one per model version).
- An Alert points to the Run that produced it and the items that triggered it.

## 5.3 Uniqueness
- `video_id` is unique per product.
- `comment_id` is unique per video.
- One AspectMap row per (product, member): each free-form name belongs to exactly one standard aspect.
- One AspectScore per (product, date, aspect, language, source, group).
- One current TopicCard per (product, aspect): it is written again only when its fingerprint changes.
- One weekly Report per (product, week number).

## 5.4 Raw versus derived
- **Raw:** API responses, transcript text, comment text. Kept for the window (and purged within 30 days of fetching) so analysis can be re-run when prompts or models improve, and so evidence quotes can be checked.
- **Derived:** Extractions, AspectScores, Alerts, Reports. Can be rebuilt from raw data.

## 5.5 Change over time
Each run writes AspectScore rows with a date, so trends are a query over dates. Runs are idempotent (running twice does not duplicate rows), which comes from the uniqueness rules above.
