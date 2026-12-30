# Part 2: Requirements

Each requirement is a "shall" sentence that can be checked yes or no. Priority: **M** = must, **S** = should (cut first if time runs out).

## 2.1 Functional requirements

### Collection
| ID | Requirement | Pri |
|---|---|---|
| FR-01 | The system shall accept a product name, optional extra keywords, and a launch date, and create a product record with a 28-day monitoring window. | M |
| FR-02 | The system shall search YouTube with `search.list` using at least 4 query variants per product and remove duplicate videos. | M |
| FR-03 | The system shall fetch details (views, likes, comment count, duration, description) with `videos.list` in batches of up to 50 IDs. | M |
| FR-04 | The system shall fetch up to 100 top-level comments per video using `commentThreads.list` and handle videos with comments disabled. | M |
| FR-05 | The system shall fetch transcripts where available and record a status per video (`ok`, `no_captions`, `blocked`, `error`). English is **M**; Hindi is **S** (cut first if time runs short). | M/S |
| FR-06 | After the first run, the system shall fetch only videos published since the last run (`publishedAfter`) and refresh comments for the 15 most active videos. | M |
| FR-07 | The system shall record `data_quality` per video (`full`, `partial`, `metadata_only`) and never stop a run because one video failed. | M |

### Processing
| ID | Requirement | Pri |
|---|---|---|
| FR-08 | The system shall clean transcripts and comments (join segments, remove tags such as `[Music]`, decode HTML entities, trim spaces). | M |
| FR-09 | The system shall detect the language of each item and process only English and Hindi (including romanized Hindi), counting skipped items. | S |
| FR-10 | The system shall remove duplicate and near-duplicate comments using TF-IDF cosine similarity. | M |
| FR-11 | The system shall flag likely sponsored videos using rules (`#ad`, `sponsored`, `paid promotion`, `gifted`, `partnership`). | M |
| FR-12 | The system shall split transcripts longer than a set word limit into chunks before analysis. | M |
| FR-13 | The system shall use an LLM to extract, per video, aspects, sentiment per aspect, claims, red flags, and an evidence quote for each, as JSON validated by Pydantic, with up to 3 retries. | M |
| FR-14 | The system shall classify comments in batches for sentiment and aspect using the same schema. | M |
| FR-15 | The system shall merge free-form aspects into 6 to 10 standard aspects per product (ADR-0006). | M |
| FR-16 | The system shall aggregate results by aspect, by sponsored versus organic, by language, and by day. | M |
| FR-17 | The system shall detect spikes in negative feedback and red-flag topics using rule D4. | M |

### Output
| ID | Requirement | Pri |
|---|---|---|
| FR-18 | The system shall email a weekly report for 4 weeks and a final retrospective report on day 28. | M |
| FR-19 | The system shall email an alert immediately after a run detects a spike or red flag. | M |
| FR-20 | The system shall provide a read-only dashboard with overview, aspect scores, video list with evidence quotes, timeline, and alerts. | S |
| FR-21 | The system shall stop collecting automatically after 28 days and mark the product `completed`. | M |
| FR-22 | Every statement in a report shall link back to a source video or comment. | M |
| FR-23 | For each standard aspect, a report shall give a short summary of why people feel the way they do: the main reasons for negative and positive opinions and the main requests, each point linked to the comments and videos it is based on (FR-22). Counts and quotes come from the data, never from the LLM. | M |

## 2.2 Non-functional requirements

| ID | Category | Requirement |
|---|---|---|
| NFR-01 | Performance | A first run for up to 50 videos shall finish in 10 minutes or less; incremental runs in 3 minutes or less. |
| NFR-02 | Performance | Dashboard pages shall load in under 2 seconds (they read saved results only). |
| NFR-03 | Quota | A run shall never exceed the daily YouTube budget. The code keeps two counters: `search.list` calls (internal limit 80 per day, default bucket is 100) and all other units (internal limit 8,000 per day, default is 10,000). It logs both per run and refuses to start a run that would exceed either limit. Daily quota resets at midnight Pacific Time. `[VERIFY]` |
| NFR-04 | Reliability | A failure on one video, comment set, or LLM call shall be logged with a reason and shall not stop the run. |
| NFR-05 | Security | Secrets live only in `.env`. `.env` is gitignored, `.env.example` is committed, and CI runs secret scanning. |
| NFR-06 | Cost | Total running cost shall be 0 rupees. Only free tiers are used. If rate-limited, the system slows down rather than paying. |
| NFR-07 | Data | Stored YouTube API data (titles, descriptions, comment text, metadata) shall be deleted or refreshed at most 30 days after it was fetched; the 28-day window fits inside this. Sentiment and other derived metrics may be kept longer only after accepting YouTube's derived-metrics amendment (the policy mentions up to 36 months) `[VERIFY]`. No commenter names or IDs are stored (D5, D6). A purge job runs daily. |
| NFR-08 | Maintainability | Code shall pass `ruff` and `mypy`, have tests with at least 70% coverage on core logic, and pass CI before merging (D9). |
| NFR-09 | Observability | Each run shall log stage timings, counts (videos, transcripts ok/failed, comments), units used, and LLM calls. |
| NFR-10 | Accuracy | Sentiment accuracy shall be at least 80% overall and at least 70% on Hindi/Hinglish on the labelled set (D1). |

## 2.3 Constraints
- One developer, about 4 to 5 hours per day `[YOU]`
- Free-tier LLM and free YouTube quota only `[YOU]`
- YouTube is the only data source in v1 `[YOU]`
- Runs locally first; deployment is optional later `[DRAFT]`

## 2.4 Assumptions `[DRAFT]`
1. Launch products such as phones have enough review videos (30 or more) with captions.
2. Hindi auto-captions are good enough to extract opinions, though less accurate than English.
3. A free-tier LLM can process about 50 videos plus comments within the time target.
4. The `youtube-transcript-api` library keeps working from a home connection.
5. Email delivery through SMTP with an app password works for a demo.
6. One user, no login, is acceptable for v1.
