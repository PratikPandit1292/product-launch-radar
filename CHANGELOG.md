# Changelog

All notable changes to Product Launch Radar. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow the milestones:
M1 = 0.1.0, M2 = 0.2.0, M3 = 0.3.0, and v1.0.0 at M6 (`docs/05-project/roadmap.md`).
Every pull request adds one line under **[Unreleased]**.

## [Unreleased]

### Added
- `python -m launch_radar.refresh` fetches the answer keys' comments, videos and transcripts
  again by ID, so accuracy can still be measured after the 30-day deletion; `evaluate` and
  `recheck` read the refreshed files (NFR-07, NFR-10).
- PostgreSQL foundation: 9 tables built by migration 0001, `launch-radar db upgrade` and
  `launch-radar db status`, and database tests on a real PostgreSQL in CI. The other commands
  still use JSON files (ADR-0003 accepted, M4 step 1).
- `launch-radar db import`: copies the saved JSON files (runs, analyses, comment labels, topics,
  report cards) into the database through the new `db/store.py`, with their original dates so
  the 30-day deletion stays right; migration 0002 (M4 step 2, part 1).
- `launch-radar topics "iPhone 17" --move NAME TOPIC` corrects the topic mapping without an LLM
  call, now that it is no longer a file to edit (ADR-0006).
- `launch-radar watch "iPhone 18" --launch 2027-09-18 -k camera` starts a product's 28-day window on
  its launch date and remembers its keywords; `launch-radar watch` lists the products. Outside
  the window `collect` does nothing, and after it the product is marked completed (FR-01, FR-21,
  ADR-0005).
- Run history: every `collect` run is saved when it starts, failed and killed ones too, and
  `launch-radar history "iPhone 17"` lists them. The YouTube limits now count per day (from
  midnight Pacific time) over all products, instead of per run (NFR-03).
- The run calendar: which days of the 28 have a collection run or a report, with one catch-up
  run after missed days (D11, FR-18).
- `launch-radar run` does everything that is due today for every watched product: 30-day
  clean-up, collect, extract, comments, topics, totals and the weekly report. Unfinished work
  goes on at the next start, two runs never overlap, and each run writes a log with step times
  to `data/logs/`; `--dry-run` only says what is due (D11, FR-21, NFR-04, NFR-07, NFR-09).
- `launch-radar schedule on`, `off` and `status`: a Windows task starts `launch-radar run` every
  evening at 19:00, with second tries at 21:00 and 23:00 and a catch-up start after the laptop
  was off. It needs no admin rights or password (D3).
- `launch-radar db backup` saves the whole database in `data/backups/`; `launch-radar run` does
  it once a day. The newest 7 are kept, and each one is deleted when the oldest YouTube data
  inside it is due (NFR-07). `db status` shows the last one.
- `launch-radar db restore <file> --yes` replaces the database with a backup, all or nothing. It
  first saves the current database, and afterwards updates old tables and deletes data that is
  too old by now (NFR-07).

### Changed
- `launch-radar collect` of a watched product fetches only what is new: videos published since
  the last good run (the first run starts 7 days before the launch), the newest comments of the
  15 videos that gained the most, and whatever failed before. `extract` and `comments` then
  still find every unfinished video of the launch (FR-06).
- At most 50 new videos per run, instead of 50 per product (D12).
- `launch-radar collect` also saves each run to the database, so it now needs `DATABASE_URL`.
  The database is checked before any quota is spent. Run files are still written, for the
  evaluation tools (M4 step 2, part 2).
- `launch-radar extract` and `launch-radar comments` read the newest run from the database, save
  their results there and use it to skip finished work. `--run` still takes a run file
  (M4 step 2, part 3).
- `launch-radar topics`, `totals` and `report`, and the video scoring, read from the database
  and save to it, so they now need `DATABASE_URL`. No command writes JSON copies of its results
  any more; old ones are still deleted after 30 days (M4 step 2, part 4).
- `extract`, `comments` and the report's topic cards send up to 4 LLM calls at the same time,
  still within each provider's free pace; results are saved and shown in the same order as
  before (NFR-01, not met yet: see R7).

### Fixed
- Run files no longer keep reused comments and transcripts past 30 days: they record when each
  part was really fetched, and the clean-up in `collect` removes the parts that are too old
  (NFR-07).
- A video whose every piece failed came back from the database with the verdict "None" as text.

### Security
- CI scans the full git history and every PR for secrets with gitleaks (pinned version and
  checksum), with extra rules for Google keys, Groq keys and database passwords (NFR-05).

## [0.3.0] - 2026-12-30: M3, aggregation and evaluation

Summary and numbers: `docs/05-project/m3-summary.md`.

### Added
- Comment preparation: language (en / hi / Hinglish), near-duplicate removal (TF-IDF) and
  sponsorship hints from the title and description (FR-09, FR-10, FR-11) (#21).
- Answer key: 100 hand-labelled comments in sheets checked by `goldset save`, stored as IDs
  and labels only (D2) (#22, #23); a blind re-check of all labels (#26, #27); 60 fresh
  comments for a fair final check (#29).
- `launch-radar comments`: comment sentiment and topics in batches of up to 50, with the
  same main/backup failover as transcripts (FR-14) (#24).
- `python -m launch_radar.evaluate`: comment accuracy with a 95% range, macro F1 and a
  confusion table, overall, per language and per product (NFR-10) (#25); `--prompt` to
  compare prompt versions, and comment prompt c2 (#28).
- `launch-radar topics`: merges free-form topic names into 6 to 10 standard topics per
  product, reused on later runs (FR-15, ADR-0006 accepted) (#31).
- `launch-radar totals`: counts opinions per topic, source (reviewers / audience),
  language, sponsorship and day, with no LLM call (FR-16) (#32).
- `launch-radar report`: one topic card per standard topic with a short "why" summary,
  likes, dislikes and requests, every point linked to the comments and videos it cites;
  numbers and quotes come from code, never from the LLM (FR-22, FR-23) (#33).
- `python -m launch_radar.videoscore`: scores video extractions against 223 hand-checked
  features of 10 videos (#34).
- Report section "Paid vs organic reviews": reviewers' verdicts and audience comments per
  sponsorship group (US-04) (#35).

### Changed
- The Groq backup uses reasoning "low" for comments, so 50-comment batches fit its
  8,000 tokens a minute (#30).
- The video answer key is feature-level (every judged feature with a topic and a
  sentiment) instead of "overall plus top 3 topics" (#34).
- Comment prompt c1 stays the default after the final check (83.5% overall, 85% Hindi);
  ADR-0004 confirmed (#28, #29).

## [0.2.0] - 2026-12-24: M2, LLM extraction

### Added
- Extraction form (Pydantic) and an evidence fact-checker that drops quotes not found in
  the source text (FR-13) (#14).
- Text cleaning and chunking before the LLM (FR-08, FR-12) (#15).
- LLM client with backoff, rate-limit handling and a Groq adapter (#16); a Gemini adapter
  on the Interactions API (#17).
- Transcript prompt v2 and `python -m launch_radar.compare` to compare models and prompts on
  the same pieces (#18); the choice recorded in ADR-0004: Gemini Flash-Lite main, Groq
  backup (#19).
- `launch-radar extract`: per-video aspects, sentiment, claims and red flags with main/backup
  failover, idempotent per prompt version (#20).

## [0.1.0] - 2026-12-14: M1, collector

### Added
- YouTube search with a quota counter (#1), query variants with duplicate removal (FR-02)
  (#5), video details in batches of 50 (FR-03) (#4), top comments per video (FR-04) (#6).
- English and Hindi transcripts behind a `TranscriptProvider` interface (FR-05, ADR-0001) (#7).
- JSON file cache with a 30-day purge (ADR-0003, NFR-07) (#10).
- The collector pipeline and run file per product (#11), and the `launch-radar collect`
  command (#13).
- Settings from `.env` via python-dotenv (#8); project rules in CLAUDE.md (#2); ADR-0007
  (multi-tenancy, v2) proposed (#9).

### Fixed
- Quota split into a search-call counter and a units counter (NFR-03) (#3).
- The API key is sent in a header, so it never appears in URLs or error messages (#12).

## M0 - 2026-12-04: scaffold

### Added
- Project scaffold with ruff, mypy (strict) and pytest; CI on every push; settings and
  logging skeleton; pre-commit hooks; PR and issue templates; the `docs/` folder.
