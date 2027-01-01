# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Product Launch Radar tracks how a product launch is received on YouTube. For each product it collects videos, transcripts and comments over a 28-day window. It then uses an LLM to extract aspects and sentiment, aggregates the results, and sends weekly reports and spike alerts. It is a solo learning and portfolio project, built in milestones M0 to M6 (`docs/05-project/roadmap.md`). M0 (scaffold), M1 (Collector, `launch-radar collect`), M2 (LLM extraction, `launch-radar extract`) and M3 (closed 2026-12-30, v0.3.0, `docs/05-project/m3-summary.md`) are done; M4 is in progress (step 1, the database foundation, and step 2, every command on the database, are built), including the items carried from M3 (roadmap M4 row). M3 built: comment preparation, the hand-labelled answer key (`eval/labels/`) and comment labelling (`launch-radar comments`) the comment accuracy report (`launch_radar.evaluate`) and the blind label re-check (`launch_radar.recheck`) and the fresh final check (`launch_radar.freshset`, NFR-10 met) and topic merging (`launch-radar topics`, ADR-0006) and totals (`launch-radar totals`, FR-16) and the first report with topic cards (`launch-radar report`, FR-22/23) and video scoring against the feature-level answer key (`launch_radar.videoscore`, baseline) and the paid vs organic report section (US-04).

## Commands

On Windows, run these from the activated `.venv`:

```
pip install -e ".[dev]"          # install the package and dev tools
ruff check .                     # lint (CI)
mypy src                         # strict type check, src only (CI)
pytest                           # all tests (CI)
pytest tests/test_quota.py::test_unknown_method_is_rejected   # a single test
pytest --cov=launch_radar        # coverage (target: 70% on core logic, NFR-08)
pre-commit run --all-files       # ruff --fix plus whitespace, EOF and YAML/TOML checks
pytest -m smoke                  # real-network smoke tests, run by hand, never in CI
launch-radar watch "iPhone 18" --launch 2027-09-18 -k camera   # FR-01: start a product's 28-day window (free); without a product, lists them
launch-radar history "iPhone 17"             # collection runs, failed ones too (free)
launch-radar collect "iPhone 17" -k camera   # real M1 run: writes data/runs/<product>/<time>.json
launch-radar extract "iPhone 17" --limit 3   # real M2 run (free LLM calls): saves to the database
launch-radar comments "iPhone 17" --limit 3  # real M3 run (free LLM calls): saves to the database
launch-radar report "iPhone 17"              # FR-22/23 (about 10 free LLM calls, 0 when unchanged): topic cards (saved in the database), writes data/reports/<product>/<date>.md
launch-radar totals "iPhone 17"              # FR-16 (no LLM, free): counts opinions per topic/source/language/sponsorship/day, saves the counts
launch-radar topics "iPhone 17"              # FR-15 (1 free LLM call): merges topic names into 6-10 standard topics, saves the mapping (--fresh regroups)
launch-radar topics "iPhone 17" --move "battery life" battery   # correct the mapping (no LLM, no key needed)
launch-radar db upgrade                      # build the PostgreSQL tables or bring them up to date (needs DATABASE_URL); safe to repeat
launch-radar db status                       # database, version and rows per table
launch-radar db import                       # copy the saved JSON files in data/ into the database; safe to repeat
python -m launch_radar.compare               # LLM comparison (spends free Groq/Gemini calls): writes data/eval/compare-<time>/
python -m launch_radar.goldset make          # answer-key sheets to label by hand: data/eval/labelling/ (then `save` -> eval/labels/)
python -m launch_radar.evaluate --only main --prompt c2   # comment accuracy vs the answer key (free Gemini/Groq calls): writes data/eval/accuracy-<time>/
python -m launch_radar.freshset make          # 60 fresh comments (not in the answer key) to label for the final check: data/eval/fresh/ (then `save` -> eval/labels/fresh_comments.csv)
python -m launch_radar.recheck make           # blind re-check sheet of all answer-key comments: data/eval/recheck/ (then `save` -> eval/labels/comments.csv)
python -m launch_radar.videoscore save        # checked video draft labels -> eval/labels/videos.csv + video_aspects.csv
python -m launch_radar.videoscore             # score saved video extractions vs the answer key (no LLM, free): data/eval/videoscore-<time>/
python -m launch_radar.refresh               # answer-key comments and transcripts again by ID (about 6 YouTube units, no LLM): writes data/eval/refresh/<product>/<time>.json
```

`launch-radar` (or `python -m launch_radar`) exits 0 on success, 1 when the run fails (quota, YouTube refused, offline; for `extract` and `comments`, every LLM provider ran out) and 2 on usage errors (no key, empty product, no run file to extract from). It spends real quota, so tests use the fakes in `tests/test_cli.py`.

CI (`.github/workflows/ci.yml`) runs `ruff check`, `mypy src` and `pytest` on Python 3.13, plus a `secrets` job: gitleaks over the full history (NFR-05). In tests, reuse the allowed fake keys or keep them obviously short; allow an exact value in `.gitleaks.toml`, never a folder. `ruff format --check` is not enforced. On Windows it reports every file as unformatted because `core.autocrlf` gives the working copy CRLF line endings.

## Code layout and conventions

- The package lives in `src/launch_radar/` (src layout, ships `py.typed`). mypy runs in `strict` mode, so every function needs full annotations, tests included.
- `config.Settings.from_env()` reads `LOG_LEVEL`, the API keys and `DATABASE_URL` from the process environment, falling back to `.env` in the current folder (via `python-dotenv`, read-only). Terminal values win over the file. `.env.example` lists the variables. Tests must pass their own temporary file and `chdir` away so they never read the real `.env` (see `tests/test_config.py`).
- `quota.QuotaTracker` must be charged **before** every YouTube API request: `charge("search.list")` and similar. Non-search unit costs are in `quota.UNIT_COSTS`. Add a method there before calling it. Use `ensure_can_afford()` to check a run's estimate before it starts.
- `youtube.YouTubeClient` takes an injectable `httpx.Client`. Tests pass `httpx.MockTransport` so they never touch the network or spend quota. Keep new API calls testable the same way.
- `collector.Collector` is the M1 pipeline: purge, quota check, `search.collect_videos`, details, comments, transcripts (via `TranscriptProvider`), grade, then a run file in `data/runs/<product>/`, then the same record to the database (`RunStore`). The file comes first, so a failed save loses nothing; the database is used in the clean-up first, so a dead one costs no quota. Cached parts pass their real fetch time, which the run file also records (`fetched_at`, read by `cache.fetch_times()`): the clean-up empties parts over 30 days old in newer run files and marks them `purged`. It must run before the cache clean-up, because for older files only the cache knows the times. It reads and writes `cache.JsonCache` (in `data/cache/`). Clock, sleep and timer are injected so tests never wait.
- `preprocess.clean_text()` (FR-08) removes short `[...]` caption tags in any language, decodes HTML entities and collapses whitespace, and changes nothing else so evidence quotes still match. `preprocess.chunk_text()` (FR-12) cuts long text into overlapping pieces (default 1,200 words, 60 overlap), preferring sentence ends. For comments (M3): `detect_language()` gives `en`/`hi`/`hinglish`/`other` from the script plus a Hinglish word list (FR-09); `find_duplicates()` merges near-identical comments of 8+ real words with TF-IDF cosine ≥ 0.9 (scikit-learn), keeping the most-liked (FR-10); `sponsor_hint()` finds sponsorship phrases in title/description, ignoring negations and contact lines (FR-11); `prepare_run()` applies all three to a parsed run file.
- `extraction` holds the Pydantic form the LLM must fill (FR-13) and `check_evidence()`, which drops items whose quote is not in the source text.
- `llm` is the `LLMClient` socket: `call_with_backoff()` waits out short rate limits, stops a provider for the run when its free limit is used up (`ProviderExhaustedError`) and retries server errors 2/4/8 s; `ask_until_valid()` re-asks up to 3 times when the answer does not fit the form (FR-13) and `Failover` runs main then backup (ADR-0004); both are shared by `Extractor` (transcripts) and `comments.CommentClassifier`. Comments use `comments.COMMENT_PROVIDERS` = (MAIN, `extract.COMMENT_BACKUP`: Groq with `reasoning_effort="low"`), because default gpt-oss thinking cut off 50-comment answers. Transcripts keep `BACKUP`. `GroqClient` refuses a cut-off answer (`finish_reason: length`) at once as an `LLMRequestError`. Provider adapters (`groq_client.GroqClient`, `gemini_client.GeminiClient` on Google's Interactions API) only map one request and its errors, never retry, and keep the key in a header. Prompt wording lives in `prompts.py`: never edit a published version's text (tests pin v1, c1, c2, t1 and s1; c2 is c1 plus sentiment rules and examples, and stayed non-default after M3 step 4), add a new version and make it `PROMPT_VERSION` (transcripts) or `COMMENT_PROMPT_VERSION` (comments). `compare.py` runs every candidate (provider, model, prompt version, thinking) on the same 10 pieces; only its `summary.md` (numbers, no YouTube text) may be copied into `docs/`.
- `extract.ExtractionRunner` is the M2 pipeline: newest run from the database (`--run` takes a file), en/hi transcripts, clean, chunk, `FailoverExtractor` (main then backup from ADR-0004: a used-up limit or rejected key (`ProviderAuthError`) drops a provider for the run, a server problem moves only that piece), `check_evidence` per piece, `combine()` into one view per video, saved to the database. Videos already `ok` in the database with the current `PROMPT_VERSION` are skipped (idempotent); a `DatabaseError` stops the run, it is never an LLM failure. Rows are purged after 30 days, and so are the JSON files from before M4 (`purge_old_extractions()`).
- `comments.CommentRunner` is the M3 comment pipeline (FR-14): `prepare_run()` comments per video, batches of up to 50 (split evenly), numbered list to the LLM, `parse_comment_batch()` checks every number appears once (topics beyond 3 are trimmed, not re-asked), then the database. Only new labels are saved to the database, so old ones keep their date for the 30-day deletion. No evidence quotes: the comment is its own evidence. Comments already labelled with the current `COMMENT_PROMPT_VERSION` are skipped one by one.
- `goldset` builds the answer key (D2): `make` picks 100 comments (60 en / 35 hinglish / 5 hi, fixed seed) and the 10 comparison videos into Excel-friendly sheets in `data/eval/labelling/` (YouTube text, purged 30 days after `make`); `save` validates the labels and writes `eval/labels/*.csv`, which are committed and must never contain comment text or titles.
- `evaluate` scores comment labels against `eval/labels/comments.csv` (NFR-10): texts are looked up again by comment ID in the run files (newest first, via `prepare_run`), skips are left out, and main and backup are each run alone (no failover), batched per product with no video title. It reports accuracy with a 95% Wilson range, macro F1, per-label precision/recall and a confusion table for all / English / Hindi (hi + hinglish) / per product; a bar inside the range is "borderline". Only `report.md` (numbers) may be copied into `docs/`; `mistakes.md` holds comment text.
- `freshset` makes the final, fair check set (M3 step 4): 60 comments (30 en / 27 hinglish / 3 hi, new seed) from the newest runs, excluding every answer-key ID; `save` needs all rows labelled and writes `eval/labels/fresh_comments.csv` in the answer-key format, for `evaluate --labels`.
- `topics` is FR-15 / ADR-0006 pass 2: `collect_names()` counts the topic names in a product's saved extractions (`Store.load_extractions`); only names and counts (never text) go to the LLM (prompt t1, `TOPIC_PROVIDERS`: Gemini thinking "high", Groq reasoning low), which groups them into 6-10 standard topics plus `other`. `check_grouping()` fixes small slips in code (forgotten name -> `other`, invented dropped, duplicate keeps first) and re-asks for real problems. The mapping (in the database, not purged: names only; corrected with `topics --move`, `move_names()`) is reused on later runs so names stay stable; only unknown names are sent and must join existing topics. Extractions are never rewritten: use `TopicMap.lookup()` when reading.
- `totals` is FR-16, the Aggregator: `load_mentions()` reads a product's saved extractions (with their dates and FR-11 sponsor group; a comment's group is its video's) and maps every name through the topic mapping (unknown names count as `unmapped`, never dropped). It counts opinions, one per (item, topic, sentiment), with videos (reviewers) and comments (audience) kept apart. `count_rows()` stores only leaf rows; `split(rows, aspect=..., language="hindi", ...)` adds them up when read. No LLM call; only counts are saved (`Store.save_scores`), replaced every run.
- `report` is FR-22/23: it refreshes `totals`, then writes one topic card per standard topic. `paid_vs_organic()` (US-04) adds the reviewers' verdicts and audience comments per sponsorship group from the totals (no LLM); with 0 sponsored videos it says FR-11 only catches disclosed sponsorship. Rule: the LLM writes words, code writes numbers and quotes. `load_evidence()` gathers each topic's comments and reviewer evidence quotes; `build_sample()` sends up to 120 comments (each sentiment gets a fair share, most-liked first, within a character budget for the Groq backup) plus up to 20 reviewer quotes, numbered C1.../R1... (prompt s1, `REPORT_PROVIDERS`). `check_points()` drops unknown cited IDs and uncited points, and sends back counting words ("many", "majority"). Quotes under a point are copied by code (matching sentiment first, short enough to show whole, most-liked). Cards are saved in the database with a fingerprint of the sources sent, so unchanged topics cost no call; one failed card never stops the report. Reports hold quotes: git-ignored and purged after 30 days.
- `videoscore` scores video extractions against the feature-level answer key (no LLM): `save` turns the hand-checked draft (`data/eval/labelling/video_labels_draft.json`, `labelled_by` must be `human` or `claude, checked by human`) into `eval/labels/video_aspects.csv` (our own short words, topic, sentiment) and `videos.csv`; scoring compares per video the sets of (standard topic, sentiment) opinions, LLM names mapped via `TopicMap.lookup`, `other` left out on both sides, unknown names `unmapped`. Reports topic and opinion recall/precision, per-sentiment, misses split into topic-missed vs wrong-sentiment. Only `report.md` may be copied into `docs/`; `mistakes.md` holds quotes. Never run `goldset save` again: it rewrites `comments.csv` and `videos.csv`.
- `db` is the PostgreSQL foundation (ADR-0003) and every command uses it; what stays in files is the cache, the run files (for the evaluation tools) and the finished `.md` reports. Commands open it through `db.store.open_store()`, which checks the address and the version first. `db/models.py` describes the 9 tables; `db/migrations/versions/` builds them. Never edit a merged migration: change the models and add a new one (a test compares the two). Addresses hold a password: print them only through `safe_url()`. Database tests use `TEST_DATABASE_URL` only (name must end in `_test`, every table is deleted), skip without it, and must run in CI (`REQUIRE_DB_TESTS=1`).
- `db.store.Store` holds all SQL for the pipeline; other modules never write queries. It takes and returns the same dict records as the JSON files (run, extraction, comments, topics, card), one transaction per `save_*`. Newer data replaces older, never the reverse, and a blocked transcript or failed comment fetch never replaces a saved one. `load_run()` gives the newest run's videos in search order (`runs.stats["video_ids"]`); `load_extractions()` gives only the newest analysis per item, with `published_at` and `sponsor_group` instead of `run_file`, and `text` "" for a purged comment. Pass `save_run()` the real fetch times of cached parts, or NFR-07 breaks. `purge()` is the 30-day deletion. Call `db.require_up_to_date()` before using it in a command. `db.importer` copies the old JSON files once.
- `window` holds the 28-day date rules (ADR-0005): day 1 is the launch date, day 28 the last day, in the laptop's own calendar days. `cli.run_collect()` enforces it (exit 0 and "Nothing to collect" outside the window, `completed` after it, FR-21). `main(today=...)` is injected so tests choose the day. A product without a launch date has no window. A watched product's keywords come from `watch`; a run never changes them.
- `recheck` is the blind re-check of the answer key: `make` writes every answer-key comment in a new order with no first label or AI answer; `save` needs all rows labelled, writes `label` (re-checked) plus `first_label` (the original, never overwritten by a later re-check), and re-scores the newest accuracy run that has main-provider answers against old and new labels.
- `refresh` fetches the answer keys' texts again by ID after the 30-day deletion: one file per product in the run file shape, in `data/eval/refresh/` (never `data/runs`: it is a sample, not a run). `evaluate.find_texts()` reads both folders, newest first, and only cleans refreshed texts (no `prepare_run`, which could drop or merge them). It counts deleted and edited comments; update `FETCHED_FROM` and `LABELLED_BY` when an answer key is made or re-checked.
- Settings and result types are small frozen `@dataclass`es. Pydantic is used only for validating LLM output.

## Architecture (planned, from `docs/03-design/`)

The pipeline runs Scheduler → Collector → Preprocessor → Analyzer (LLM) → Aggregator → Alert engine / Reporter → Notifier, plus a read-only FastAPI + React dashboard. Several pieces are meant to be swappable, so build them behind interfaces from the start:

- `TranscriptProvider`: uses the unofficial `youtube-transcript-api` (ADR-0001). Keep it isolated in one module and pin its version.
- `LLMClient`: Gemini 3.5 Flash-Lite (prompt v2, thinking "low") is the main provider and Groq `gpt-oss-120b` the backup (ADR-0004, confirmed by the M3 accuracy test: 83.5% overall, 85% Hindi on fresh comments with comment prompt c1). Results: `docs/04-testing/llm-comparison.md`.
- Storage `save_*`/`load_*`: PostgreSQL through `db.store.Store` (ADR-0003). Each consumer names the few methods it uses in a small `Protocol`, so tests pass an in-memory store (`tests/memory_store.py`).
- `Collector` with a shared `ContentItem` shape: YouTube only in v1 (ADR-0002).
- `Notifier`: email in v1.

Constraints that apply across the codebase:

- One failed video, comment set or LLM call is logged with a reason and must never stop a run (FR-07, NFR-04).
- No commenter names or IDs are stored (D5). Raw YouTube data is purged within 30 days of fetching (NFR-07).
- Runs are idempotent, enforced by the uniqueness rules in `docs/03-design/data-model.md`.
- Running cost is zero: free tiers only, and the system backs off when rate-limited instead of paying (NFR-06).

**Quota (NFR-03):** two counters, `search.list` calls (limit 80, its own bucket, no units) and other units (limit 8,000), per day from midnight Pacific (`quota.quota_day_start()`), over all products. `Store.start_run()` writes a run down with the most it may use and `save_run()`/`fail_run()` correct it, so a killed run never makes the count too low; `default_collector()` starts the tracker with the day's usage.

## Docs and process

- `docs/` holds the requirements (FR-/NFR- IDs), user stories (US-01 to US-09), ADRs and the risk register. Items marked `[DRAFT]` or `[VERIFY]` are not settled yet.
- The PR template asks for the milestone or user story each change belongs to. The Definition of Done (`docs/04-testing/test-plan.md` §7.5) requires a requirement ID, user story or milestone, updated docs or an ADR when the design changes, and a changelog entry: add one line under `[Unreleased]` in `CHANGELOG.md` in every PR. Versions follow milestones (M3 = 0.3.0, v1.0.0 at M6).
- Branch names look like `feat/m1-youtube-search`. Commit messages use Conventional Commits (`feat:`, `chore:`, `ci:`).

## Working rules

- Never read, print, edit or commit `.env` or any API key. Use `config.py`.
- Work on one branch per task and never commit directly to `main`. Do not push or open PRs; the user does that. CI must be green before a PR is merged.
- For any change touching more than one file, plan first and wait for the user's approval before writing code.
- Keep tasks small: one module or one requirement per branch.
- Never contradict an ADR. If a design needs to change, propose a new or updated ADR and tell the user.
- Every new function needs full type annotations and a test. Mock all network calls.
- After finishing a task, briefly explain the design choices in plain language so the user can explain them in interviews.
