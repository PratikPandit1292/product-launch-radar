# Part 7: Test plan

## 7.1 Unit tests (small functions, no network)
Duration parser, cache key builder, sponsorship rule, relevance filter, text cleaning, language handling, spike rule (D4), quota counter, aspect merge mapping, week and window date logic.

## 7.2 Integration tests
- Recorded API responses (fixtures) replay YouTube and LLM calls, so tests use **zero quota**.
- One optional real "smoke" test per source, run manually, not in CI.
- Database tests run on a real PostgreSQL, because the unique rules and JSONB need one. In CI it is a temporary PostgreSQL 18 service, and a skipped database test fails the build (`REQUIRE_DB_TESTS=1`). On the laptop they use `TEST_DATABASE_URL` and are skipped when it is not set. They delete every table, so they refuse a database whose name does not end in `_test`, and never read `DATABASE_URL`.

## 7.3 Failure-case tests
No captions, transcripts blocked, comments disabled, invalid API key, quota exceeded, empty search results, deleted or private video, LLM invalid JSON (retry then mark failed), LLM timeout, SMTP failure.

## 7.4 Evaluating LLM output
- Hand-label **100 comments** (sentiment: positive, neutral, negative), with at least 30 in Hindi or Hinglish, and **10 videos** (overall sentiment plus every feature the reviewer judges, each with a standard topic and a sentiment; this replaced "the top 3 aspects", see `labelling-guide.md`; scored by `python -m launch_radar.videoscore`). Tool: `python -m launch_radar.goldset make` / `save`. Sample: 60 English, 35 Hinglish, 5 Devanagari, products taking turns, fixed random seed; the 10 videos of the LLM comparison. Rules: `labelling-guide.md`. Labels are made before the LLM sees these comments, and stored as IDs plus labels only in `eval/labels/`.
- Metrics: accuracy and macro F1, plus a confusion matrix, reported overall and per language. Tool: `python -m launch_radar.evaluate` (each provider alone, 95% Wilson range; a bar inside the range is "borderline"). Results: `evaluation.md`.
- Blind re-check of the answer key (`python -m launch_radar.recheck make` / `save`): all comments re-labelled in a new order without first labels or AI answers. The original is kept in `first_label`, and both scores are reported.
- "Good enough" = accuracy ≥ 80% overall and ≥ 70% on Hindi (D1).
- Faithfulness check: every evidence quote must appear in the source text (automatic test).
- Re-run the evaluation after any prompt or model change.
- Choosing between models or prompt versions: `python -m launch_radar.compare` (results and rules in `llm-comparison.md`). The comment test planned for ADR-0004 runs here, on the labelled comments.

## 7.5 Definition of Done (a change is merged only if)
- Linked to a requirement ID, user story or milestone (in the PR description; GitHub issues are not used in this solo project)
- Tests added and passing in CI, coverage target met
- `ruff` and `mypy` clean
- No secrets in the diff
- Docs or an ADR updated when behavior or design changes
- Changelog entry added
