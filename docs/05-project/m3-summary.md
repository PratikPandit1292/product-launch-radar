# M3 summary: aggregation and evaluation (Checkpoint 2)

**Closed:** 2026-12-30 · **Version:** 0.3.0 · **PRs:** #21 to #36 · Changelog: `CHANGELOG.md`

M3 turns analysed videos and comments into numbers a product manager can trust: comment
sentiment, standard topics, totals, a report with linked evidence, and measured accuracy.
Numbers only here: no comment text or titles (NFR-07). Details: `docs/04-testing/evaluation.md`.

## 1. What was built

| Command | What it does | Requirement |
|---|---|---|
| `launch-radar comments "<product>"` | Labels every comment's sentiment and topics in batches of 50 | FR-09 to FR-11, FR-14 |
| `launch-radar topics "<product>"` | Merges free-form topic names into 6 to 10 standard topics, reused later | FR-15, ADR-0006 |
| `launch-radar totals "<product>"` | Counts opinions per topic, reviewers vs audience, language, sponsorship and day (no LLM) | FR-16 |
| `launch-radar report "<product>"` | Topic cards: why people feel that way, every point linked to its sources; paid vs organic | FR-22, FR-23, US-04 |
| `python -m launch_radar.goldset` / `recheck` / `freshset` | The answer key: 100 comments, a blind re-check, 60 fresh comments | D2 |
| `python -m launch_radar.evaluate` | Comment accuracy with 95% ranges, per language and product | NFR-10 |
| `python -m launch_radar.videoscore` | Video extractions against 223 hand-checked features | D2 |

Rule behind the report: **the LLM writes words; code writes the numbers and copies the quotes.**

## 2. Both test products, end to end

| | Mahindra XUV 3XO | iPhone 17 |
|---|---|---|
| Comments labelled | 2,420 | 3,523 |
| Videos with a usable transcript (of 50) | 30 | 27 |
| Standard topics | 10 | 10 |
| Reviewers positive vs audience positive | 73% vs 23% | 89% vs 28% |
| Most criticised topic (20+ opinions) | design, 46% negative | thermals, 70% negative |
| Sponsored videos found (FR-11) | 0 | 0 |

In both products the audience is far cooler than the reviewers. This is the gap the
project was built to show.

## 3. Accuracy

**Comments (NFR-10, met):** on 60 fresh comments never used for tuning, prompt c1 with the
main provider (Gemini 3.5 Flash-Lite):

| | Result | Bar |
|---|---|---|
| Overall | 83.5% (average of 2 runs; ranges 70–89% and 74–92%) | 80% |
| Hindi and Hinglish | 85.0% | 70% |
| Backup (Groq, reasoning low) | 81.5% overall, 83.5% Hindi | - |
| Negative recall | 56% (5 of 9), precision 100% | - |

**Videos (baseline, no bar):** 10 videos, 223 features labelled feature by feature.

| | Result |
|---|---|
| Topics the reviewer covers that the LLM finds | 79% |
| Opinions found (recall) | 59% |
| Opinions right (precision) | 90% |
| Complaints found | 63% (12 of 19) |
| "Average" points found | 10% (4 of 39) |

**Report faithfulness (checked by hand):**

| | Points supported | Citations that say the point |
|---|---|---|
| XUV 3XO (2 points per card) | 20 of 20 | 80 of 82 (98%) |
| iPhone 17 (first complaint per card) | 8 of 9, 1 partly | 49 of 53 (92%) |

## 4. Requirements and user stories after M3

| Done in | Requirements |
|---|---|
| M1 | FR-01 (product and keywords; the launch date comes with M4's window), FR-02 to FR-05, FR-07; NFR-03 (per run), NFR-04, NFR-05 (secrets only in `.env`; secret scanning in CI not yet), NFR-07 (30-day purge) |
| M2 | FR-08, FR-12, FR-13; NFR-06 (free tiers, backoff) |
| M3 | FR-09, FR-10, FR-11, FR-14, FR-15, FR-16, FR-22, FR-23; NFR-08 (99% coverage), NFR-10 |
| M4 (next) | FR-01 launch date, FR-06 incremental runs, FR-21 28-day stop, NFR-01 timing, NFR-05 secret scanning in CI, NFR-09 usage counts, storage (ADR-0003) |
| M5 | FR-17 spike rule (D4), FR-18 and FR-19 emails, FR-20 dashboard, NFR-02 |

User stories: US-02 (likes and dislikes by topic) and US-08 (Hindi) are met; US-04 (paid vs
organic) is met for disclosed sponsorship; US-01 is met for one run (scheduling in M4);
US-03 and US-05 need M5 alerts and emails; US-07 (debug a bad run) is partly met by run logs.

## 5. Decisions made in M3

- **ADR-0004 confirmed:** Gemini Flash-Lite main, Groq backup. Comment prompt c1 stays the
  default (c2 did not beat it by 3 points).
- **ADR-0006 accepted:** standard topics from an LLM grouping pass, with code fixing small
  slips and the mapping reused so topic names stay stable.
- **ADR-0001 accepted:** `youtube-transcript-api` (pinned), used since M1.
- Topics use thinking "high"; the Groq backup uses reasoning "low" for comments.
- The video answer key is feature-level, drafted by Claude from transcripts and checked by
  the owner (video 1 fully by hand).

## 6. What went wrong and what we learned

- **Groq's default thinking cut answers off** on 50-comment batches. Fixed with reasoning
  "low"; a cut-off answer is now refused at once.
- **Topic grouping was unstable** with low thinking. "High" thinking plus checks in code
  made it repeatable.
- **Summaries guessed counts** ("many", "a few"). Such words are sent back as errors, and
  numbers are written by code.
- **The first label pass was inconsistent:** a blind re-check agreed on only 59 of 100
  comments. Labelling rules were tightened, and a fresh set was labelled for the final check.
- **The LLM almost never says "average"** and misses short complaints inside positive
  reviews. Recorded as the baseline, not fixed in M3.
- **A word check let "awaiting human check" pass as checked** (it contains "human"). A test
  caught it, and only exact values are accepted now.
- **A search for "iPhone 17" brings in the whole lineup:** 6% of iPhone comments (222 of
  3,523) are about the 17 Pro, Pro Max or Air, and one report point cited such a comment.
- **Free tiers are busy:** one iPhone run met 72 "high demand" (HTTP 503) errors from Gemini.
  Retries recovered every one, and one card moved to Groq as designed.

## 7. Time: planned vs actual

| Milestone | Estimate | Actual (by merge dates) |
|---|---|---|
| M0 | 2 days | 1 day (2026-12-04) |
| M1 | 4 to 5 days | 13 PRs, merged 2026-12-11 to 12-14 |
| M2 | 3 to 4 days | 7 PRs, merged 2026-12-15 to 12-24 (a break in between) |
| M3 | 5 to 6 days | 16 PRs, 2026-12-26 to 12-30 (5 days) |

Speed in M3 was about 3 PRs a day. The M4 to M6 estimates stay as they are `[DRAFT]`; M4 is
re-estimated in its own plan.

## 8. Carried into M4 (nothing is left open in M3)

1. **Evaluation refresh.** The answer keys keep IDs only. Comment texts and transcripts are
   deleted 30 days after fetching (iPhone run data around 2027-01-13, XUV around
   2027-01-23). After that, `evaluate` and a re-extraction for `videoscore` need the
   answer-key comments and the 10 transcripts re-fetched by ID. Until then, a prompt change
   cannot be re-measured. The policy question on keeping IDs (`[VERIFY]`, NFR-07) goes with it.
2. **NFR-01 is not met yet.** A full run of iPhone 17 took about 20 minutes: collecting
   0.5 to 1.5 minutes (partly cached), then extract 6 min, comments 11 min, topics, totals
   and report 2.5 min. The scheduler joins the steps, and calls must run in parallel within the free limits
   (R7).
3. **NFR-09 usage counts:** LLM calls per run and per day, against the free daily limits.
4. FR-01 launch date, FR-06 incremental runs and FR-21 the 28-day stop (already M4 scope),
   and NFR-05 secret scanning in CI.

**Later ideas, not commitments** (each measured with the existing answer keys first):
an "average/mixed" option in the extraction form; a prompt rule to list every drawback; a
"promotional" hint for undisclosed promotion (R4); a model filter for related products
(R11); a "service" topic via `topics --fresh`.

## 9. Exit checklist

| # | Item | Evidence | Done |
|---|---|---|---|
| 1 | Comments analysed | `launch-radar comments`, 5,943 comments over 2 products | ✅ |
| 2 | Aspect merge | `launch-radar topics`, ADR-0006 accepted | ✅ |
| 3 | Aggregation | `launch-radar totals` (FR-16) | ✅ |
| 4 | 100-comment labelled set, at least 30 Hindi | `eval/labels/comments.csv` (+60 fresh) | ✅ |
| 5 | Accuracy and F1, NFR-10 | 83.5% / 85% Hindi, `evaluation.md` | ✅ |
| 6 | 10 labelled videos, scored | `eval/labels/video_aspects.csv`, baseline above | ✅ |
| 7 | Report with linked evidence | both products, faithfulness checked | ✅ |
| 8 | Paid vs organic (US-04) | report section, R4 updated | ✅ |
| 9 | Tests, coverage, lint, types | 671 tests, 99% coverage, ruff and mypy clean | ✅ |
| 10 | Changelog and version | `CHANGELOG.md`, 0.3.0, tags v0.1.0 to v0.3.0 | ✅ after merge |
| 11 | Open items have an owner | section 8 and the roadmap's M4 row | ✅ |
| 12 | Signed off by the project owner | | ☐ |
