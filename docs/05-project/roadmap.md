# Part 9: Roadmap

**Assumption `[DRAFT]`:** you give 4 to 5 hours per day (about 25 effective hours per week after breaks and debugging). Estimates include about 15% extra for Hindi support. Re-estimate at each checkpoint.

| Milestone | Scope | Estimate | Done when |
|---|---|---|---|
| **M0 Foundation** | Approve docs, repo, CI, pre-commit, templates | 2 days | Green CI on the first PR. **Done** 2026-12-04 |
| **M1 (Checkpoint 0) Collector** | Search, details, comments, transcripts (en/hi), cache, quota counter, one run file | 4 to 5 days | One command produces a dataset for the test product. **Done** 2026-12-14 (v0.1.0) |
| **M2 (Checkpoint 1) Extraction** | Pydantic schema, LLM comparison (ADR-0004), structured output for one video | 3 to 4 days | Valid JSON with aspects, sentiment, evidence. **Done** 2026-12-24 (v0.2.0): `launch-radar extract` (Gemini main, Groq backup) |
| **M3 (Checkpoint 2) Aggregation + evaluation** | Comments analysis, aspect merge, aggregation, 100-comment labelled set, accuracy/F1 | 5 to 6 days | Evaluation report with numbers. **Done** 2026-12-30 (v0.3.0, `m3-summary.md`): comment labels (`launch-radar comments`), answer key, accuracy (NFR-10 met), topic merging (`launch-radar topics`, ADR-0006), totals (`launch-radar totals`, FR-16), the first report with topic cards (`launch-radar report`, FR-22/23), video scoring against 223 hand-checked features (`python -m launch_radar.videoscore`, baseline), paid vs organic in the report (US-04); both test products run end to end |
| **M4 (Checkpoint 3) Database + scheduler** | PostgreSQL, run history, Windows Task Scheduler with catch-up after missed days (replaces APScheduler, which needs a program running all the time), 28-day window. **Carried from M3** (`m3-summary.md` §8): re-fetch answer-key comments and the 10 transcripts by ID so the evaluation can be re-run; NFR-01 timing (a full run took about 20 min); NFR-09 LLM usage counts; FR-01 launch date; NFR-05 secret scanning in CI | 4 to 5 days | Product starts live monitoring and runs on schedule |
| **M5 (Checkpoint 4) Output** | Email reports, alerts, read-only dashboard | 6 to 8 days | Weekly email, alert email, dashboard working |
| **M6 Release** | README, architecture diagram, sample report, demo video, optional deployment | 3 to 4 days | v1.0.0 tagged |

**Total:** about 6 to 7 weeks. Because the monitoring window is 28 days, **start live monitoring right after M4** so one full cycle completes while you build M5 and M6.

**Minimum viable version (if time runs out):** M1 to M3 plus a console or email summary. You can demo collection, analysis, and measured accuracy.

**What to show recruiters:** GitHub repo with README and architecture diagram, a sample weekly report for the test product, the evaluation results, a short demo video, and the docs folder (ADRs, risk register).

**Version 2 backlog:** Reddit, Amazon and Flipkart, competitor comparison, chat with the data, user login and multi-brand support with per-brand API keys (ADR-0007), Slack, more languages, Whisper fallback.
