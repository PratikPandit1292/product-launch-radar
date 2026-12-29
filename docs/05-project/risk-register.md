# Part 8: Risk register

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R1 | Transcript library breaks or is blocked | M | H | Isolated provider, pinned version, manual smoke test (`pytest -m smoke`), fallback to description and comments, retries with backoff |
| R2 | YouTube quota exhausted | L | M | Two counters (search calls and other units), internal limits, incremental runs, caching. A run uses about 4 to 8 search calls and roughly 50 to 100 other units |
| R3 | Hindi/Hinglish auto-captions are poor | H | M | Record caption type, lean on comments, report language breakdown, lower accuracy target for Hindi |
| R4 | Sponsored videos bias results | M | M | Sponsorship flag and separate scores |
| R5 | LLM hallucinates or misreads a claim | M | H | Require evidence quotes, auto-check quotes exist in source, validated JSON, evaluation set. Measured in the M2 comparison: the chosen model had 2% fake quotes overall and 0% on Hindi (the backup 9% and 14%); fake quotes are dropped automatically. M3 comment accuracy, run 1 (prompt c1): 60% overall, 70% Hindi, against bars of 80% and 70%. The model calls too many comments neutral, and part of the gap is in the answer key itself. After a blind label re-check, the final check on 60 fresh comments gave 83.5% overall and 85% Hindi with c1, so NFR-10 is met. Remaining weakness: only about 56% of negative comments are found (100% precision), so reports under-count complaints and red flags should not rely on comment sentiment alone (`docs/04-testing/evaluation.md`) |
| R6 | Terms of service or data policy issues | M | H | Read the YouTube Developer Policies and derived-metrics policy, minimal data storage, no commenter identity, 30-day purge job, accept the derived-metrics amendment before keeping aggregates, learning/portfolio use. For the portfolio, export a sample report as a static file |
| R7 | Free-tier LLM rate limits break the 10-minute target | H | M | Batching, parallel calls within limits, backoff, a second provider as backup, show honest measured timings. Measured limits: Gemini Flash-Lite 15 requests/minute and 500/day (main, about 6 s per piece including pacing); Groq 10/minute, 8K tokens/minute and 100/day per model (backup, about 40 s per piece with waits). A 50-video run needs roughly 100 to 150 calls, so it fits the main provider's day but takes about 10 to 15 minutes: meeting NFR-01 needs parallel calls within the limits or fewer pieces per video. For comments, the Groq backup runs with low reasoning: a 50-comment batch is about 4,100 tokens, so about one batch a minute fits its 8K limit (M3 step 5) |
| R8 | Automatic aspects are inconsistent | M | M | Two-pass merge, stored mapping, review on evaluation set |
| R9 | Scope creep: Hindi + dashboard + alerts | H | M | MoSCoW priorities, dashboard and Hindi are "Should", checkpoint reviews |
| R10 | Demo needs 28 days of live data | H | M | Start live monitoring at the end of Checkpoint 3; use a backfill (`publishedAfter` launch date, bucket by publish date) to show a full timeline earlier |
| R11 | Irrelevant videos (cases, accessories, unrelated content for "iPhone") | H | M | Title and description filter, query variants, optional LLM relevance check |
| R12 | Emails land in spam or hit SMTP limits | M | L | Send to your own accounts for the demo, use app password or a free email API |
| R13 | Free tiers change terms or limits mid-project | M | M | Provider interface, backup provider |

*(L = likelihood, I = impact: L/M/H)*
