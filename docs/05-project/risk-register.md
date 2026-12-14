# Part 8: Risk register

| # | Risk | L | I | Mitigation |
|---|---|---|---|---|
| R1 | Transcript library breaks or is blocked | M | H | Isolated provider, pinned version, manual smoke test (`pytest -m smoke`), fallback to description and comments, retries with backoff |
| R2 | YouTube quota exhausted | L | M | Two counters (search calls and other units), internal limits, incremental runs, caching. A run uses about 4 to 8 search calls and roughly 50 to 100 other units |
| R3 | Hindi/Hinglish auto-captions are poor | H | M | Record caption type, lean on comments, report language breakdown, lower accuracy target for Hindi |
| R4 | Sponsored videos bias results | M | M | Sponsorship flag and separate scores |
| R5 | LLM hallucinates or misreads a claim | M | H | Require evidence quotes, auto-check quotes exist in source, validated JSON, evaluation set |
| R6 | Terms of service or data policy issues | M | H | Read the YouTube Developer Policies and derived-metrics policy, minimal data storage, no commenter identity, 30-day purge job, accept the derived-metrics amendment before keeping aggregates, learning/portfolio use. For the portfolio, export a sample report as a static file |
| R7 | Free-tier LLM rate limits break the 10-minute target | H | M | Batching, parallel calls within limits, backoff, a second provider as backup, show honest measured timings |
| R8 | Automatic aspects are inconsistent | M | M | Two-pass merge, stored mapping, review on evaluation set |
| R9 | Scope creep: Hindi + dashboard + alerts | H | M | MoSCoW priorities, dashboard and Hindi are "Should", checkpoint reviews |
| R10 | Demo needs 28 days of live data | H | M | Start live monitoring at the end of Checkpoint 3; use a backfill (`publishedAfter` launch date, bucket by publish date) to show a full timeline earlier |
| R11 | Irrelevant videos (cases, accessories, unrelated content for "iPhone") | H | M | Title and description filter, query variants, optional LLM relevance check |
| R12 | Emails land in spam or hit SMTP limits | M | L | Send to your own accounts for the demo, use app password or a free email API |
| R13 | Free tiers change terms or limits mid-project | M | M | Provider interface, backup provider |

*(L = likelihood, I = impact: L/M/H)*
