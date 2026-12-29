# ADR-0004: LLM choice
**Status:** Accepted on 2026-12-24; confirmed on 2026-12-29 by the M3 accuracy test (NFR-10)
**Context:** Free tier only (NFR-06). Needs reliable JSON output, usable Hindi, quotes copied exactly (so the fact-checker keeps them), and enough throughput for about 50 videos plus comments in 10 minutes (NFR-01). Measured free limits for the user's accounts: Gemini 3.5 Flash-Lite 15 requests/minute, 250K tokens/minute, 500 requests/day; Groq gpt-oss models 10 requests/minute, 8K tokens/minute, 100 requests/day per model.
**Process:** Six candidates (provider, model, prompt version, thinking level) ran on the same 10 transcript pieces, 5 English and 5 Hindi, with gates and ranking rules fixed before the run. Full numbers and findings: `docs/04-testing/llm-comparison.md`.
**Decision:**

- **Main:** Gemini `gemini-3.5-flash-lite`, prompt v2, thinking level "low", on the Interactions API with `store: false`. Fewest fake quotes (2% overall, 0% Hindi), fastest (57 s for 10 pieces), 5× Groq's daily headroom.
- **Backup:** Groq `openai/gpt-oss-120b`, prompt v2. A different company, so one outage or policy change cannot stop both. Most thorough (9.8 topics per piece vs 6.5), but rewrites Hindi quotes more often (14%) and is about 7× slower on the free tier.
- Both stay behind the `LLMClient` interface. The extract command (M2 step 5) will use the main provider and switch to the backup for the rest of a run when the main one is used up or unavailable (`ProviderExhaustedError`).

**Alternatives:** Groq as main (more topics, but 100 requests/day cannot cover one 50-video run, and more Hindi quotes fail the fact-check); `gpt-oss-20b` (failed the gates); Gemini with default thinking (more topics than "low" but 11% fake Hindi quotes); paid models (break NFR-06).
**Consequences:** (+) Runs fit the free tier with room to spare, and evidence quotes are almost always exact. (−) The main model finds fewer topics; a prompt v3 that asks for more must be compared again before it replaces v2. (−) Google may use free-tier inputs to improve its products: only public YouTube text is sent, never commenter names (D5), and requests ask the API not to keep the conversation (`store: false`), which does not stop free-tier use for improvement. (−) The 50-comment test was not run here; it moves to M3 with the hand-labelled evaluation set. If M3 shows accuracy under 80% overall or 70% Hindi, this decision is reopened.

**M3 accuracy test, run 1 (2026-12-27, comment prompt c1):** the main model scored 60% overall (fail) and 70% on Hindi (pass) on 93 hand-labelled comments. The backup labelled only 43 of the 93, because Groq failed the 50-comment batch. By the decision rule in `docs/04-testing/evaluation.md` this decision **stays provisional and is not reopened**: there is no evidence that the backup is better. Most errors are comments the main model calls neutral, and part of the gap looks like answer-key labels that depart from the labelling guide. Next: a blind re-check of the answer key, then comment prompt c2, then a smaller batch size for the backup.

**M3 accuracy test, final (2026-12-29):**
- **Fresh comments:** on 60 comments labelled by hand and never used for tuning, the main model with comment prompt c1 scored **83.5% overall and 85% on Hindi** (average of 2 runs), so NFR-10 is met. **This decision is confirmed.**
- **The prompt:** c1 stays the comment prompt, because c2 did not beat it by the 3 points the rule required.
- **Known limit:** the model under-counts complaints. It finds about 56% of negative comments, but it is always right when it says negative.
- **The backup** failed on 50-comment batches because its thinking used up the answer limit. For comments it now runs with `reasoning_effort: low`. That labelled every batch, at 81.5% overall and 83.5% Hindi on the fresh comments, close to the main model. Transcripts keep the M2 setting.
- Details: `docs/04-testing/evaluation.md`.
