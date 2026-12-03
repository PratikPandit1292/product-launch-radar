# Part 10: Glossary

| Term | Plain meaning |
|---|---|
| **SDLC** | The full life of software: plan, design, build, test, release, maintain |
| **FR / NFR** | Functional requirement (what it does) / non-functional (how well: speed, security, cost) |
| **Acceptance criteria** | Yes/no checks that prove a story is done |
| **Given / When / Then** | A format for acceptance criteria: starting situation, action, expected result |
| **MoSCoW** | Must / Should / Could / Won't: a way to rank what to build first |
| **ADR** | Architecture Decision Record: a short note saying what was decided, why, and what else was considered |
| **Quota unit** | YouTube's "currency" for API usage. Each call costs units (1 for most reads), and you get a daily allowance. Search has its own separate daily call limit |
| **Rate limit** | A cap on how many calls you can make per minute or day (the LLM and YouTube both have them) |
| **Aspect** | A topic people judge, like "camera" or "price" |
| **Aspect-based sentiment** | Sentiment (positive, neutral, negative) for each aspect, not just overall |
| **Accuracy** | Share of items classified correctly |
| **Precision / recall / F1** | Precision: of items labelled positive, how many were right. Recall: of true positives, how many were found. F1: one score combining both. Macro F1 averages the classes equally |
| **Confusion matrix** | A table showing which classes get mixed up |
| **Spike / z-score** | A sudden jump; a z-score says how many standard deviations today is from the recent average |
| **Rolling average** | The average of the last N days, moving forward each day |
| **Incremental run** | A run that only fetches what is new since the last run |
| **Backfill** | Loading older data (for example videos since launch) so history exists immediately |
| **Idempotent** | Running it twice gives the same result, with no duplicates |
| **Evidence quote** | The exact text from a video or comment that supports a claim |
| **Hallucination** | When an LLM states something that is not in the source |
| **Data minimization** | Store only the data you actually need (for example no commenter names) |
| **CI** | Continuous Integration: automatic checks (lint, types, tests) on every change |
| **Pydantic** | A Python library that checks data has the right shape, used to validate LLM JSON |
| **Interface (in code)** | A fixed "plug shape" so a part (LLM, storage, source) can be swapped without changing the rest |
