# ADR-0004: LLM choice
**Status:** Open, decide after a comparison `[DRAFT]`
**Context:** Free tier only. Needs reliable JSON output, usable Hindi, and enough throughput for about 50 videos plus comments in 10 minutes.
**Decision (process):** Run 10 sample transcripts (5 English, 5 Hindi) and 50 comments through Groq and Gemini free tiers. Compare JSON validity rate, Hindi quality, latency, and rate limits `[VERIFY current free-tier limits]`. Pick one as primary and one as backup, both behind an `LLMClient` interface.
**Consequences:** Free-tier limits may force slower runs; the system must queue and back off rather than fail.
