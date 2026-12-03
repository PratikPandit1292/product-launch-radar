# ADR-0002: Data sources
**Status:** Proposed `[YOU, Q6]`
**Decision:** YouTube only in v1 (videos, transcripts, comments).
**Alternatives:** Reddit; Amazon/Flipkart reviews; Instagram/Facebook (API only gives data for accounts you own, and scraping breaks terms).
**Consequences:** (+) One source to get right. (−) No customer reviews from selling sites in v1. The common `Collector` interface lets v2 add sources.
