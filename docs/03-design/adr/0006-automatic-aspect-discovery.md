# ADR-0006: Automatic aspect discovery
**Status:** Proposed `[DRAFT]` (follows your Q5 choice)
**Decision:** Two passes. Pass 1 extracts free-form aspects per video or comment batch. Pass 2 merges synonyms into 6 to 10 standard aspects for the product (using the LLM with the full aspect list, optionally embeddings), then stores the mapping.
**Alternatives:** A fixed aspect list per product type (more consistent, but not generic).
**Consequences:** (+) Works for phones, cars, and anything else. (−) Names can drift, so the mapping is stored and reviewed on the evaluation set.
