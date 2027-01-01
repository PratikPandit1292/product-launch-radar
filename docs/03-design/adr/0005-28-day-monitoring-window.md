# ADR-0005: 28-day monitoring window
**Status:** Accepted `[YOU]`
**Decision:** Monitor each product for 28 days from its start date, then stop and send a final retrospective.
**Clarified (2027-01-01, M4):**
- The start date is the **launch date**: day 1 is launch day and day 28 is the last day, even when monitoring starts late. A late start therefore gives a shorter window, not a later one.
- `launch-radar watch "<product>" --launch YYYY-MM-DD` saves the window. Outside it, `collect` does nothing and exits normally; the first `collect` after the last day marks the product `completed` (FR-21).
- A product without a launch date has no window and can always be collected, for one-time looks at older products (R10).
- Videos published up to 7 days before the launch count too, because many reviews come out just before it. Later runs search only from the last good run on, with 2 days of overlap (FR-06).

**Alternatives:** Monitor indefinitely; monitor 7 or 14 days.
**Consequences:** (+) Bounded quota and cost, matches the launch buzz period, and fits data-retention limits. (−) Late reviews are missed, and a full demo cycle takes 28 days (see R10).
