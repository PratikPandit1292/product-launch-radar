# Answer key (D2)

Written by `python -m launch_radar.goldset save` from the hand-labelled sheets
(how to label: `docs/04-testing/labelling-guide.md`).

- `comments.csv`: `comment_id, video_id, product, language, label` and, after the blind
  re-check (`python -m launch_radar.recheck save`), `first_label`: the original label, kept
  so both passes stay on record. `label` is the one used for scoring.
- `fresh_comments.csv`: the same columns as `comments.csv` (without `first_label`). These are 60
  comments labelled after prompt c2 was written and never used for tuning: the final check
  (`python -m launch_radar.freshset save`).
- `videos.csv`: `video_id, product, language, overall, topic_1, topic_2, topic_3`. Written by
  `python -m launch_radar.videoscore save` (not by `goldset save`): `topic_1..3` are the three
  standard topics with the most labelled features in that video.
- `video_aspects.csv`: `video_id, product, aspect, topic, sentiment`: every feature the
  reviewer judges, in our own short words (never the reviewer's sentence), with a standard
  topic and positive / neutral (average) / negative. Used by `python -m launch_radar.videoscore`.

**Do not run `goldset save` again:** it rewrites `comments.csv` (losing the re-check's
`first_label`) and `videos.csv` from the old sheets.

These files hold **IDs and labels only, never comment text or titles**, so they can be
committed and kept for every future accuracy test. YouTube text is deleted after 30 days
(NFR-07). When the evaluation (M3 step 4) runs, it reads the text from a fresh run file or
re-fetches these comments by ID. `[VERIFY policy]`: confirm that keeping IDs and our own
labels longer than 30 days fits YouTube's API policy.
