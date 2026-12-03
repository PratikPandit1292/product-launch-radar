# Part 3: User stories

Priority: **Must / Should / Could / Won't (v1)**.

**US-01 Collect launch data (Must)**
As a product manager, I want to enter a product name and launch date so that the system gathers what creators and viewers say.
- Given a product name, when I start monitoring, then a 28-day window is created and the first run collects up to 50 relevant videos.
- Given a video has no captions, when collection runs, then the video is kept with status `no_captions` and the run continues.

**US-02 See what people like and dislike (Must)**
As a product manager, I want results grouped by topic (for example camera, battery, price) so that I know what drives opinion.
- Given collected data, when analysis finishes, then each of 6 to 10 aspects shows a positive/neutral/negative split.
- Given any aspect score, when I open it, then I see at least one evidence quote with a link to the video or comment.

**US-03 Spot problems early (Must)**
As a product manager, I want an immediate alert when negative feedback jumps or a serious issue appears so that I can respond quickly.
- Given a normal baseline, when today's negative share exceeds the spike rule, then an alert email is sent after that run.
- Given a comment mentions a fake or counterfeit product, when it is detected, then an alert names the source.

**US-04 Separate paid from organic reviews (Should)**
As a product manager, I want sponsored videos flagged so that I can see whether paid reviews are more positive.
- Given a video title contains `#ad`, when it is processed, then it is marked sponsored.
- Given sponsored and organic videos, when the report is built, then sentiment is shown for each group.

**US-05 Get a regular summary without logging in (Must)**
As a product manager, I want a weekly email so that I stay informed without opening anything.
- Given an active product, when a week ends, then one email with top strengths, top complaints, alerts, and a dashboard link is sent.
- Given day 28, when the window ends, then a final retrospective email is sent and collection stops.

**US-06 Browse results on a dashboard (Should)**
As a product manager, I want a simple dashboard so that I can look at details and trends.
- Given a monitored product, when I open the dashboard, then I see overview, aspects, timeline, videos, and alerts.
- Given any chart, when data is missing for a day, then the page still loads and shows the gap.

**US-07 Debug a bad run (Must)**
As a developer, I want every failure logged with a reason so that I can fix problems.
- Given a failed transcript fetch, when the run ends, then the log and run summary show the video and error type.
- Given quota is about to run out, when a run is requested, then it stops safely and logs why.

**US-08 Understand Hindi content (Should)**
As a product manager in India, I want Hindi and Hinglish reviews included so that I do not miss half the conversation.
- Given a Hindi transcript or comment, when it is processed, then it gets sentiment and aspects like English content.
- Given the report, when I view it, then language is shown as a breakdown.

**US-09 Chat with the data (Won't in v1)**
Moved to the v2 backlog.
