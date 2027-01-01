import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from launch_radar.collector import TRANSCRIPT_PAUSE_S
from launch_radar.config import Settings
from launch_radar.evaluate import find_texts, load_gold
from launch_radar.extract import load_run_videos
from launch_radar.refresh import Target, load_targets, main
from launch_radar.transcripts import Transcript, TranscriptResult, TranscriptStatus

NOW = datetime(2027, 1, 20, 10, 0, tzinfo=UTC)
KEY = "AIza-not-a-real-key"
COMMENTS = """comment_id,video_id,product,language,label,first_label
a,v1,Phone X,en,positive,positive
b,v2,Phone X,hinglish,skip,skip
c,w1,Car Y,en,negative,negative
"""
FRESH = """comment_id,video_id,product,language,label
d,v1,Phone X,en,neutral
"""
VIDEOS = """video_id,product,language,overall,topic_1,topic_2,topic_3
v1,Phone X,en,positive,camera,design,battery
v3,Phone X,hi,positive,camera,design,battery
w1,Car Y,en,positive,camera,design,battery
"""
TEXTS = {"a": "good phone", "b": "mast hai bhai", "c": "bad car", "d": "is it out"}


class FakeYouTube:
    """Answers comments.list and videos.list from `texts` and `videos`; `errors` replaces
    the answer of a whole endpoint."""

    def __init__(self) -> None:
        self.texts = dict(TEXTS)
        self.updated: dict[str, str] = {}
        self.videos = {"v1", "v2", "v3", "w1"}
        self.errors: dict[str, httpx.Response | Exception] = {}
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        endpoint = request.url.path.rsplit("/", 1)[-1]
        error = self.errors.get(endpoint)
        if isinstance(error, Exception):
            raise error
        if error is not None:
            return error
        ids = request.url.params["id"].split(",")
        if endpoint == "comments":
            items = [self._comment(i) for i in ids if i in self.texts]
        else:
            items = [_video(i) for i in ids if i in self.videos]
        return httpx.Response(200, json={"items": items})

    def _comment(self, cid: str) -> dict[str, Any]:
        return {"id": cid, "snippet": {
            "textDisplay": self.texts[cid], "likeCount": 1,
            "publishedAt": "2026-12-01T00:00:00Z", "authorDisplayName": "Some Person",
            "updatedAt": self.updated.get(cid, "2026-12-01T00:00:00Z"),
        }}


def _video(video_id: str) -> dict[str, Any]:
    return {
        "id": video_id,
        "snippet": {"title": f"Review {video_id}", "description": "", "channelTitle": "Ch",
                    "publishedAt": "2026-12-01T00:00:00Z"},
        "contentDetails": {"duration": "PT5M"},
        "statistics": {"viewCount": "10"},
    }


class FakeTranscripts:
    def __init__(self, status: TranscriptStatus = "ok") -> None:
        self.status = status
        self.asked: list[str] = []

    def fetch(self, video_id: str) -> TranscriptResult:
        self.asked.append(video_id)
        if self.status != "ok":
            return TranscriptResult(video_id, self.status)
        return TranscriptResult(
            video_id, "ok", Transcript(video_id, "en", "auto", f"words of {video_id}"))


def write_labels(tmp_path: Path, videos: str = VIDEOS) -> None:
    folder = tmp_path / "labels"
    folder.mkdir(exist_ok=True)
    for name, text in (("comments", COMMENTS), ("fresh_comments", FRESH), ("videos", videos)):
        (folder / f"{name}.csv").write_text(text, encoding="utf-8")


def run(
    tmp_path: Path, youtube: FakeYouTube, transcripts: FakeTranscripts | None = None,
    *, key: str = KEY, now: datetime = NOW, pauses: list[float] | None = None,
) -> tuple[int, str]:
    lines: list[str] = []
    code = main(
        [],
        settings=Settings(youtube_api_key=key),
        http=httpx.Client(transport=httpx.MockTransport(youtube)),
        provider=transcripts or FakeTranscripts(),
        labels_dir=tmp_path / "labels",
        runs_dir=tmp_path / "runs",
        eval_dir=tmp_path / "eval",
        sleep=(pauses if pauses is not None else []).append,
        clock=lambda: now,
        out=lines.append,
    )
    text = "\n".join(lines)
    assert KEY not in text
    return code, text


def saved(tmp_path: Path, slug: str = "phone-x") -> Path:
    return tmp_path / "eval" / "refresh" / slug / "2027-01-20T10-00-00Z.json"


def write_old_run(tmp_path: Path, name: str, texts: dict[str, str]) -> None:
    folder = tmp_path / "runs" / "phone-x"
    folder.mkdir(parents=True, exist_ok=True)
    comments = [{"comment_id": cid, "text": text} for cid, text in texts.items()]
    (folder / name).write_text(
        json.dumps({"videos": [{"comments": {"comments": comments}}]}), encoding="utf-8")


def test_targets_join_the_answer_keys_per_product(tmp_path: Path) -> None:
    write_labels(tmp_path)
    car, phone = load_targets(tmp_path / "labels")
    assert (car.product, car.videos, car.video_ids) == ("Car Y", ["w1"], ["w1"])
    assert [c.comment_id for c in phone.comments] == ["a", "b", "d"]  # skips are needed too
    assert phone.video_ids == ["v1", "v3", "v2"]
    assert phone.units == 2 and Target("Empty", [], []).units == 0


def test_the_real_answer_keys_cost_six_units() -> None:
    targets = load_targets(Path(__file__).parents[1] / "eval" / "labels")
    assert sum(len(t.comments) for t in targets) == 160
    assert sum(len(t.videos) for t in targets) == 10
    assert sum(t.units for t in targets) == 6


def test_refresh_writes_files_that_evaluate_and_extract_can_read(tmp_path: Path) -> None:
    write_labels(tmp_path)
    youtube, transcripts, pauses = FakeYouTube(), FakeTranscripts(), list[float]()
    code, text = run(tmp_path, youtube, transcripts, pauses=pauses)
    assert code == 0
    assert "Comments    : 3 of 3 found, 0 no longer on YouTube, 0 failed" in text
    assert "Quota used  : 4 units" in text and len(youtube.requests) == 4
    assert transcripts.asked == ["w1", "v1", "v3"]  # only answer-key videos
    assert pauses == [TRANSCRIPT_PAUSE_S] * 2

    gold = load_gold(tmp_path / "labels" / "comments.csv")
    found, missing = find_texts(gold, tmp_path / "runs", tmp_path / "eval" / "refresh")
    assert [i.text for i in found] == ["good phone", "mast hai bhai", "bad car"]
    assert missing == []

    videos = load_run_videos(saved(tmp_path))
    assert [(v.video_id, v.title, v.text) for v in videos.videos] == [
        ("v1", "Review v1", "words of v1"), ("v3", "Review v3", "words of v3")]
    assert (videos.product, videos.no_transcript) == ("Phone X", 1)
    raw = saved(tmp_path).read_text(encoding="utf-8")
    assert "Some Person" not in raw and "author" not in raw  # D5
    assert json.loads(raw)["summary"]["started_at"] == NOW.isoformat()
    assert not (tmp_path / "runs").exists()


def test_deleted_changed_and_edited_comments_are_counted(tmp_path: Path) -> None:
    write_labels(tmp_path)
    write_old_run(tmp_path, "2026-12-14T00-00-00Z.json", {"a": "good   phone", "d": "older"})
    write_old_run(tmp_path, "2026-12-20T00-00-00Z.json", {"d": "as labelled"})
    # Newer than the labels, so it may already hold the edited text: not used.
    write_old_run(tmp_path, "2027-01-05T00-00-00Z.json", {"d": "is it out"})
    (tmp_path / "runs" / "phone-x" / "2026-12-21T00-00-00Z.json").write_text("{}", "utf-8")
    youtube = FakeYouTube()
    youtube.updated = {"a": "2027-01-02T00:00:00Z", "c": "2027-01-02T00:00:00Z"}
    del youtube.texts["b"]
    code, text = run(tmp_path, youtube)
    assert code == 0
    assert "Comments    : 2 of 3 found, 1 no longer on YouTube, 0 failed" in text
    assert "Changed text: 1 of the 2 whose labelled text is still in a run file" in text
    assert "Maybe edited: 1 more were edited since 2026-12-13" in text
    for hidden in TEXTS.values():
        assert hidden not in text  # numbers only on screen
    notes = json.loads(saved(tmp_path).read_text(encoding="utf-8"))["refresh"]
    assert notes == {"comments_gone": ["b"], "comments_failed": [], "text_changed": ["d"],
                     "maybe_edited": []}
    notes = json.loads(saved(tmp_path, "car-y").read_text(encoding="utf-8"))["refresh"]
    assert notes["maybe_edited"] == ["c"]


@pytest.mark.parametrize("error", [httpx.Response(503), httpx.ConnectTimeout("slow")])
def test_one_failing_part_does_not_stop_the_rest(
    tmp_path: Path, error: httpx.Response | Exception
) -> None:
    write_labels(tmp_path)
    youtube = FakeYouTube()
    youtube.errors = {"videos": error}
    code, text = run(tmp_path, youtube)
    assert code == 0 and "Comments    : 3 of 3 found" in text
    assert "no title or description for 2 answer-key video(s)" in text
    assert [v.title for v in load_run_videos(saved(tmp_path)).videos] == ["", ""]

    youtube.errors = {"comments": error}
    code, text = run(tmp_path, youtube)
    assert code == 0 and "Comments    : 0 of 3 found, 0 no longer on YouTube, 3 failed" in text
    assert "run this again later" in text


def test_transcripts_stop_after_repeated_blocks(tmp_path: Path) -> None:
    rows = "".join(f"x{i},Phone X,en,positive,camera,design,battery\n" for i in range(5))
    write_labels(tmp_path, VIDEOS + rows)
    transcripts = FakeTranscripts("blocked")
    code, text = run(tmp_path, FakeYouTube(), transcripts)
    assert code == 0 and len(transcripts.asked) == 3
    assert "Transcripts : blocked 7" in text
    assert "Extract with" not in text and "run this again later" in text


def test_nothing_fetched_writes_nothing(tmp_path: Path) -> None:
    write_labels(tmp_path)
    youtube = FakeYouTube()
    youtube.texts = {}
    code, text = run(tmp_path, youtube, FakeTranscripts("no_captions"))
    assert code == 1 and "no file was written" in text
    assert not (tmp_path / "eval").exists()


def test_youtube_refusing_stops_the_run(tmp_path: Path) -> None:
    write_labels(tmp_path)
    refusal = {"error": {"errors": [{"reason": "keyInvalid"}]}}
    for endpoint in ("comments", "videos"):
        youtube, transcripts = FakeYouTube(), FakeTranscripts()
        youtube.errors = {endpoint: httpx.Response(400, json=refusal)}
        code, text = run(tmp_path, youtube, transcripts)
        assert code == 1 and "HTTP 400: keyInvalid" in text
        assert transcripts.asked == []


def test_not_enough_quota_makes_no_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_labels(tmp_path)
    monkeypatch.setattr(Target, "units", property(lambda self: 1_000_000))
    youtube = FakeYouTube()
    code, text = run(tmp_path, youtube)
    assert code == 1 and "not enough quota" in text and youtube.requests == []


def test_usage_errors(tmp_path: Path) -> None:
    youtube = FakeYouTube()
    assert run(tmp_path, youtube)[0] == 2  # no answer key
    write_labels(tmp_path)
    assert run(tmp_path, youtube, key="") == (2, "Missing in .env: YOUTUBE_API_KEY")
    write_labels(tmp_path, VIDEOS + ",Phone X,en,positive,camera,design,battery\n")
    code, text = run(tmp_path, youtube)
    assert code == 2 and "without video_id or product" in text
    (tmp_path / "labels" / "videos.csv").unlink()
    code, text = run(tmp_path, youtube)
    assert code == 2 and "no answer key" in text
    assert youtube.requests == []


def test_refreshed_files_are_deleted_after_30_days(tmp_path: Path) -> None:
    write_labels(tmp_path)
    run(tmp_path, FakeYouTube())
    code, text = run(tmp_path, FakeYouTube(), now=NOW + timedelta(days=31))
    assert code == 0 and "Deleted 2 refreshed file(s) older than 30 days" in text
    assert not saved(tmp_path).exists()
