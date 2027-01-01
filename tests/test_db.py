import io
from datetime import UTC, date, datetime
from typing import Any

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.runtime.migration import MigrationContext
from sqlalchemy import CheckConstraint, Connection, Engine, inspect, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

import dbtools
from launch_radar.cli import main
from launch_radar.config import Settings
from launch_radar.db import (
    DatabaseError,
    alembic_config,
    connect,
    parse_url,
    safe_url,
    status,
    upgrade,
)
from launch_radar.db.models import (
    AspectScore,
    Base,
    Comment,
    Extraction,
    Product,
    Run,
    TopicCard,
    TopicMapRow,
    Transcript,
    Video,
)

NOW = datetime(2027, 1, 2, 12, 0, tzinfo=UTC)
TABLES = {
    "products", "runs", "videos", "transcripts", "comments", "extractions", "topic_map",
    "aspect_scores", "topic_cards",
}
UNREACHABLE = "postgresql://radar:s3cret@127.0.0.1:1/launch_radar"  # nothing listens on port 1


def run_cli(url: str, action: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = main(["db", action], load_settings=lambda: Settings(database_url=url),
                out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# --- addresses and safety (no database needed) ----------------------------------------


@pytest.mark.parametrize("url, shown", [
    ("postgresql+psycopg://radar:s3cret@localhost:5432/lr", "radar:***@localhost:5432/lr"),
    (" postgres://radar:s3cret@db/lr?password=s3cret ", "radar:***@db/lr"),
    ("postgresql:///lr", "localhost/lr"),
])
def test_safe_url_hides_the_password(url: str, shown: str) -> None:
    assert safe_url(parse_url(url)) == shown
    assert safe_url(connect(url).url) == shown  # what messages about an engine use


@pytest.mark.parametrize("url", [
    "s3cret", "mysql://u:s3cret@localhost/lr", "postgresql://u:s3cret@localhost",
    "postgresql://u:s3cret/x@localhost:port/lr",
])
def test_bad_address_is_refused_without_repeating_it(url: str) -> None:
    with pytest.raises(DatabaseError) as caught:
        parse_url(url)
    assert "s3cret" not in str(caught.value)
    code, _, err = run_cli(url, "status")
    assert code == 2 and "DATABASE_URL" in err and "s3cret" not in err


@pytest.mark.parametrize("action", ["status", "upgrade"])
def test_database_down_is_one_plain_line(action: str) -> None:
    code, out, err = run_cli(UNREACHABLE, action)
    assert (code, out) == (1, "")
    assert err.startswith("Error: cannot connect to radar:***@127.0.0.1:1/launch_radar.")
    assert err.count("\n") == 1 and "s3cret" not in err


def test_cli_needs_an_address() -> None:
    code, _, err = run_cli("", "status")
    assert code == 2 and "DATABASE_URL is not set" in err


def test_tests_refuse_a_real_database_and_ci_cannot_skip_them() -> None:
    with pytest.raises(RuntimeError, match="must end in _test"):
        dbtools.test_database_url({"TEST_DATABASE_URL": "postgresql://u@localhost/launch_radar"})
    with pytest.raises(pytest.skip.Exception):
        dbtools.test_database_url({"DATABASE_URL": "postgresql://u@localhost/x_test"})
    with pytest.raises(pytest.fail.Exception):
        dbtools.test_database_url({"REQUIRE_DB_TESTS": "1"})


def test_no_table_can_hold_an_author() -> None:
    columns = {c.name for table in Base.metadata.sorted_tables for c in table.columns}
    assert not [c for c in columns if "author" in c or "commenter" in c]  # D5


# --- building the tables --------------------------------------------------------------


def test_migrations_build_exactly_the_tables_in_the_code(db: Connection) -> None:
    assert set(inspect(db).get_table_names()) == TABLES | {"alembic_version"}
    context = MigrationContext.configure(db, opts={"compare_server_default": True})
    assert compare_metadata(context, Base.metadata) == []
    for table in Base.metadata.sorted_tables:  # the comparison above leaves out checks
        built = {c["name"] for c in inspect(db).get_check_constraints(table.name)}
        assert built == {c.name for c in table.constraints if isinstance(c, CheckConstraint)}


def test_migration_can_be_undone_and_redone(empty_db: Engine) -> None:
    upgrade(empty_db)
    with empty_db.begin() as connection:
        command.downgrade(alembic_config(connection), "base")
    with empty_db.connect() as connection:
        assert inspect(connection).get_table_names() == ["alembic_version"]
    assert upgrade(empty_db).up_to_date


def test_upgrade_twice_keeps_the_rows(empty_db: Engine) -> None:
    upgrade(empty_db)
    with Session(empty_db) as session:
        session.add(product())
        session.commit()
    result = upgrade(empty_db)
    assert result.up_to_date and result.rows["products"] == 1


def test_cli_status_before_and_after_upgrade(empty_db: Engine) -> None:
    url = dbtools.test_database_url()
    code, out, _ = run_cli(url, "status")
    assert code == 0 and "no tables yet. Run: launch-radar db upgrade" in out
    code, out, _ = run_cli(url, "upgrade")
    assert code == 0 and "0002 (up to date)" in out
    assert all(f"  {table}" in out for table in TABLES)
    assert run_cli(url, "status")[1] == out


def test_a_version_this_code_does_not_know_is_not_up_to_date(empty_db: Engine) -> None:
    upgrade(empty_db)
    with empty_db.begin() as connection:
        connection.execute(text("UPDATE alembic_version SET version_num = '0000'"))
    assert not status(empty_db).up_to_date
    assert "this code expects 0002" in run_cli(dbtools.test_database_url(), "status")[1]


def test_refused_change_is_a_plain_error(empty_db: Engine) -> None:
    with empty_db.begin() as connection:
        connection.execute(text("CREATE TABLE products (id int)"))  # in the way
    code, _, err = run_cli(dbtools.test_database_url(), "upgrade")
    assert code == 1 and "refused the change (DuplicateTable)" in err
    assert status(empty_db).version is None  # all or nothing


# --- the "only once" rules ------------------------------------------------------------


def product(**changes: Any) -> Product:
    return Product(**{"slug": "phone-x", "name": "Phone X", "keywords": ["camera"], **changes})


def video(product_id: int, video_id: str = "v1") -> Video:
    return Video(product_id=product_id, video_id=video_id, title="t", description="",
                 channel_title="c", transcript_status="ok", comments_status="ok",
                 data_quality="full", fetched_at=NOW)


def rows_of(product_id: int, video_ref: int) -> dict[str, Any]:
    """Makes one valid row per table that has an "only once" rule."""
    text_, when = {"model": "m", "prompt_version": "v2"}, {"created_at": NOW}

    def score(**changes: Any) -> AspectScore:
        return AspectScore(**{
            "product_id": product_id, "day": date(2027, 1, 1), "aspect": "camera",
            "language": "en", "source": "comment", "sponsor_group": "organic",
            "positive": 1, "neutral": 0, "negative": 0, **changes})

    return {
        "product": product,
        "run": lambda: Run(product_id=product_id, started_at=NOW, stats={}),
        "video": lambda: video(product_id),
        "transcript": lambda: Transcript(video_ref=video_ref, language="hi",
                                         caption_type="auto", text="x", fetched_at=NOW),
        "comment": lambda: Comment(video_ref=video_ref, comment_id="c1", text="x",
                                   fetched_at=NOW),
        "extraction": lambda: Extraction(
            product_id=product_id, source_type="comment", source_id="c1", video_id="v1",
            aspects=[], claims=[], red_flags=[], overall_sentiment="neutral", **text_, **when),
        "topic_map": lambda: TopicMapRow(product_id=product_id, member="cam", aspect="camera",
                                         updated_at=NOW, **text_, **when),
        "score": score,
        "score without day": lambda: score(day=None),
        "overall score": lambda: score(day=None, aspect=None),
        "topic card": lambda: TopicCard(
            product_id=product_id, aspect="camera", summary="s", dislikes=[], likes=[],
            requests=[], notes=[], comments_sent=1, comments_total=1, reviewer_quotes_sent=0,
            fingerprint="f", **text_, **when),
    }


@pytest.mark.parametrize("kind", [
    "product", "run", "video", "transcript", "comment", "extraction", "topic_map", "score",
    "score without day", "overall score", "topic card",
])
def test_the_same_row_twice_is_refused(db: Connection, kind: str) -> None:
    with Session(db) as session:
        base = product(slug="base")
        session.add(base)
        session.flush()
        parent = video(base.id, "parent")
        session.add(parent)
        session.flush()
        make = rows_of(base.id, parent.id)[kind]
        session.add(make())
        session.flush()
        session.add(make())
        with pytest.raises(IntegrityError, match="uq_"):
            session.flush()


@pytest.mark.parametrize("bad, rule", [
    (lambda pid: product(slug="b", status="paused"), "ck_products_status"),
    (lambda pid: product(slug="b", window_start=date(2027, 2, 1),
                         window_end=date(2027, 1, 1)), "ck_products_window"),
    (lambda pid: Run(product_id=pid, started_at=NOW, status="?", stats={}), "ck_runs_status"),
    (lambda pid: rows_of(pid, 0)["score"](negative=-1), "ck_aspect_scores_counts"),
    (lambda pid: rows_of(pid, 0)["score"](sponsor_group="?"),
     "ck_aspect_scores_sponsor_group"),
])
def test_impossible_values_are_refused(db: Connection, bad: Any, rule: str) -> None:
    with Session(db) as session:
        base = product()
        session.add(base)
        session.flush()
        session.add(bad(base.id))
        with pytest.raises(IntegrityError, match=rule):
            session.flush()


def test_llm_output_and_hindi_text_come_back_unchanged(db: Connection) -> None:
    aspects = [{"name": "mileage", "sentiment": "negative", "evidence": "माइलेज ठीक नहीं है 😅"}]
    with Session(db) as session:
        base = product()
        session.add(base)
        session.flush()
        row = rows_of(base.id, 0)["extraction"]()
        row.aspects = aspects
        session.add(row)
        session.flush()
        session.expire_all()
        saved = session.scalars(select(Extraction)).one()
        assert saved.aspects == aspects and saved.created_at == NOW


def test_deleting_a_video_removes_its_raw_text_but_not_the_extraction(db: Connection) -> None:
    with Session(db) as session:
        base = product()
        session.add(base)
        session.flush()
        parent = video(base.id)
        session.add(parent)
        session.flush()
        make = rows_of(base.id, parent.id)
        session.add_all([make[k]() for k in ("transcript", "comment", "extraction")])
        session.flush()
        session.delete(parent)
        session.flush()
        assert not session.scalars(select(Transcript)).all()
        assert not session.scalars(select(Comment)).all()
        assert len(session.scalars(select(Extraction)).all()) == 1
