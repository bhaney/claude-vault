from datetime import datetime, timezone

from claude_vault.models import Conversation, Message
from claude_vault.sync import SyncEngine

TS = datetime(2026, 7, 26, 21, 29, 8, tzinfo=timezone.utc)


def _engine(tmp_path) -> SyncEngine:
    (tmp_path / ".claude-vault").mkdir(parents=True, exist_ok=True)
    return SyncEngine(tmp_path)


def _conv(title, source=None, created=TS, cid="id-1"):
    return Conversation(
        id=cid,
        title=title,
        messages=[Message(role="human", content="x")],
        created_at=created,
        updated_at=created,
        source=source,
    )


def test_claude_filenames_are_unchanged(tmp_path):
    """Regression guard for every existing note: no source means no time."""
    path = _engine(tmp_path)._generate_path(_conv("Fix the bug"))
    assert path.name == "2026-07-26-Fix-the-bug.md"


def test_codex_filenames_carry_the_time(tmp_path):
    """Codex reuses prompts heavily, so date+title collides constantly. Real
    data: 30 sessions collapse to 11 filenames without this."""
    path = _engine(tmp_path)._generate_path(_conv("Fix the bug", source="codex"))
    assert path.name == "2026-07-26T212908-Fix-the-bug.md"


def test_codex_sessions_seconds_apart_get_distinct_names(tmp_path):
    """Two real ping sessions start 3s apart, and share an 8-char uuid7 prefix,
    so second precision is what separates them."""
    engine = _engine(tmp_path)
    a = engine._generate_path(
        _conv("Reply with exactly OK", source="codex", cid="019fa054-a")
    )
    b = engine._generate_path(
        _conv(
            "Reply with exactly OK",
            source="codex",
            created=TS.replace(second=11),
            cid="019fa054-b",
        )
    )
    assert a != b


def test_still_date_prefixed_for_daily_summary_matching(tmp_path):
    """daily-summary filters notes with filename.startswith('YYYY-MM-DD')."""
    path = _engine(tmp_path)._generate_path(_conv("x", source="codex"))
    assert path.name.startswith("2026-07-26")
