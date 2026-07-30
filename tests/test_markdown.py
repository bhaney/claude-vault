from datetime import datetime, timezone

from claude_vault.markdown import MarkdownGenerator
from claude_vault.models import Conversation, Message

TS = datetime(2026, 7, 30, 14, 30, tzinfo=timezone.utc)


def _conv(messages, source=None):
    return Conversation(
        id="test-id",
        title="Test",
        messages=messages,
        created_at=TS,
        updated_at=TS,
        tags=["t"],
        source=source,
    )


def test_codex_source_renders_codex_label():
    conv = _conv(
        [
            Message(role="human", content="hi"),
            Message(role="assistant", content="hello"),
        ],
        source="codex",
    )
    md = MarkdownGenerator().generate(conv)
    assert "## 👤 You" in md
    assert "## 🤖 Codex" in md
    assert "🤖 Claude" not in md


def test_default_source_renders_claude_label():
    """Regression guard for every note already in the vault: a conversation
    with no source must render exactly as it does today."""
    conv = _conv(
        [
            Message(role="human", content="hi"),
            Message(role="assistant", content="hello"),
        ]
    )
    md = MarkdownGenerator().generate(conv)
    assert "## 👤 You" in md
    assert "## 🤖 Claude" in md
    assert "Codex" not in md


def test_unmapped_role_still_falls_through_to_bold():
    """ClaudeCodeHistoryParser emits raw 'user'/'assistant' roles, so its notes
    render '## **user**'. Adding a source must not change that."""
    conv = _conv(
        [
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
        ]
    )
    md = MarkdownGenerator().generate(conv)
    assert "## **user**" in md
    assert "## 🤖 Claude" in md


def test_source_absent_from_frontmatter_when_unset():
    """Guarded so no existing note's frontmatter changes on re-sync."""
    conv = _conv([Message(role="human", content="hi")])
    assert "source:" not in MarkdownGenerator().generate(conv)


def test_source_in_frontmatter_when_set():
    conv = _conv([Message(role="human", content="hi")], source="codex")
    assert "source: codex" in MarkdownGenerator().generate(conv)


def test_codex_note_round_trips_through_the_markdown_reparser():
    """`retag` re-reads notes by their rendered role label, so 🤖 Codex has to
    be in that pattern or a Codex note becomes one giant human message."""
    import frontmatter

    from claude_vault.parser import ClaudeExportParser

    conv = _conv(
        [
            Message(role="human", content="question"),
            Message(role="assistant", content="answer"),
        ],
        source="codex",
    )
    reparsed = ClaudeExportParser().parse_conversation_from_markdown(
        frontmatter.loads(MarkdownGenerator().generate(conv))
    )
    assert [m.role for m in reparsed.messages] == ["human", "assistant"]
    assert reparsed.messages[1].content == "answer"
