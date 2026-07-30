"""Source auto-detection tests, asserting on the parser actually chosen.

The pre-existing detection tests only assert ``exit_code == 0``, which stays
true even if routing silently changes — exactly the failure mode that made
``~/.codex`` sync 0 conversations and report success. These patch the parser
classes and assert which one was constructed.
"""

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from claude_vault.cli import app

runner = CliRunner()

ROLLOUT = "rollout-2026-07-29T14-08-47-019faf10-9561-7e10-9c57-8afdee8b945f.jsonl"


def _codex_dir(name=".codex") -> Path:
    """A ~/.codex lookalike, including the top-level jsonl files that made the
    old detection chain misroute it to the Claude Code parser."""
    root = Path(name)
    day = root / "sessions" / "2026" / "07" / "29"
    day.mkdir(parents=True)
    (day / ROLLOUT).write_text("{}\n")
    (root / "history.jsonl").write_text("{}\n")
    (root / "session_index.jsonl").write_text("{}\n")
    return root


@patch("claude_vault.cli.ClaudeCodeHistoryParser")
@patch("claude_vault.cli.CodexParser")
def test_codex_dir_routes_to_codex_parser(mock_codex, mock_code, tmp_path):
    """Fails on the original code: ~/.codex contains history.jsonl, so the
    `any(glob("*.jsonl"))` catch-all claimed it for the Claude parser."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        source = _codex_dir()
        result = runner.invoke(app, ["sync", str(source), "--dry-run"])
        assert result.exit_code == 0
        assert mock_codex.called
        assert not mock_code.called


@patch("claude_vault.cli.ClaudeCodeHistoryParser")
@patch("claude_vault.cli.CodexParser")
def test_sessions_dir_and_single_rollout_route_to_codex(
    mock_codex, mock_code, tmp_path
):
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        source = _codex_dir()
        runner.invoke(app, ["sync", str(source / "sessions"), "--dry-run"])
        runner.invoke(
            app,
            [
                "sync",
                str(source / "sessions" / "2026" / "07" / "29" / ROLLOUT),
                "--dry-run",
            ],
        )
        assert mock_codex.call_count == 2
        assert not mock_code.called


@patch("claude_vault.cli.ClaudeCodeHistoryParser")
@patch("claude_vault.cli.CodexParser")
def test_claude_dir_still_routes_to_code_parser(mock_codex, mock_code, tmp_path):
    """Non-regression: adding the codex branch must not steal ~/.claude."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        source = Path(".claude")
        (source / "projects" / "abc123").mkdir(parents=True)
        (source / "projects" / "abc123" / "session.jsonl").touch()
        (source / "history.jsonl").touch()
        result = runner.invoke(app, ["sync", str(source), "--dry-run"])
        assert result.exit_code == 0
        assert mock_code.called
        assert not mock_codex.called


@patch("claude_vault.cli.ClaudeCodeHistoryParser")
@patch("claude_vault.cli.CodexParser")
def test_loose_jsonl_dir_still_routes_to_code_parser(mock_codex, mock_code, tmp_path):
    """Non-regression for test_sync_auto_detects_loose_jsonl_dir."""
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        source = Path("claude-jsonl-dump")
        source.mkdir()
        (source / "session1.jsonl").touch()
        result = runner.invoke(app, ["sync", str(source), "--dry-run"])
        assert result.exit_code == 0
        assert mock_code.called
        assert not mock_codex.called


@patch("claude_vault.cli.ClaudeCodeHistoryParser")
@patch("claude_vault.cli.CodexParser")
def test_plain_jsonl_file_still_routes_to_code_parser(mock_codex, mock_code, tmp_path):
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        source = Path("session.jsonl")
        source.touch()
        runner.invoke(app, ["sync", str(source), "--dry-run"])
        assert mock_code.called
        assert not mock_codex.called


def test_explicit_codex_source_uses_default_path(tmp_path, monkeypatch):
    """--source codex with no path resolves to DEFAULT_SESSIONS_PATH. Pointed at
    a nonexistent dir because ~/.codex/sessions exists on a real machine."""
    from claude_vault.codex_parser import CodexParser

    monkeypatch.setattr(
        CodexParser, "DEFAULT_SESSIONS_PATH", tmp_path / "nope" / "sessions"
    )
    with runner.isolated_filesystem(temp_dir=tmp_path):
        runner.invoke(app, ["init"])
        result = runner.invoke(app, ["sync", "--source", "codex"])
        assert result.exit_code == 1
        assert "not found" in result.stdout
