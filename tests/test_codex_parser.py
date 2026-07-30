import json
from datetime import timezone
from pathlib import Path

import pytest

from claude_vault.codex_parser import CodexParser, is_codex_path
from claude_vault.markdown import MarkdownGenerator

TS = "2026-07-29T18:08:47.476Z"
SID = "019faf10-9561-7e10-9c57-8afdee8b945f"
SID2 = "019faf10-9561-7e10-9c57-000000000002"

# Deliberately huge: proves the system prompt never reaches a note.
BIG_INSTRUCTIONS = "X" * 20000


def _rec(type_, payload, ts=TS):
    return json.dumps({"timestamp": ts, "type": type_, "payload": payload})


def _meta(session_id=SID, cwd="/Users/dev/myproj", originator="codex-tui", ts=TS):
    return _rec(
        "session_meta",
        {
            "session_id": session_id,
            "id": session_id,
            "timestamp": ts,
            "cwd": cwd,
            "originator": originator,
            "source": "cli",
            "cli_version": "0.146.0",
            "base_instructions": BIG_INSTRUCTIONS,
        },
        ts,
    )


def _user(text, ts=TS):
    return _rec(
        "event_msg", {"type": "user_message", "message": text, "images": []}, ts
    )


def _agent(text, ts=TS):
    return _rec(
        "event_msg",
        {"type": "agent_message", "message": text, "phase": "commentary"},
        ts,
    )


def _fcall(call_id, name, args, ts=TS):
    return _rec(
        "response_item",
        {
            "type": "function_call",
            "name": name,
            "arguments": json.dumps(args),
            "call_id": call_id,
        },
        ts,
    )


def _fout(call_id, output, ts=TS):
    return _rec(
        "response_item",
        {"type": "function_call_output", "call_id": call_id, "output": output},
        ts,
    )


def _ctc(call_id, name, input_, ts=TS):
    return _rec(
        "response_item",
        {"type": "custom_tool_call", "name": name, "input": input_, "call_id": call_id},
        ts,
    )


def _noise(ts=TS):
    return [
        _rec(
            "response_item",
            {
                "type": "reasoning",
                "encrypted_content": "gAAAAsecret",
                "summary": [],
                "content": None,
            },
            ts,
        ),
        _rec("event_msg", {"type": "token_count", "info": {}}, ts),
        _rec("world_state", {"state": {"agents_md": {"text": "AGENTS SECRET"}}}, ts),
        _rec("turn_context", {"cwd": "/Users/dev/myproj"}, ts),
        _rec("event_msg", {"type": "task_started"}, ts),
        _rec(
            "response_item",
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "<environment_context>x"}],
            },
            ts,
        ),
        _rec(
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "DUPLICATE"}],
            },
            ts,
        ),
    ]


def _write_rollout(root, *lines, session_id=SID, ts=TS, **meta_kw):
    """Write one rollout file under <root>/sessions/YYYY/MM/DD/."""
    day = root / "sessions" / ts[:4] / ts[5:7] / ts[8:10]
    day.mkdir(parents=True, exist_ok=True)
    stamp = f"{ts[:10]}T{ts[11:13]}-{ts[14:16]}-{ts[17:19]}"
    path = day / f"rollout-{stamp}-{session_id}.jsonl"
    body = [_meta(session_id=session_id, ts=ts, **meta_kw), *lines]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def codex_root(tmp_path):
    root = tmp_path / ".codex"
    root.mkdir()
    # Top-level noise that must never be parsed as a session.
    (root / "history.jsonl").write_text('{"session_id":"x","ts":1,"text":"junk"}\n')
    (root / "session_index.jsonl").write_text('{"id":"x","thread_name":"junk"}\n')
    return root


# --- discovery ---------------------------------------------------------------


def test_is_codex_path_accepts_the_expected_shapes(codex_root, tmp_path):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    assert is_codex_path(codex_root)
    assert is_codex_path(codex_root / "sessions")
    rollout = next((codex_root / "sessions").rglob("rollout-*.jsonl"))
    assert is_codex_path(rollout)
    assert is_codex_path(rollout.parent)


def test_is_codex_path_rejects_a_claude_dir(tmp_path):
    """Regression guard: the CLI checks is_codex_path first, so it must not
    claim a ~/.claude directory."""
    claude = tmp_path / ".claude"
    (claude / "projects" / "abc").mkdir(parents=True)
    (claude / "projects" / "abc" / "session.jsonl").write_text("{}\n")
    (claude / "history.jsonl").write_text("{}\n")
    assert not is_codex_path(claude)
    assert not is_codex_path(claude / "projects" / "abc" / "session.jsonl")


def test_parses_from_codex_root_ignoring_top_level_jsonl(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    convs = CodexParser().parse(codex_root)
    assert len(convs) == 1
    assert "junk" not in convs[0].title


def test_parses_sessions_dir_and_single_file(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    rollout = next((codex_root / "sessions").rglob("rollout-*.jsonl"))
    from_sessions = CodexParser().parse(codex_root / "sessions")
    from_file = CodexParser().parse(rollout)
    assert len(from_sessions) == len(from_file) == 1
    assert from_sessions[0].id == from_file[0].id


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        CodexParser().parse(tmp_path / "nope")


# --- skips -------------------------------------------------------------------


def test_skips_claude_code_originator(codex_root):
    """Codex runs spawned by Claude Code's rescue plugin duplicate work that is
    already narrated in the Claude Code transcript."""
    _write_rollout(codex_root, _user("keep"), _agent("yo"), session_id=SID)
    _write_rollout(
        codex_root,
        _user("drop"),
        _agent("yo"),
        session_id=SID2,
        originator="Claude Code",
    )
    convs = CodexParser().parse(codex_root)
    assert [c.id for c in convs] == [SID]


def test_skips_sessions_with_no_assistant_reply(codex_root):
    """The codex plugin emits 'Reply with exactly: OK' health-check pings that
    never get answered; they would otherwise become content-free notes."""
    _write_rollout(codex_root, _user("Reply with exactly: OK"), session_id=SID)
    _write_rollout(codex_root, _user("real"), _agent("answer"), session_id=SID2)
    convs = CodexParser().parse(codex_root)
    assert [c.id for c in convs] == [SID2]


def test_skips_file_with_no_messages(codex_root):
    _write_rollout(codex_root, *_noise())
    assert CodexParser().parse(codex_root) == []


# --- message extraction ------------------------------------------------------


def test_uses_event_msg_stream_only(codex_root):
    """response_item mirrors every message and adds injected context; using both
    streams would double every turn."""
    _write_rollout(codex_root, _user("hello"), _agent("world"), *_noise())
    conv = CodexParser().parse(codex_root)[0]
    body = "\n".join(m.content for m in conv.messages)
    assert body.count("hello") == 1
    assert "DUPLICATE" not in body
    assert "environment_context" not in body
    assert "encrypted_content" not in body and "gAAAA" not in body
    assert "AGENTS SECRET" not in body


def test_roles_and_source(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    conv = CodexParser().parse(codex_root)[0]
    assert [m.role for m in conv.messages] == ["human", "assistant"]
    assert conv.source == "codex"


def test_base_instructions_never_leak(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    conv = CodexParser().parse(codex_root)[0]
    blob = conv.title + "".join(m.content for m in conv.messages)
    assert "XXXXXXXXXX" not in blob


def test_turn_grouping(codex_root):
    """Codex emits far more tool calls than prose, so each turn collapses into
    one assistant message rather than one per agent_message."""
    _write_rollout(
        codex_root,
        _user("first"),
        _agent("thinking"),
        _fcall("c1", "exec_command", {"cmd": "ls"}),
        _fout("c1", "file.txt"),
        _agent("done"),
        _user("second"),
        _agent("ok"),
    )
    conv = CodexParser().parse(codex_root)[0]
    assert [m.role for m in conv.messages] == [
        "human",
        "assistant",
        "human",
        "assistant",
    ]
    assert "thinking" in conv.messages[1].content
    assert "done" in conv.messages[1].content


def test_malformed_line_tolerated(codex_root):
    path = _write_rollout(codex_root, _user("hi"), _agent("yo"))
    path.write_text(
        path.read_text(encoding="utf-8").replace(
            _agent("yo"), "{not json at all\n" + _agent("yo")
        ),
        encoding="utf-8",
    )
    conv = CodexParser().parse(codex_root)[0]
    assert "yo" in conv.messages[1].content


# --- tools -------------------------------------------------------------------


def test_function_call_rendered_with_input_and_output(codex_root):
    _write_rollout(
        codex_root,
        _user("go"),
        _fcall("c1", "exec_command", {"cmd": "pwd"}),
        _fout("c1", "/tmp/proj"),
        _agent("done"),
    )
    content = CodexParser().parse(codex_root)[0].messages[1].content
    assert "**[Tool: exec_command]**" in content
    assert "```json" in content
    assert "pwd" in content
    assert "/tmp/proj" in content


def test_tool_output_list_shape_is_flattened(codex_root):
    """custom_tool_call_output.output is a list in 17 real records; slicing a
    list would write "[{'type': ...}]" into the note."""
    _write_rollout(
        codex_root,
        _user("go"),
        _fcall("c1", "exec", {"a": 1}),
        _fout("c1", [{"type": "input_text", "text": "flattened output"}]),
        _agent("done"),
    )
    content = CodexParser().parse(codex_root)[0].messages[1].content
    assert "flattened output" in content
    assert "input_text" not in content


def test_tool_output_truncated(codex_root):
    _write_rollout(
        codex_root,
        _user("go"),
        _fcall("c1", "exec_command", {"cmd": "cat big"}),
        _fout("c1", "A" * 5000),
        _agent("done"),
    )
    content = CodexParser().parse(codex_root)[0].messages[1].content
    assert "A" * 500 in content
    assert "A" * 900 not in content
    assert "..." in content


def test_fences_are_escaped(codex_root):
    """An unescaped ``` in tool output shreds the rest of the Obsidian note."""
    _write_rollout(
        codex_root,
        _user("go"),
        _ctc("c1", "apply_patch", "*** Begin Patch\n```python\nx=1\n```\n"),
        _fout("c1", "ok ``` done"),
        _agent("done"),
    )
    content = CodexParser().parse(codex_root)[0].messages[1].content
    assert "~~~" in content
    assert content.count("```") % 2 == 0


def test_dangling_tool_call_without_output(codex_root):
    _write_rollout(
        codex_root,
        _user("go"),
        _fcall("c1", "exec_command", {"cmd": "ls"}),
        _agent("done"),
    )
    content = CodexParser().parse(codex_root)[0].messages[1].content
    assert "**[Tool: exec_command]**" in content


# --- title, tags, timestamps -------------------------------------------------


def test_title_is_first_line_of_first_user_message_only(codex_root):
    _write_rollout(
        codex_root,
        _user("Fix the bug\nMore detail here\nand even more"),
        _agent("ok"),
    )
    conv = CodexParser().parse(codex_root)[0]
    assert conv.title == "[myproj] Fix the bug"
    assert "More detail" not in conv.title


def test_title_skips_leading_blank_lines(codex_root):
    _write_rollout(codex_root, _user("\n\n  Real first line\nrest"), _agent("ok"))
    assert CodexParser().parse(codex_root)[0].title == "[myproj] Real first line"


def test_title_truncated(codex_root):
    _write_rollout(codex_root, _user("z" * 200), _agent("ok"))
    title = CodexParser().parse(codex_root)[0].title
    assert title.endswith("...")
    assert len(title) < 100


def test_no_project_prefix_for_home_dir(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"), cwd=str(Path.home()))
    conv = CodexParser().parse(codex_root)[0]
    assert conv.title == "hi"
    assert not any(t.startswith("project:") for t in conv.tags)


def test_tags(codex_root):
    _write_rollout(codex_root, _user("fix the python test"), _agent("ok"))
    tags = CodexParser().parse(codex_root)[0].tags
    assert "codex-session" in tags
    assert "project:myproj" in tags
    assert len(tags) <= 6


def test_timestamps_are_utc(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo", ts="2026-07-29T19:00:00.000Z"))
    conv = CodexParser().parse(codex_root)[0]
    assert conv.created_at.tzinfo is not None
    assert conv.created_at.utcoffset() == timezone.utc.utcoffset(None)
    assert conv.created_at.hour == 18
    assert conv.updated_at.hour == 19


def test_id_is_session_id_and_hash_is_stable(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    a = CodexParser().parse(codex_root)[0]
    b = CodexParser().parse(codex_root)[0]
    assert a.id == SID
    assert a.content_hash() == b.content_hash()


def test_results_sorted_by_created_at(codex_root):
    _write_rollout(
        codex_root,
        _user("b"),
        _agent("x"),
        session_id=SID2,
        ts="2026-07-29T20:00:00.000Z",
    )
    _write_rollout(
        codex_root,
        _user("a"),
        _agent("x"),
        session_id=SID,
        ts="2026-07-29T18:00:00.000Z",
    )
    assert [c.id for c in CodexParser().parse(codex_root)] == [SID, SID2]


# --- end to end --------------------------------------------------------------


def test_renders_with_codex_labels(codex_root):
    _write_rollout(codex_root, _user("hi"), _agent("yo"))
    md = MarkdownGenerator().generate(CodexParser().parse(codex_root)[0])
    assert "## 👤 You" in md
    assert "## 🤖 Codex" in md
    assert "🤖 Claude" not in md
    assert "codex-session" in md
