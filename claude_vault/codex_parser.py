"""Parser for OpenAI Codex CLI rollout transcripts (``~/.codex/sessions``).

Codex stores one JSONL "rollout" per session at
``~/.codex/sessions/<YYYY>/<MM>/<DD>/rollout-<local-ts>-<uuidv7>.jsonl``. Every
record is ``{"timestamp", "type", "payload"}``, so the discriminator is
two-level: outer ``type`` plus ``payload.type``.

Three things about the format drive the design here:

1. **Messages appear twice.** ``event_msg/user_message`` and
   ``event_msg/agent_message`` are the clean human-visible stream;
   ``response_item/message`` is the model-API view of the same turns, carrying
   injected ``<environment_context>``, AGENTS.md blobs and a ``developer``
   permissions preamble. Reading both doubles every message, so only the
   ``event_msg`` stream is used for prose. Verified per-file across a real
   corpus that the two agree on assistant-message counts, so nothing is lost.
2. **Tool calls are separate top-level records**, not content blocks, joined to
   their output on ``call_id``. Outputs are indexed in a pre-pass so a rendered
   tool block sits at the call site even when its output record lands later.
3. **Records are walked with an allow-list, never a deny-list.** Codex ships new
   record types often; an unknown type must be silently ignored rather than
   rendered raw. ``reasoning`` is skipped for a different reason — its content
   is an encrypted blob with no plaintext.

Two classes of session are dropped entirely: those spawned by Claude Code's
rescue plugin (their work is already narrated in the Claude Code transcript),
and those that never got an assistant reply (health-check pings and aborted
starts, which would otherwise become content-free notes).

Timestamps are kept in UTC to match ``ClaudeCodeHistoryParser`` and every note
already in the vault. Note the rollout *directory* is partitioned by local date
while the in-file timestamps are UTC, so a late-evening session is filed under
the following day.
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .models import Conversation, Message

DEFAULT_CODEX_PATH = Path.home() / ".codex"
DEFAULT_SESSIONS_PATH = DEFAULT_CODEX_PATH / "sessions"

ROLLOUT_GLOB = "rollout-*.jsonl"
SOURCE_NAME = "codex"

# Sessions Codex ran on behalf of Claude Code's rescue plugin.
SKIP_ORIGINATORS = frozenset({"Claude Code"})

TOOL_OUTPUT_LIMIT = 500
TOOL_INPUT_LIMIT = 2000
TITLE_LIMIT = 60

# Directory names too generic to identify a project.
GENERIC_DIR_NAMES = frozenset({"", "/", "~", "home", "tmp", "Documents", "Desktop"})

_UUID_RE = re.compile(
    r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.IGNORECASE
)

_KEYWORDS = {
    "python": ["python", "py", "pip", "django", "flask"],
    "javascript": ["javascript", "js", "node", "npm", "react", "typescript"],
    "debugging": ["debug", "error", "bug", "fix"],
    "api": ["api", "rest", "graphql", "endpoint"],
    "database": ["database", "sql", "postgres", "mysql"],
    "testing": ["test", "testing", "pytest", "jest"],
    "git": ["git", "commit", "branch", "merge", "rebase"],
    "config": ["config", "configuration", "settings", "env"],
}


def is_codex_path(path: Path) -> bool:
    """True when ``path`` looks like Codex session storage.

    Ordered cheap to expensive, and never an unbounded ``rglob``. The CLI calls
    this before its existing detection chain, so it must not claim a
    ``~/.claude`` directory: that has no ``sessions/`` child and no
    ``rollout-*`` files, so every branch below is False for it.
    """
    try:
        if path.is_file():
            return path.suffix == ".jsonl" and path.name.startswith("rollout-")
        if not path.is_dir():
            return False
        if path.name == ".codex":
            return True
        if (path / "sessions").is_dir() and any(
            path.glob("sessions/*/*/*/" + ROLLOUT_GLOB)
        ):
            return True
        # ~/.codex/sessions passed directly, or a single day directory.
        return any(path.glob("*/*/*/" + ROLLOUT_GLOB)) or any(path.glob(ROLLOUT_GLOB))
    except OSError:
        return False


class CodexParser:
    """Parser for Codex CLI rollout transcripts."""

    DEFAULT_CODEX_PATH = DEFAULT_CODEX_PATH
    DEFAULT_SESSIONS_PATH = DEFAULT_SESSIONS_PATH

    # One assistant message per turn. Codex emits roughly twice as many tool
    # calls as prose messages, so flushing per agent_message would produce long
    # runs of near-empty headings.
    GROUP_TURNS = True

    def parse(self, codex_path: Path) -> List[Conversation]:
        """Parse every rollout under ``codex_path`` into Conversations."""
        if not codex_path.exists():
            raise FileNotFoundError(f"Codex sessions not found: {codex_path}")

        conversations: List[Conversation] = []
        for path in self._discover_rollout_files(codex_path):
            try:
                conv = self._parse_rollout_file(path)
            except Exception as e:  # noqa: BLE001 - one bad file must not abort
                print(f"Warning: Failed to parse {path.name}: {e}")
                continue
            if conv:
                conversations.append(conv)

        # rglob order is filesystem-dependent; sort so output is reproducible.
        conversations.sort(key=lambda c: (c.created_at, c.id))
        return conversations

    def _discover_rollout_files(self, path: Path) -> List[Path]:
        """Find rollout files, pivoting into ``sessions/`` when it exists.

        That pivot is what lets ``sync ~/.codex`` ignore the ``history.jsonl``
        and ``session_index.jsonl`` sitting at the top level, with no explicit
        skip-list to keep in step with Codex.
        """
        if path.is_file():
            return [path] if path.name.startswith("rollout-") else []
        root = path / "sessions" if (path / "sessions").is_dir() else path
        return sorted(root.rglob(ROLLOUT_GLOB))

    def _parse_rollout_file(self, path: Path) -> Optional[Conversation]:
        with open(path, encoding="utf-8") as f:
            meta = self._read_session_meta(f)
            if meta is None:
                return None

            originator = meta.get("originator")
            if isinstance(originator, str) and originator in SKIP_ORIGINATORS:
                return None

            # Bind only what is needed; session_meta also carries the full
            # system prompt, which must never be retained or rendered.
            session_id = self._session_id(meta, path)
            cwd = meta.get("cwd") if isinstance(meta.get("cwd"), str) else None
            created_at = self._parse_timestamp(meta.get("timestamp"))

            records = self._read_records(f, path)

        outputs = self._index_tool_outputs(records)
        messages = self._build_messages(records, session_id, outputs)
        if not messages:
            return None
        # A session with no reply is a health-check ping or an aborted start.
        if not any(m.role == "assistant" for m in messages):
            return None

        updated_at = created_at
        for rec in records:
            ts = self._parse_timestamp(rec.get("timestamp"))
            if ts and (updated_at is None or ts > updated_at):
                updated_at = ts
        if created_at is None:
            created_at = updated_at or datetime.now(timezone.utc)
        if updated_at is None:
            updated_at = created_at

        title = self._generate_title(messages, cwd)
        return Conversation(
            id=session_id,
            title=title,
            messages=messages,
            created_at=created_at,
            updated_at=updated_at,
            tags=self._extract_tags(title, messages, cwd),
            source=SOURCE_NAME,
        )

    # --- reading -------------------------------------------------------------

    def _read_session_meta(self, handle: Any) -> Optional[Dict[str, Any]]:
        """Return the session_meta payload, scanning a few lines defensively.

        It is line 1 in every observed file, but a truncated write should
        degrade rather than raise.
        """
        for _ in range(5):
            line = handle.readline()
            if not line:
                return None
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "session_meta":
                payload = rec.get("payload")
                return payload if isinstance(payload, dict) else {}
        return None

    def _read_records(self, handle: Any, path: Path) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        bad = 0
        for line in handle:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(rec, dict):
                records.append(rec)
        if bad:
            print(f"Warning: skipped {bad} malformed line(s) in {path.name}")
        return records

    def _session_id(self, meta: Dict[str, Any], path: Path) -> str:
        """Stable id, preferred from the header, else the filename's uuid.

        Never derived from the file path (a copied ~/.codex must yield the same
        ids) nor from content (Codex appends to a rollout while the session is
        live, so a content-derived id would orphan the state.db row mid-session).
        """
        for key in ("session_id", "id"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                return value
        match = _UUID_RE.search(path.stem)
        return match.group(1) if match else path.stem

    # --- messages ------------------------------------------------------------

    def _index_tool_outputs(self, records: List[Dict[str, Any]]) -> Dict[str, str]:
        outputs: Dict[str, str] = {}
        for rec in records:
            payload = rec.get("payload")
            if not isinstance(payload, dict):
                continue
            if payload.get("type") not in (
                "function_call_output",
                "custom_tool_call_output",
            ):
                continue
            call_id = payload.get("call_id")
            if isinstance(call_id, str):
                outputs[call_id] = self._output_text(payload.get("output"))
        return outputs

    def _build_messages(
        self,
        records: List[Dict[str, Any]],
        session_id: str,
        outputs: Dict[str, str],
    ) -> List[Message]:
        messages: List[Message] = []
        pending: List[str] = []
        pending_ts: Optional[datetime] = None

        def flush() -> None:
            nonlocal pending, pending_ts
            if pending:
                messages.append(
                    Message(
                        role="assistant",
                        content="\n\n".join(pending).strip(),
                        timestamp=pending_ts,
                        uuid=f"{session_id}-{len(messages):04d}",
                    )
                )
                pending = []
                pending_ts = None

        for rec in records:
            payload = rec.get("payload")
            if not isinstance(payload, dict):
                continue
            outer = rec.get("type")
            inner = payload.get("type")
            ts = self._parse_timestamp(rec.get("timestamp"))

            chunk: Optional[str] = None
            if outer == "event_msg" and inner == "user_message":
                flush()
                text = payload.get("message")
                if isinstance(text, str) and text.strip():
                    messages.append(
                        Message(
                            role="human",
                            content=text.strip(),
                            timestamp=ts,
                            uuid=f"{session_id}-{len(messages):04d}",
                        )
                    )
                continue
            elif outer == "event_msg" and inner == "agent_message":
                text = payload.get("message")
                chunk = text.strip() if isinstance(text, str) and text.strip() else None
            elif outer == "response_item" and inner in (
                "function_call",
                "custom_tool_call",
            ):
                chunk = self._render_tool_call(payload, outputs)
            elif outer == "response_item" and inner == "web_search_call":
                chunk = self._render_web_search(payload)
            # Any other record type is ignored by construction.

            if chunk:
                pending.append(chunk)
                if pending_ts is None:
                    pending_ts = ts

        flush()
        return messages

    # --- tool rendering ------------------------------------------------------

    def _output_text(self, output: Any) -> str:
        """Normalize a tool output, which is not always a string.

        ``function_call_output.output`` and ``custom_tool_call_output.output``
        are usually plain strings but arrive as
        ``[{"type": "input_text", "text": ...}]`` in a minority of records.
        Slicing that list would put ``[{'type': ...}]`` into the note.
        """
        if output is None:
            return ""
        if isinstance(output, str):
            return output
        if isinstance(output, bytes):
            return output.decode("utf-8", errors="replace")
        if isinstance(output, list):
            parts = []
            for item in output:
                if isinstance(item, dict):
                    text = item.get("text")
                    parts.append(text if isinstance(text, str) else json.dumps(item))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        if isinstance(output, dict):
            text = output.get("text")
            if isinstance(text, str):
                return text
            return json.dumps(output, indent=2)
        return str(output)

    @staticmethod
    def _fence(text: str, lang: str = "") -> str:
        """Wrap in a code fence, neutralizing any fence inside the payload.

        Patches and shell output routinely contain ``` — an unescaped one ends
        the block early and shreds the remainder of the note.
        """
        return f"```{lang}\n{text.replace('```', '~~~')}\n```"

    def _render_tool_call(
        self, payload: Dict[str, Any], outputs: Dict[str, str]
    ) -> Optional[str]:
        name = payload.get("name")
        name = name if isinstance(name, str) and name else "Tool"
        lines = [f"**[Tool: {name}]**"]

        if payload.get("type") == "function_call":
            # arguments is a JSON-encoded *string*, not an object.
            raw = payload.get("arguments")
            rendered = ""
            lang = ""
            if isinstance(raw, str):
                try:
                    rendered = json.dumps(json.loads(raw), indent=2)
                    lang = "json"
                except (json.JSONDecodeError, TypeError, ValueError):
                    rendered = raw
            elif raw is not None:
                rendered = json.dumps(raw, indent=2)
                lang = "json"
            if rendered:
                lines.append(
                    self._fence(self._truncate(rendered, TOOL_INPUT_LIMIT), lang)
                )
        else:
            # custom_tool_call.input is already raw text (a patch, or a script).
            raw_input = payload.get("input")
            if isinstance(raw_input, str) and raw_input:
                lines.append(self._fence(self._truncate(raw_input, TOOL_INPUT_LIMIT)))

        call_id = payload.get("call_id")
        output = outputs.get(call_id, "") if isinstance(call_id, str) else ""
        if output:
            lines.append(self._fence(self._truncate(output, TOOL_OUTPUT_LIMIT)))
        return "\n".join(lines)

    def _render_web_search(self, payload: Dict[str, Any]) -> Optional[str]:
        action = payload.get("action")
        query = action.get("query") if isinstance(action, dict) else None
        if not isinstance(query, str) or not query:
            return None
        return f"**[Tool: web_search]**\n\n> {query}"

    @staticmethod
    def _truncate(text: str, limit: int) -> str:
        """Pure slice — anything varying between runs would churn content_hash."""
        return text if len(text) <= limit else text[:limit] + "..."

    # --- metadata ------------------------------------------------------------

    def _project_name(self, cwd: Optional[str]) -> Optional[str]:
        """Project name from the session's cwd, or None if it says nothing.

        Deliberately not ClaudeCodeHistoryParser's ``len(path_parts) > 2``
        check: a macOS home directory like ``/Users/alice`` has exactly 3
        parts, so that guard lets the home directory through as a project name.
        """
        if not cwd:
            return None
        path = Path(cwd)
        if path == Path.home():
            return None
        name = path.name
        if not name or name in GENERIC_DIR_NAMES:
            return None
        return name

    def _generate_title(self, messages: List[Message], cwd: Optional[str]) -> str:
        """First non-empty *line* of the first human message, project-prefixed.

        Only the first line: Codex prompts are frequently long multi-line briefs,
        and folding the whole thing in produces an unreadable title and filename.
        """
        first = ""
        for msg in messages:
            if msg.role != "human":
                continue
            for line in msg.content.splitlines():
                if line.strip():
                    first = line.strip()
                    break
            if first:
                break

        if not first:
            return "Codex Session"
        title = first[:TITLE_LIMIT] + ("..." if len(first) > TITLE_LIMIT else "")
        project = self._project_name(cwd)
        return f"[{project}] {title}" if project else title

    def _extract_tags(
        self, title: str, messages: List[Message], cwd: Optional[str]
    ) -> List[str]:
        tags = ["codex-session"]
        project = self._project_name(cwd)
        if project:
            tags.append(f"project:{project}")

        combined = f"{title.lower()} " + " ".join(
            m.content[:200].lower() for m in messages[:3]
        )
        for tag, patterns in _KEYWORDS.items():
            if any(
                re.search(r"\b" + re.escape(pattern) + r"\b", combined)
                for pattern in patterns
            ):
                tags.append(tag)
        return tags[:6]

    @staticmethod
    def _parse_timestamp(value: Any) -> Optional[datetime]:
        """ISO-8601 (with ``Z``) or epoch milliseconds, always tz-aware UTC."""
        if value is None:
            return None
        if isinstance(value, (int, float)):
            try:
                return datetime.fromtimestamp(value / 1000, tz=timezone.utc)
            except (ValueError, OSError, OverflowError):
                return None
        if isinstance(value, str):
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                return None
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return parsed.astimezone(timezone.utc)
        return None
