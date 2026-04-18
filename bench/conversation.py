"""Parse and render conversation transcripts in markdown with role headings."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

Role = Literal["system", "user", "assistant"]
_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
_HEADING_RE = re.compile(r"^#\s+([^\n]+?)\s*$")


class ConversationError(ValueError):
    """Raised when a conversation file is malformed."""


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    reasoning: str | None = None


@dataclass(frozen=True)
class Conversation:
    messages: tuple[Message, ...] = ()


def parse(text: str) -> Conversation:
    """Parse markdown with top-level `# role` headings into a Conversation."""
    # Normalize line endings (handles CRLF and lone CR)
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    lines = text.split("\n")
    in_fence = False

    # Collect (role, [lines]) sections
    sections: list[tuple[str, list[str]]] = []

    for line in lines:
        # Track code fence state
        if line.startswith("```"):
            in_fence = not in_fence
            # This fence line belongs to the current section content
            if sections:
                sections[-1][1].append(line)
            continue

        if not in_fence:
            m = _HEADING_RE.match(line)
            if m:
                raw_role = m.group(1).strip().lower()
                sections.append((raw_role, []))
                continue

        # Regular content line (or a line inside a fence)
        if sections:
            sections[-1][1].append(line)
        # Lines before any heading are ignored (or we could error — keep existing behaviour)

    if not sections:
        raise ConversationError("no '# role' heading found in conversation file")

    messages: list[Message] = []
    for i, (raw_role, content_lines) in enumerate(sections):
        if raw_role not in _VALID_ROLES:
            raise ConversationError(
                f"unknown role '{raw_role}' at heading {i + 1}; "
                f"valid roles: {sorted(_VALID_ROLES)}"
            )
        if raw_role == "system" and i != 0:
            raise ConversationError(
                "'# system' must be first heading if present"
            )
        # Reconstruct content: join lines, then strip leading/trailing blank lines
        content = "\n".join(content_lines).strip("\n").rstrip()
        messages.append(Message(role=raw_role, content=content))

    if not any(m.role == "user" for m in messages):
        raise ConversationError("no user turn found in conversation")

    return Conversation(messages=tuple(messages))


def render(conv: Conversation) -> str:
    """Render a Conversation back to markdown. Round-trippable with parse()."""
    parts: list[str] = []
    for msg in conv.messages:
        if msg.role == "assistant" and msg.reasoning:
            parts.append(f"# assistant (reasoning)\n{msg.reasoning}\n")
        parts.append(f"# {msg.role}\n{msg.content}\n")
    return "\n".join(parts).rstrip() + "\n"


def render_with_error(conv: Conversation, error: str) -> str:
    """Render conversation with a trailing `# error` block."""
    body = render(conv).rstrip()
    return f"{body}\n\n# error\n{error}\n"
