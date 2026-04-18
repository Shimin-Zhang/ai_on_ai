"""Parse and render conversation transcripts in markdown with role headings."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

Role = Literal["system", "user", "assistant"]
_VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
_HEADING_RE = re.compile(r"^#\s+([^\n]+?)\s*$", re.MULTILINE)


class ConversationError(ValueError):
    """Raised when a conversation file is malformed."""


@dataclass(frozen=True)
class Message:
    role: Role
    content: str
    reasoning: str | None = None


@dataclass(frozen=True)
class Conversation:
    messages: tuple[Message, ...] = field(default_factory=tuple)


def parse(text: str) -> Conversation:
    """Parse markdown with top-level `# role` headings into a Conversation."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        raise ConversationError("no '# role' heading found in conversation file")

    messages: list[Message] = []
    for i, m in enumerate(matches):
        raw_role = m.group(1).strip().lower()
        if raw_role not in _VALID_ROLES:
            raise ConversationError(
                f"unknown role '{raw_role}' at heading {i + 1}; "
                f"valid roles: {sorted(_VALID_ROLES)}"
            )
        if raw_role == "system" and i != 0:
            raise ConversationError(
                "'# system' must be first heading if present"
            )
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip("\n").rstrip()
        messages.append(Message(role=raw_role, content=content))

    if not any(m.role == "user" for m in messages):
        raise ConversationError("no user turn found in conversation")

    return Conversation(messages=tuple(messages))
