# OpenRouter Model Comparison Bench Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Python CLI (`bench`) that replays a scripted multi-turn conversation against multiple LLMs via OpenRouter, saving each model's transcript (`.md`) and metadata (`.json`) side-by-side for comparison.

**Architecture:** Stdlib-heavy Python 3.11+ package with six focused modules — `conversation` (pure parse/render), `config` (CLI+TOML resolution), `client` (single-model async call), `runner` (semaphore-bounded parallelism), `output` (file writes), `cli` (argparse wiring). OpenAI SDK targets OpenRouter's base URL for the unified API. Async throughout with `asyncio` + `httpx` (transitive via `openai`).

**Tech Stack:** Python 3.11+, `openai` SDK, `httpx`, stdlib `tomllib` / `argparse` / `asyncio`, `pytest` + `pytest-asyncio` + `respx` for tests, `uv` for env/deps.

**Spec:** `docs/superpowers/specs/2026-04-17-openrouter-bench-design.md`

---

## Task 1: Project scaffold

**Files:**
- Create: `/home/shimin/projects/AIonAI/.gitignore`
- Create: `/home/shimin/projects/AIonAI/pyproject.toml`
- Create: `/home/shimin/projects/AIonAI/bench/__init__.py`
- Create: `/home/shimin/projects/AIonAI/bench/__main__.py`
- Create: `/home/shimin/projects/AIonAI/tests/__init__.py`
- Create: `/home/shimin/projects/AIonAI/tests/conftest.py`

- [ ] **Step 1: Initialize git repository**

```bash
cd /home/shimin/projects/AIonAI
git init
git config user.email "shiminlearnsthings@gmail.com"
git config user.name "Shimin Zhang"
```

- [ ] **Step 2: Create `.gitignore`**

```
# Python
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.ruff_cache/
.mypy_cache/
*.egg-info/
dist/
build/

# Virtual env
.venv/
.python-version

# Run outputs
runs/

# Editor
.vscode/
.idea/
*.swp

# OS
.DS_Store
```

- [ ] **Step 3: Create `pyproject.toml`**

```toml
[project]
name = "bench"
version = "0.1.0"
description = "OpenRouter multi-model conversation benchmarking tool"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.54.0",
    "httpx>=0.27.0",
]

[project.scripts]
bench = "bench.cli:main"

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.24",
    "respx>=0.21",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["bench"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 4: Create empty `bench/__init__.py`**

```python
"""OpenRouter model comparison benchmarking tool."""
__version__ = "0.1.0"
```

- [ ] **Step 5: Create `bench/__main__.py`**

```python
from bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Create empty `tests/__init__.py`**

```python
```

- [ ] **Step 7: Create `tests/conftest.py` with fixture path helper**

```python
from pathlib import Path

import pytest


@pytest.fixture
def fixtures_dir() -> Path:
    return Path(__file__).parent / "fixtures"
```

- [ ] **Step 8: Install dev deps with uv**

Run: `cd /home/shimin/projects/AIonAI && uv venv && uv pip install -e ".[dev]"`
Expected: venv created at `.venv/`, packages installed cleanly.

- [ ] **Step 9: Verify pytest runs**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest`
Expected: `no tests ran in X.XXs` — pytest is wired up, no tests yet.

- [ ] **Step 10: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add .gitignore pyproject.toml bench/ tests/ docs/
git commit -m "feat: project scaffold with uv, pytest, and package skeleton"
```

---

## Task 2: Conversation parser

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/conversation.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_conversation.py`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/simple.md`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/with-system.md`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/with-priming.md`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/malformed-unknown-role.md`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/malformed-no-user.md`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/conversations/malformed-system-not-first.md`

- [ ] **Step 1: Create fixture `simple.md`**

```markdown
# user
Explain quicksort in plain English.

# user
Now rewrite it in Rust.
```

- [ ] **Step 2: Create fixture `with-system.md`**

```markdown
# system
You are a helpful assistant. Be concise.

# user
What is 2+2?
```

- [ ] **Step 3: Create fixture `with-priming.md`**

```markdown
# system
You translate English to French.

# user
Hello.

# assistant
Bonjour.

# user
Goodbye.
```

- [ ] **Step 4: Create fixture `malformed-unknown-role.md`**

```markdown
# user
Hi.

# narrator
This is not a valid role.
```

- [ ] **Step 5: Create fixture `malformed-no-user.md`**

```markdown
# system
You are helpful.
```

- [ ] **Step 6: Create fixture `malformed-system-not-first.md`**

```markdown
# user
Hi.

# system
You are helpful.
```

- [ ] **Step 7: Write failing test `test_parse_simple`**

Add to `tests/test_conversation.py`:

```python
from pathlib import Path

import pytest

from bench.conversation import Conversation, Message, parse, ConversationError


def test_parse_simple(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "simple.md").read_text())
    assert conv.messages == (
        Message(role="user", content="Explain quicksort in plain English."),
        Message(role="user", content="Now rewrite it in Rust."),
    )


def test_parse_with_system(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "with-system.md").read_text())
    assert conv.messages == (
        Message(role="system", content="You are a helpful assistant. Be concise."),
        Message(role="user", content="What is 2+2?"),
    )


def test_parse_with_priming(fixtures_dir: Path):
    conv = parse((fixtures_dir / "conversations" / "with-priming.md").read_text())
    assert conv.messages == (
        Message(role="system", content="You translate English to French."),
        Message(role="user", content="Hello."),
        Message(role="assistant", content="Bonjour."),
        Message(role="user", content="Goodbye."),
    )


def test_parse_preserves_code_fences(fixtures_dir: Path):
    text = "# user\nRun `git status` and show output.\n\n```bash\ngit status\n```\n"
    conv = parse(text)
    assert len(conv.messages) == 1
    assert "```bash\ngit status\n```" in conv.messages[0].content


def test_parse_preserves_nested_headings():
    text = "# user\nConsider these options:\n\n## Option A\nFoo.\n\n## Option B\nBar.\n"
    conv = parse(text)
    assert len(conv.messages) == 1
    assert "## Option A" in conv.messages[0].content
    assert "## Option B" in conv.messages[0].content


def test_parse_role_case_insensitive():
    conv = parse("# USER\nHi.\n\n# Assistant\nHello.\n")
    assert conv.messages[0].role == "user"
    assert conv.messages[1].role == "assistant"


def test_parse_rejects_unknown_role(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-unknown-role.md").read_text()
    with pytest.raises(ConversationError, match="unknown role 'narrator'"):
        parse(text)


def test_parse_rejects_no_user(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-no-user.md").read_text()
    with pytest.raises(ConversationError, match="no user turn"):
        parse(text)


def test_parse_rejects_system_not_first(fixtures_dir: Path):
    text = (fixtures_dir / "conversations" / "malformed-system-not-first.md").read_text()
    with pytest.raises(ConversationError, match="system.*must be first"):
        parse(text)


def test_parse_rejects_empty():
    with pytest.raises(ConversationError, match="no.*heading"):
        parse("")


def test_parse_rejects_no_headings():
    with pytest.raises(ConversationError, match="no.*heading"):
        parse("just some text with no headings at all")
```

- [ ] **Step 8: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_conversation.py -v`
Expected: `ModuleNotFoundError: No module named 'bench.conversation'` or ImportError for `parse`, `Conversation`, `Message`, `ConversationError`.

- [ ] **Step 9: Implement `bench/conversation.py` parser**

```python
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
        # allow `# assistant (reasoning)` as a reasoning block attached to next assistant
        # but for parse() we treat it as an unknown role on input; reasoning is output-only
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
```

- [ ] **Step 10: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_conversation.py -v`
Expected: all 11 tests PASS.

- [ ] **Step 11: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/conversation.py tests/test_conversation.py tests/fixtures/
git commit -m "feat(conversation): parse markdown transcripts with role headings"
```

---

## Task 3: Conversation renderer

**Files:**
- Modify: `/home/shimin/projects/AIonAI/bench/conversation.py`
- Modify: `/home/shimin/projects/AIonAI/tests/test_conversation.py`

- [ ] **Step 1: Write failing tests for `render` and round-trip**

Append to `tests/test_conversation.py`:

```python
from bench.conversation import render


def test_render_round_trip_simple(fixtures_dir: Path):
    original = (fixtures_dir / "conversations" / "simple.md").read_text()
    conv = parse(original)
    rendered = render(conv)
    reparsed = parse(rendered)
    assert reparsed.messages == conv.messages


def test_render_round_trip_with_priming(fixtures_dir: Path):
    original = (fixtures_dir / "conversations" / "with-priming.md").read_text()
    conv = parse(original)
    rendered = render(conv)
    reparsed = parse(rendered)
    assert reparsed.messages == conv.messages


def test_render_includes_reasoning_block():
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello!", reasoning="user greeted me"),
    ))
    rendered = render(conv)
    assert "# assistant (reasoning)" in rendered
    assert "user greeted me" in rendered
    # reasoning appears BEFORE assistant content
    assert rendered.index("# assistant (reasoning)") < rendered.index("# assistant\n")


def test_render_skips_reasoning_block_when_none():
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
        Message(role="assistant", content="Hello!"),
    ))
    rendered = render(conv)
    assert "reasoning" not in rendered


def test_render_with_error_block():
    from bench.conversation import render_with_error
    conv = Conversation(messages=(
        Message(role="user", content="Hi"),
    ))
    rendered = render_with_error(conv, "Retries exhausted after 3 attempts: Timeout")
    assert rendered.rstrip().endswith("Retries exhausted after 3 attempts: Timeout")
    assert "# error" in rendered
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_conversation.py::test_render_round_trip_simple -v`
Expected: `ImportError: cannot import name 'render'` or similar.

- [ ] **Step 3: Implement `render` and `render_with_error` in `bench/conversation.py`**

Append to `bench/conversation.py`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_conversation.py -v`
Expected: all tests PASS (15+ total now).

- [ ] **Step 5: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/conversation.py tests/test_conversation.py
git commit -m "feat(conversation): render with reasoning and error blocks"
```

---

## Task 4: Config resolution

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/config.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_config.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_config.py`:

```python
from pathlib import Path

import pytest

from bench.config import (
    ConfigError,
    ModelConfig,
    RunConfig,
    resolve_config,
)


def _write(tmp_path: Path, name: str, content: str) -> Path:
    p = tmp_path / name
    p.write_text(content)
    return p


def test_cli_models_override_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["a/b"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=["x/y", "z/w"],
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    assert [m.id for m in cfg.models] == ["x/y", "z/w"]


def test_falls_back_to_project_config_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["a/b", "c/d"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    assert [m.id for m in cfg.models] == ["a/b", "c/d"]


def test_project_config_overrides_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    user_toml = _write(tmp_path, "user.toml", 'default_models = ["user/model"]\n')
    project_toml = _write(tmp_path, "bench.toml", 'default_models = ["project/model"]\n')
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=user_toml,
    )
    assert [m.id for m in cfg.models] == ["project/model"]


def test_per_model_overrides_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", """
default_models = ["a/b", "c/d"]

[[models]]
id = "a/b"
reasoning_effort = "high"
temperature = 0.2
""".strip())
    conv = _write(tmp_path, "c.md", "# user\nHi")
    cfg = resolve_config(
        conversation_path=conv,
        cli_models=None,
        out_dir=tmp_path / "runs",
        temperature=0.0,
        max_tokens=4096,
        concurrency=5,
        retries=3,
        reasoning_effort="off",
        reasoning_max_tokens=None,
        project_config_path=project_toml,
        user_config_path=None,
    )
    ab = next(m for m in cfg.models if m.id == "a/b")
    cd = next(m for m in cfg.models if m.id == "c/d")
    assert ab.reasoning_effort == "high"
    assert ab.temperature == 0.2
    assert cd.reasoning_effort == "off"
    assert cd.temperature == 0.0


def test_missing_api_key_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        resolve_config(
            conversation_path=conv,
            cli_models=["a/b"],
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_empty_models_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="no models"):
        resolve_config(
            conversation_path=conv,
            cli_models=None,
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=None,
            user_config_path=None,
        )


def test_bad_reasoning_effort_in_override_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    project_toml = _write(tmp_path, "bench.toml", """
default_models = ["a/b"]

[[models]]
id = "a/b"
reasoning_effort = "extreme"
""".strip())
    conv = _write(tmp_path, "c.md", "# user\nHi")
    with pytest.raises(ConfigError, match="reasoning_effort"):
        resolve_config(
            conversation_path=conv,
            cli_models=None,
            out_dir=tmp_path / "runs",
            temperature=0.0,
            max_tokens=4096,
            concurrency=5,
            retries=3,
            reasoning_effort="off",
            reasoning_max_tokens=None,
            project_config_path=project_toml,
            user_config_path=None,
        )
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_config.py -v`
Expected: `ModuleNotFoundError: No module named 'bench.config'`.

- [ ] **Step 3: Implement `bench/config.py`**

```python
"""Resolve runtime config from CLI args, env, and TOML files."""
from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ReasoningEffort = Literal["off", "low", "medium", "high"]
_VALID_EFFORTS = {"off", "low", "medium", "high"}


class ConfigError(ValueError):
    """Raised when configuration is missing or malformed."""


@dataclass(frozen=True)
class ModelConfig:
    id: str
    temperature: float
    max_tokens: int
    reasoning_effort: ReasoningEffort
    reasoning_max_tokens: int | None


@dataclass(frozen=True)
class RunConfig:
    conversation_path: Path
    models: tuple[ModelConfig, ...]
    out_dir: Path
    concurrency: int
    retries: int
    api_key: str
    # Globally-applied defaults (before per-model overrides), retained for run.json
    global_temperature: float
    global_max_tokens: int
    global_reasoning_effort: ReasoningEffort
    global_reasoning_max_tokens: int | None


def _load_toml(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    with path.open("rb") as f:
        return tomllib.load(f)


def _validate_effort(value: str, where: str) -> ReasoningEffort:
    if value not in _VALID_EFFORTS:
        raise ConfigError(
            f"invalid reasoning_effort {value!r} in {where}; "
            f"valid: {sorted(_VALID_EFFORTS)}"
        )
    return value  # type: ignore[return-value]


def resolve_config(
    *,
    conversation_path: Path,
    cli_models: list[str] | None,
    out_dir: Path,
    temperature: float,
    max_tokens: int,
    concurrency: int,
    retries: int,
    reasoning_effort: ReasoningEffort,
    reasoning_max_tokens: int | None,
    project_config_path: Path | None,
    user_config_path: Path | None,
) -> RunConfig:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ConfigError("OPENROUTER_API_KEY environment variable is required")

    user_cfg = _load_toml(user_config_path)
    project_cfg = _load_toml(project_config_path)

    # Precedence for default model list: CLI > project > user
    if cli_models is not None:
        model_ids = list(cli_models)
    elif "default_models" in project_cfg:
        model_ids = list(project_cfg["default_models"])
    elif "default_models" in user_cfg:
        model_ids = list(user_cfg["default_models"])
    else:
        model_ids = []

    if not model_ids:
        raise ConfigError(
            "no models specified: pass --models or set default_models in "
            "./bench.toml or ~/.config/bench/models.toml"
        )

    # Per-model overrides: merge from user then project (project wins)
    overrides: dict[str, dict] = {}
    for entry in user_cfg.get("models", []):
        overrides[entry["id"]] = dict(entry)
    for entry in project_cfg.get("models", []):
        existing = overrides.get(entry["id"], {})
        existing.update(entry)
        overrides[entry["id"]] = existing

    models: list[ModelConfig] = []
    for mid in model_ids:
        o = overrides.get(mid, {})
        eff_value = o.get("reasoning_effort", reasoning_effort)
        eff = _validate_effort(eff_value, f"model {mid!r}")
        models.append(ModelConfig(
            id=mid,
            temperature=float(o.get("temperature", temperature)),
            max_tokens=int(o.get("max_tokens", max_tokens)),
            reasoning_effort=eff,
            reasoning_max_tokens=o.get("reasoning_max_tokens", reasoning_max_tokens),
        ))

    return RunConfig(
        conversation_path=conversation_path,
        models=tuple(models),
        out_dir=out_dir,
        concurrency=concurrency,
        retries=retries,
        api_key=api_key,
        global_temperature=temperature,
        global_max_tokens=max_tokens,
        global_reasoning_effort=reasoning_effort,
        global_reasoning_max_tokens=reasoning_max_tokens,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_config.py -v`
Expected: all 7 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/config.py tests/test_config.py
git commit -m "feat(config): resolve run config from CLI, env, and TOML files"
```

---

## Task 5: OpenRouter client — request building

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/client.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_client.py`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/openrouter/success.json`
- Create: `/home/shimin/projects/AIonAI/tests/fixtures/openrouter/reasoning.json`

- [ ] **Step 1: Create fixture `success.json`**

```json
{
  "id": "gen-123",
  "model": "test/model",
  "choices": [
    {
      "index": 0,
      "message": {"role": "assistant", "content": "Hello!"},
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15,
    "cost": 0.0001
  }
}
```

- [ ] **Step 2: Create fixture `reasoning.json`**

```json
{
  "id": "gen-456",
  "model": "test/model",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning": "The user asked for the meaning of life. 42 is the canonical answer."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 20,
    "completion_tokens": 8,
    "completion_tokens_details": {"reasoning_tokens": 120},
    "total_tokens": 28,
    "cost": 0.0005
  }
}
```

- [ ] **Step 3: Write failing tests for `build_request` and `parse_response`**

Create `tests/test_client.py`:

```python
import json
from pathlib import Path

import pytest

from bench.client import build_request, parse_response
from bench.config import ModelConfig
from bench.conversation import Message


def _model(**kwargs) -> ModelConfig:
    defaults = dict(
        id="test/model",
        temperature=0.0,
        max_tokens=4096,
        reasoning_effort="off",
        reasoning_max_tokens=None,
    )
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def test_build_request_basic():
    req = build_request(
        _model(),
        messages=[
            Message(role="user", content="Hi"),
        ],
    )
    assert req["model"] == "test/model"
    assert req["temperature"] == 0.0
    assert req["max_tokens"] == 4096
    assert req["messages"] == [{"role": "user", "content": "Hi"}]
    assert "reasoning" not in req


def test_build_request_drops_assistant_reasoning():
    req = build_request(
        _model(),
        messages=[
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello!", reasoning="thought about greetings"),
        ],
    )
    assert req["messages"] == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]


def test_build_request_with_reasoning_effort():
    req = build_request(
        _model(reasoning_effort="high"),
        messages=[Message(role="user", content="Hi")],
    )
    assert req["reasoning"] == {"effort": "high"}


def test_build_request_with_reasoning_max_tokens():
    req = build_request(
        _model(reasoning_effort="high", reasoning_max_tokens=2000),
        messages=[Message(role="user", content="Hi")],
    )
    assert req["reasoning"] == {"effort": "high", "max_tokens": 2000}


def test_build_request_reasoning_off_omits_param():
    req = build_request(
        _model(reasoning_effort="off", reasoning_max_tokens=2000),
        messages=[Message(role="user", content="Hi")],
    )
    assert "reasoning" not in req


def test_parse_response_basic(fixtures_dir: Path):
    raw = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    parsed = parse_response(raw)
    assert parsed.content == "Hello!"
    assert parsed.reasoning is None
    assert parsed.finish_reason == "stop"
    assert parsed.prompt_tokens == 10
    assert parsed.completion_tokens == 5
    assert parsed.reasoning_tokens is None
    assert parsed.cost_usd == 0.0001
    assert parsed.empty is False


def test_parse_response_with_reasoning(fixtures_dir: Path):
    raw = json.loads((fixtures_dir / "openrouter" / "reasoning.json").read_text())
    parsed = parse_response(raw)
    assert parsed.content == "The answer is 42."
    assert parsed.reasoning == "The user asked for the meaning of life. 42 is the canonical answer."
    assert parsed.reasoning_tokens == 120


def test_parse_response_empty_content():
    raw = {
        "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
    }
    parsed = parse_response(raw)
    assert parsed.content == ""
    assert parsed.empty is True


def test_parse_response_null_content():
    raw = {
        "choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 0, "total_tokens": 5},
    }
    parsed = parse_response(raw)
    assert parsed.content == ""
    assert parsed.empty is True
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_client.py -v`
Expected: `ModuleNotFoundError: No module named 'bench.client'`.

- [ ] **Step 5: Implement `build_request` and `parse_response` in `bench/client.py`**

```python
"""Single-model OpenRouter API client with retry and partial-failure handling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from bench.config import ModelConfig
from bench.conversation import Message


@dataclass(frozen=True)
class ParsedResponse:
    content: str
    reasoning: str | None
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    cost_usd: float | None
    empty: bool


def build_request(model: ModelConfig, messages: list[Message]) -> dict[str, Any]:
    """Build an OpenRouter chat completions request body."""
    req: dict[str, Any] = {
        "model": model.id,
        "messages": [
            {"role": m.role, "content": m.content}
            for m in messages
        ],
        "temperature": model.temperature,
        "max_tokens": model.max_tokens,
    }
    if model.reasoning_effort != "off":
        reasoning: dict[str, Any] = {"effort": model.reasoning_effort}
        if model.reasoning_max_tokens is not None:
            reasoning["max_tokens"] = model.reasoning_max_tokens
        req["reasoning"] = reasoning
    return req


def parse_response(raw: dict[str, Any]) -> ParsedResponse:
    """Parse an OpenRouter chat completions response."""
    choice = raw["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning")
    finish = choice.get("finish_reason", "stop")
    usage = raw.get("usage", {})
    details = usage.get("completion_tokens_details", {})
    return ParsedResponse(
        content=content,
        reasoning=reasoning,
        finish_reason=finish,
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        reasoning_tokens=details.get("reasoning_tokens"),
        cost_usd=usage.get("cost"),
        empty=(content == ""),
    )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_client.py -v`
Expected: all 9 tests PASS.

- [ ] **Step 7: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/client.py tests/test_client.py tests/fixtures/openrouter/
git commit -m "feat(client): build OpenRouter requests and parse responses"
```

---

## Task 6: OpenRouter client — full conversation run with retries

**Files:**
- Modify: `/home/shimin/projects/AIonAI/bench/client.py`
- Modify: `/home/shimin/projects/AIonAI/tests/test_client.py`

- [ ] **Step 1: Write failing tests for `run_model` (happy path + retry + non-retryable)**

Append to `tests/test_client.py`:

```python
import httpx
import respx
from openai import AsyncOpenAI

from bench.client import ModelResult, TurnMetadata, run_model
from bench.conversation import Conversation


def _make_client() -> AsyncOpenAI:
    # max_retries=0 so our retry logic (not the SDK's) is what gets tested.
    return AsyncOpenAI(
        api_key="test-key",
        base_url="https://openrouter.ai/api/v1",
        max_retries=0,
    )


@respx.mock
async def test_run_model_happy_path(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result: ModelResult = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
    )
    assert route.called
    assert result.error is None
    assert len(result.messages) == 2  # user + assistant
    assert result.messages[1].content == "Hello!"
    assert len(result.turns) == 1
    assert result.turns[0].prompt_tokens == 10
    assert result.totals["prompt_tokens"] == 10
    assert result.totals["completion_tokens"] == 5
    assert result.totals["cost_usd"] == pytest.approx(0.0001)


@respx.mock
async def test_run_model_multi_turn(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )
    conv = Conversation(messages=(
        Message(role="user", content="First"),
        Message(role="user", content="Second"),
    ))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
    )
    # After run: user, assistant, user, assistant (assistant inserted between user turns)
    roles = [m.role for m in result.messages]
    assert roles == ["user", "assistant", "user", "assistant"]
    assert len(result.turns) == 2


@respx.mock
async def test_run_model_retries_on_429(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(429, json={"error": "rate limited"}),
            httpx.Response(200, json=body),
        ]
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,  # no real sleep in tests
    )
    assert route.call_count == 2
    assert result.error is None


@respx.mock
async def test_run_model_does_not_retry_on_401(fixtures_dir: Path):
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": "unauthorized"})
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 1
    assert result.error is not None
    assert "401" in result.error or "unauthorized" in result.error.lower()


@respx.mock
async def test_run_model_partial_failure_preserves_completed_turns(fixtures_dir: Path):
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(200, json=body),  # turn 1 succeeds
            httpx.Response(500, json={"error": "srv err"}),
            httpx.Response(500, json={"error": "srv err"}),
            httpx.Response(500, json={"error": "srv err"}),
        ]
    )
    conv = Conversation(messages=(
        Message(role="user", content="First"),
        Message(role="user", content="Second"),
    ))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert result.error is not None
    # First turn completed (user + assistant), second user kept, no assistant for it
    roles = [m.role for m in result.messages]
    assert roles == ["user", "assistant", "user"]
    assert len(result.turns) == 1


@respx.mock
async def test_run_model_exhausts_retries_on_persistent_429(fixtures_dir: Path):
    route = respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(429, json={"error": "rate limited"})
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    result = await run_model(
        client=_make_client(),
        model=_model(),
        conversation=conv,
        retries=3,
        _sleep=lambda s: None,
    )
    assert route.call_count == 3  # 3 attempts total
    assert result.error is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_client.py::test_run_model_happy_path -v`
Expected: ImportError for `run_model`, `ModelResult`, `TurnMetadata`.

- [ ] **Step 3: Implement `ModelResult`, `TurnMetadata`, and `run_model`**

Append to `bench/client.py`:

```python
import asyncio
import time
from typing import Callable, Awaitable

from openai import AsyncOpenAI
from openai import APIStatusError

from bench.conversation import Conversation, Message

RETRYABLE_STATUS = {429, 500, 501, 502, 503, 504}
NON_RETRYABLE_STATUS = {400, 401, 403, 404}


@dataclass(frozen=True)
class TurnMetadata:
    index: int
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int | None
    finish_reason: str
    cost_usd: float | None
    empty: bool


@dataclass(frozen=True)
class ModelResult:
    model: str
    params: dict[str, Any]
    messages: tuple[Message, ...]
    turns: tuple[TurnMetadata, ...]
    totals: dict[str, Any]
    error: str | None


async def _default_sleep(seconds: float) -> None:
    await asyncio.sleep(seconds)


async def _call_once(
    client: AsyncOpenAI,
    req: dict[str, Any],
) -> dict[str, Any]:
    """Call the chat completions endpoint and return the parsed JSON dict.

    Raises APIStatusError for HTTP errors, httpx exceptions for network errors.
    """
    # Use the underlying httpx client so respx mocks intercept cleanly.
    resp = await client.chat.completions.with_raw_response.create(**req)  # type: ignore[arg-type]
    return resp.parse().model_dump()


def _is_retryable_status(status: int) -> bool:
    if status in NON_RETRYABLE_STATUS:
        return False
    return status in RETRYABLE_STATUS


async def _run_one_turn(
    client: AsyncOpenAI,
    model: ModelConfig,
    messages: list[Message],
    retries: int,
    sleep: Callable[[float], Awaitable[None]],
) -> tuple[ParsedResponse, int]:
    """Run a single turn with retries. Returns (parsed, latency_ms)."""
    req = build_request(model, messages)
    last_error: Exception | None = None
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            raw = await _call_once(client, req)
            latency_ms = int((time.perf_counter() - start) * 1000)
            return parse_response(raw), latency_ms
        except APIStatusError as e:
            last_error = e
            if not _is_retryable_status(e.status_code):
                raise
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            last_error = e
        if attempt < retries - 1:
            await sleep(2 ** attempt)
    assert last_error is not None
    raise last_error


async def run_model(
    *,
    client: AsyncOpenAI,
    model: ModelConfig,
    conversation: Conversation,
    retries: int,
    _sleep: Callable[[float], Any] | None = None,
) -> ModelResult:
    """Run the full scripted conversation against one model."""
    sleep_fn: Callable[[float], Awaitable[None]]
    if _sleep is None:
        sleep_fn = _default_sleep
    else:
        async def sleep_fn(s: float) -> None:  # type: ignore[no-redef]
            result = _sleep(s)
            if asyncio.iscoroutine(result):
                await result

    messages: list[Message] = list(conversation.messages)
    turns: list[TurnMetadata] = []
    totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
        "wall_ms": 0,
    }
    error: str | None = None

    # We advance through user turns; after each user (or priming-assistant-ending) position
    # that doesn't already have an assistant reply, we need to generate one.
    # Strategy: walk through messages; whenever the last message is 'user' (or we're past
    # all input), call the API to get an assistant reply, then continue with next input turn.

    # Build the schedule: indices after which we need an assistant reply.
    # For the scripted-replay shape, this is "after each user turn that is not
    # followed by an assistant turn in the original input".
    input_msgs = list(conversation.messages)
    result_msgs: list[Message] = []
    turn_index = 0

    for i, m in enumerate(input_msgs):
        result_msgs.append(m)
        needs_reply = m.role == "user" and (
            i + 1 >= len(input_msgs) or input_msgs[i + 1].role != "assistant"
        )
        if not needs_reply:
            continue
        try:
            parsed, latency_ms = await _run_one_turn(
                client, model, result_msgs, retries, sleep_fn,
            )
        except Exception as e:  # noqa: BLE001
            error = _format_error(e)
            break
        result_msgs.append(Message(
            role="assistant",
            content=parsed.content,
            reasoning=parsed.reasoning,
        ))
        turns.append(TurnMetadata(
            index=turn_index,
            latency_ms=latency_ms,
            prompt_tokens=parsed.prompt_tokens,
            completion_tokens=parsed.completion_tokens,
            reasoning_tokens=parsed.reasoning_tokens,
            finish_reason=parsed.finish_reason,
            cost_usd=parsed.cost_usd,
            empty=parsed.empty,
        ))
        totals["prompt_tokens"] += parsed.prompt_tokens
        totals["completion_tokens"] += parsed.completion_tokens
        totals["reasoning_tokens"] += parsed.reasoning_tokens or 0
        if parsed.cost_usd is not None:
            totals["cost_usd"] += parsed.cost_usd
        totals["wall_ms"] += latency_ms
        turn_index += 1

    return ModelResult(
        model=model.id,
        params={
            "temperature": model.temperature,
            "max_tokens": model.max_tokens,
            "reasoning": (
                {"effort": model.reasoning_effort,
                 "max_tokens": model.reasoning_max_tokens}
                if model.reasoning_effort != "off"
                else None
            ),
        },
        messages=tuple(result_msgs),
        turns=tuple(turns),
        totals=totals,
        error=error,
    )


def _format_error(e: Exception) -> str:
    if isinstance(e, APIStatusError):
        return f"HTTP {e.status_code}: {e.message}"
    return f"{type(e).__name__}: {e}"
```

Also add the import at the top of `bench/client.py` (above the existing code):

```python
import httpx
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_client.py -v`
Expected: all tests PASS (15+ total).

- [ ] **Step 5: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/client.py tests/test_client.py
git commit -m "feat(client): run full conversation with retries and partial failures"
```

---

## Task 7: Runner — parallel execution with concurrency cap

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/runner.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_runner.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_runner.py`:

```python
import asyncio
import time

import pytest

from bench.client import ModelResult
from bench.config import ModelConfig
from bench.conversation import Conversation, Message
from bench.runner import run_all


def _model(mid: str) -> ModelConfig:
    return ModelConfig(
        id=mid, temperature=0.0, max_tokens=4096,
        reasoning_effort="off", reasoning_max_tokens=None,
    )


def _conv() -> Conversation:
    return Conversation(messages=(Message(role="user", content="Hi"),))


async def test_run_all_runs_every_model():
    async def fake_runner(model, conversation):
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("a/b"), _model("c/d"), _model("e/f")],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    ids = sorted(r.model for r in results)
    assert ids == ["a/b", "c/d", "e/f"]


async def test_run_all_respects_concurrency_limit():
    concurrent_now = 0
    max_concurrent = 0
    lock = asyncio.Lock()

    async def fake_runner(model, conversation):
        nonlocal concurrent_now, max_concurrent
        async with lock:
            concurrent_now += 1
            max_concurrent = max(max_concurrent, concurrent_now)
        await asyncio.sleep(0.05)
        async with lock:
            concurrent_now -= 1
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    await run_all(
        models=[_model(f"m/{i}") for i in range(6)],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    assert max_concurrent == 2


async def test_run_all_one_failure_does_not_block_others():
    async def fake_runner(model, conversation):
        if model.id == "bad/model":
            return ModelResult(
                model=model.id, params={}, messages=(), turns=(),
                totals={"prompt_tokens": 0, "completion_tokens": 0,
                        "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
                error="boom",
            )
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("good/1"), _model("bad/model"), _model("good/2")],
        conversation=_conv(),
        concurrency=3,
        run_one=fake_runner,
    )
    by_id = {r.model: r for r in results}
    assert by_id["good/1"].error is None
    assert by_id["good/2"].error is None
    assert by_id["bad/model"].error == "boom"


async def test_run_all_raised_exception_is_captured_as_error():
    async def fake_runner(model, conversation):
        if model.id == "explode/model":
            raise RuntimeError("internal crash")
        return ModelResult(
            model=model.id, params={}, messages=(), turns=(),
            totals={"prompt_tokens": 0, "completion_tokens": 0,
                    "reasoning_tokens": 0, "cost_usd": 0.0, "wall_ms": 0},
            error=None,
        )

    results = await run_all(
        models=[_model("ok/1"), _model("explode/model")],
        conversation=_conv(),
        concurrency=2,
        run_one=fake_runner,
    )
    by_id = {r.model: r for r in results}
    assert by_id["ok/1"].error is None
    assert by_id["explode/model"].error is not None
    assert "internal crash" in by_id["explode/model"].error
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_runner.py -v`
Expected: `ModuleNotFoundError: No module named 'bench.runner'`.

- [ ] **Step 3: Implement `bench/runner.py`**

```python
"""Orchestrate multiple models running the same conversation in parallel."""
from __future__ import annotations

import asyncio
from typing import Awaitable, Callable

from bench.client import ModelResult
from bench.config import ModelConfig
from bench.conversation import Conversation


RunOne = Callable[[ModelConfig, Conversation], Awaitable[ModelResult]]


async def run_all(
    *,
    models: list[ModelConfig],
    conversation: Conversation,
    concurrency: int,
    run_one: RunOne,
) -> list[ModelResult]:
    """Run `conversation` against every `model` with a shared concurrency cap."""
    sem = asyncio.Semaphore(concurrency)

    async def wrapped(model: ModelConfig) -> ModelResult:
        async with sem:
            try:
                return await run_one(model, conversation)
            except Exception as e:  # noqa: BLE001
                return ModelResult(
                    model=model.id,
                    params={},
                    messages=(),
                    turns=(),
                    totals={
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "reasoning_tokens": 0,
                        "cost_usd": 0.0,
                        "wall_ms": 0,
                    },
                    error=f"{type(e).__name__}: {e}",
                )

    return await asyncio.gather(*(wrapped(m) for m in models))
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_runner.py -v`
Expected: all 4 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/runner.py tests/test_runner.py
git commit -m "feat(runner): orchestrate parallel model runs with concurrency cap"
```

---

## Task 8: Output writer

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/output.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_output.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_output.py`:

```python
import hashlib
import json
from pathlib import Path

import pytest

from bench.client import ModelResult, TurnMetadata
from bench.config import ModelConfig, RunConfig
from bench.conversation import Conversation, Message
from bench.output import make_run_dir, write_run, slugify_filename, slugify_model


def test_slugify_filename_simple():
    assert slugify_filename("quicksort.md") == "quicksort"


def test_slugify_filename_spaces_and_caps():
    assert slugify_filename("My Quicksort Test.md") == "my-quicksort-test"


def test_slugify_filename_special_chars():
    assert slugify_filename("test!@#$.md") == "test"


def test_slugify_model_replaces_slash():
    assert slugify_model("anthropic/claude-opus-4.7") == "anthropic__claude-opus-4.7"


def test_make_run_dir_creates_directory(tmp_path: Path):
    conv_path = tmp_path / "quicksort.md"
    conv_path.write_text("# user\nHi")
    run_dir = make_run_dir(
        out_dir=tmp_path / "runs",
        conversation_path=conv_path,
        now_iso="2026-04-17T14:30:22",
    )
    assert run_dir.exists()
    assert run_dir.is_dir()
    assert run_dir.name == "2026-04-17-143022-quicksort"
    assert run_dir.parent == tmp_path / "runs"


def _sample_run_config(tmp_path: Path) -> RunConfig:
    conv_path = tmp_path / "c.md"
    conv_path.write_text("# user\nHi")
    return RunConfig(
        conversation_path=conv_path,
        models=(
            ModelConfig(id="a/b", temperature=0.0, max_tokens=4096,
                        reasoning_effort="off", reasoning_max_tokens=None),
        ),
        out_dir=tmp_path / "runs",
        concurrency=2,
        retries=3,
        api_key="k",
        global_temperature=0.0,
        global_max_tokens=4096,
        global_reasoning_effort="off",
        global_reasoning_max_tokens=None,
    )


def _sample_result() -> ModelResult:
    return ModelResult(
        model="a/b",
        params={"temperature": 0.0, "max_tokens": 4096, "reasoning": None},
        messages=(
            Message(role="user", content="Hi"),
            Message(role="assistant", content="Hello!"),
        ),
        turns=(
            TurnMetadata(index=0, latency_ms=120, prompt_tokens=5, completion_tokens=2,
                         reasoning_tokens=None, finish_reason="stop", cost_usd=0.0001,
                         empty=False),
        ),
        totals={"prompt_tokens": 5, "completion_tokens": 2, "reasoning_tokens": 0,
                "cost_usd": 0.0001, "wall_ms": 120},
        error=None,
    )


def test_write_run_produces_expected_files(tmp_path: Path):
    cfg = _sample_run_config(tmp_path)
    result = _sample_result()
    run_dir = make_run_dir(
        out_dir=cfg.out_dir,
        conversation_path=cfg.conversation_path,
        now_iso="2026-04-17T14:30:22",
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))

    write_run(
        run_dir=run_dir,
        config=cfg,
        conversation=conv,
        results=[result],
        started_at="2026-04-17T14:30:22Z",
        finished_at="2026-04-17T14:30:48Z",
    )

    assert (run_dir / "run.json").exists()
    assert (run_dir / "a__b.md").exists()
    assert (run_dir / "a__b.json").exists()

    md = (run_dir / "a__b.md").read_text()
    assert "# user" in md
    assert "# assistant" in md
    assert "Hello!" in md

    per_model = json.loads((run_dir / "a__b.json").read_text())
    assert per_model["model"] == "a/b"
    assert per_model["error"] is None
    assert per_model["totals"]["prompt_tokens"] == 5
    assert len(per_model["messages"]) == 2

    run_manifest = json.loads((run_dir / "run.json").read_text())
    assert run_manifest["results"] == {"a/b": "ok"}
    expected_hash = hashlib.sha256(cfg.conversation_path.read_bytes()).hexdigest()
    assert run_manifest["conversation_sha256"] == expected_hash
    assert run_manifest["started_at"] == "2026-04-17T14:30:22Z"


def test_write_run_failed_model_gets_error_block(tmp_path: Path):
    cfg = _sample_run_config(tmp_path)
    result = ModelResult(
        model="a/b",
        params={},
        messages=(Message(role="user", content="Hi"),),
        turns=(),
        totals={"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0,
                "cost_usd": 0.0, "wall_ms": 0},
        error="HTTP 429: rate limited",
    )
    run_dir = make_run_dir(
        out_dir=cfg.out_dir,
        conversation_path=cfg.conversation_path,
        now_iso="2026-04-17T14:30:22",
    )
    conv = Conversation(messages=(Message(role="user", content="Hi"),))
    write_run(
        run_dir=run_dir,
        config=cfg,
        conversation=conv,
        results=[result],
        started_at="2026-04-17T14:30:22Z",
        finished_at="2026-04-17T14:30:48Z",
    )
    md = (run_dir / "a__b.md").read_text()
    assert "# error" in md
    assert "HTTP 429: rate limited" in md

    run_manifest = json.loads((run_dir / "run.json").read_text())
    assert "failed" in run_manifest["results"]["a/b"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_output.py -v`
Expected: `ModuleNotFoundError: No module named 'bench.output'`.

- [ ] **Step 3: Implement `bench/output.py`**

```python
"""Write run artifacts: run.json, per-model .md and .json."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from bench.client import ModelResult
from bench.config import RunConfig
from bench.conversation import Conversation, Message, render, render_with_error


def slugify_filename(name: str) -> str:
    """Slug from a filename: stem, lowercased, non-alnum -> -, collapsed."""
    stem = Path(name).stem
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    return slug


def slugify_model(model_id: str) -> str:
    return model_id.replace("/", "__")


def make_run_dir(
    *,
    out_dir: Path,
    conversation_path: Path,
    now_iso: str,
) -> Path:
    """Create and return runs/<YYYY-MM-DD-HHMMSS>-<slug>/."""
    # now_iso like "2026-04-17T14:30:22" -> "2026-04-17-143022"
    ts_part = now_iso.replace("-", "").replace(":", "").replace("T", "_")
    # Normalize: "2026-04-17T14:30:22" -> date and time separately
    date, _, time_ = now_iso.partition("T")
    timestamp = f"{date}-{time_.replace(':', '')[:6]}"
    slug = slugify_filename(conversation_path.name)
    run_dir = out_dir / f"{timestamp}-{slug}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def _result_to_conversation(result: ModelResult) -> Conversation:
    return Conversation(messages=result.messages)


def _messages_to_json(messages: tuple[Message, ...]) -> list[dict]:
    out = []
    for m in messages:
        d: dict = {"role": m.role, "content": m.content}
        if m.reasoning is not None:
            d["reasoning"] = m.reasoning
        out.append(d)
    return out


def _turns_to_json(turns) -> list[dict]:
    return [asdict(t) for t in turns]


def write_run(
    *,
    run_dir: Path,
    config: RunConfig,
    conversation: Conversation,
    results: list[ModelResult],
    started_at: str,
    finished_at: str,
) -> None:
    """Write run.json + per-model .md and .json files into run_dir."""
    for result in results:
        slug = slugify_model(result.model)
        conv = _result_to_conversation(result)
        if result.error:
            md_text = render_with_error(conv, result.error)
        else:
            md_text = render(conv)
        (run_dir / f"{slug}.md").write_text(md_text)
        per_model = {
            "model": result.model,
            "params": result.params,
            "messages": _messages_to_json(result.messages),
            "turns": _turns_to_json(result.turns),
            "totals": result.totals,
            "error": result.error,
        }
        (run_dir / f"{slug}.json").write_text(
            json.dumps(per_model, indent=2) + "\n"
        )

    conv_bytes = config.conversation_path.read_bytes()
    manifest = {
        "started_at": started_at,
        "finished_at": finished_at,
        "conversation_path": str(config.conversation_path),
        "conversation_sha256": hashlib.sha256(conv_bytes).hexdigest(),
        "models": [
            {
                "id": m.id,
                "temperature": m.temperature,
                "max_tokens": m.max_tokens,
                "reasoning_effort": m.reasoning_effort,
                "reasoning_max_tokens": m.reasoning_max_tokens,
            }
            for m in config.models
        ],
        "params": {
            "temperature": config.global_temperature,
            "max_tokens": config.global_max_tokens,
            "reasoning_effort": config.global_reasoning_effort,
            "reasoning_max_tokens": config.global_reasoning_max_tokens,
        },
        "concurrency": config.concurrency,
        "retries": config.retries,
        "results": {
            r.model: ("ok" if r.error is None else f"failed: {r.error}")
            for r in results
        },
    }
    (run_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_output.py -v`
Expected: all 8 tests PASS.

- [ ] **Step 5: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/output.py tests/test_output.py
git commit -m "feat(output): write run.json and per-model .md/.json artifacts"
```

---

## Task 9: CLI wiring

**Files:**
- Create: `/home/shimin/projects/AIonAI/bench/cli.py`
- Create: `/home/shimin/projects/AIonAI/tests/test_cli.py`

- [ ] **Step 1: Write failing tests for CLI argument parsing and dispatch**

Create `tests/test_cli.py`:

```python
import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest
import respx

from bench.cli import main


@respx.mock
def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixtures_dir: Path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    body = json.loads((fixtures_dir / "openrouter" / "success.json").read_text())
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(200, json=body)
    )

    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    out = tmp_path / "runs"

    exit_code = main([
        "run", str(conv),
        "--models", "test/model-a,test/model-b",
        "--out", str(out),
        "--concurrency", "2",
        "--retries", "1",
    ])
    assert exit_code == 0

    run_dirs = list(out.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "test__model-a.md").exists()
    assert (run_dir / "test__model-b.md").exists()
    assert (run_dir / "run.json").exists()


def test_cli_missing_api_key_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert "OPENROUTER_API_KEY" in captured.err


def test_cli_no_models_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0


def test_cli_malformed_conversation_exits_nonzero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    conv = tmp_path / "convo.md"
    conv.write_text("# system\nI am helpful.\n")  # no user turn
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
    ])
    assert exit_code != 0
    captured = capsys.readouterr()
    assert "user" in captured.err.lower()


@respx.mock
def test_cli_any_model_failure_returns_exit_code_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    respx.post("https://openrouter.ai/api/v1/chat/completions").mock(
        return_value=httpx.Response(401, json={"error": "nope"})
    )
    conv = tmp_path / "convo.md"
    conv.write_text("# user\nHi\n")
    exit_code = main([
        "run", str(conv),
        "--models", "test/m",
        "--out", str(tmp_path / "runs"),
        "--retries", "1",
    ])
    assert exit_code == 1
    # Partial transcript should still exist
    run_dirs = list((tmp_path / "runs").iterdir())
    assert len(run_dirs) == 1
    assert (run_dirs[0] / "test__m.json").exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_cli.py -v`
Expected: `ImportError: cannot import name 'main' from 'bench.cli'`.

- [ ] **Step 3: Implement `bench/cli.py`**

```python
"""CLI entry point for the bench tool."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from openai import AsyncOpenAI

from bench.client import run_model
from bench.config import ConfigError, resolve_config
from bench.conversation import ConversationError, parse
from bench.output import make_run_dir, write_run
from bench.runner import run_all

_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench",
        description="OpenRouter multi-model conversation benchmarking",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run a conversation against multiple models")
    run.add_argument("conversation", help="Path to conversation .md file")
    run.add_argument("--models", default=None,
                     help="Comma-separated list of model IDs")
    run.add_argument("--out", default="runs",
                     help="Output directory (default: ./runs)")
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-tokens", type=int, default=4096)
    run.add_argument("--concurrency", type=int, default=5)
    run.add_argument("--retries", type=int, default=3)
    run.add_argument("--reasoning-effort",
                     choices=["off", "low", "medium", "high"], default="off")
    run.add_argument("--reasoning-max-tokens", type=int, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.cmd != "run":
        parser.error(f"unknown subcommand: {args.cmd}")

    try:
        return asyncio.run(_run_command(args))
    except (ConfigError, ConversationError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


async def _run_command(args: argparse.Namespace) -> int:
    conv_path = Path(args.conversation)
    try:
        conversation = parse(conv_path.read_text())
    except FileNotFoundError:
        print(f"error: conversation file not found: {conv_path}", file=sys.stderr)
        return 2

    cli_models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else None
    )

    project_cfg = Path.cwd() / "bench.toml"
    user_cfg = Path.home() / ".config" / "bench" / "models.toml"

    config = resolve_config(
        conversation_path=conv_path,
        cli_models=cli_models,
        out_dir=Path(args.out),
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        concurrency=args.concurrency,
        retries=args.retries,
        reasoning_effort=args.reasoning_effort,
        reasoning_max_tokens=args.reasoning_max_tokens,
        project_config_path=project_cfg if project_cfg.exists() else None,
        user_config_path=user_cfg if user_cfg.exists() else None,
    )

    started = datetime.now(timezone.utc)
    run_dir = make_run_dir(
        out_dir=config.out_dir,
        conversation_path=config.conversation_path,
        now_iso=started.strftime("%Y-%m-%dT%H:%M:%S"),
    )

    client = AsyncOpenAI(
        api_key=config.api_key,
        base_url=_OPENROUTER_BASE_URL,
        max_retries=0,  # our retry logic is in client.py
    )
    try:
        async def run_one(model, conv):
            return await run_model(
                client=client, model=model, conversation=conv,
                retries=config.retries,
            )

        results = await run_all(
            models=list(config.models),
            conversation=conversation,
            concurrency=config.concurrency,
            run_one=run_one,
        )
    finally:
        await client.close()

    finished = datetime.now(timezone.utc)
    write_run(
        run_dir=run_dir,
        config=config,
        conversation=conversation,
        results=results,
        started_at=started.isoformat().replace("+00:00", "Z"),
        finished_at=finished.isoformat().replace("+00:00", "Z"),
    )

    # Summary
    failures = [r for r in results if r.error is not None]
    print(f"wrote {run_dir}")
    for r in results:
        status = "ok" if r.error is None else f"FAIL ({r.error})"
        print(f"  {r.model}: {status}")
    if failures:
        print(f"{len(failures)}/{len(results)} model(s) failed", file=sys.stderr)
        return 1
    return 0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest tests/test_cli.py -v`
Expected: all 5 tests PASS.

- [ ] **Step 5: Run the full test suite**

Run: `cd /home/shimin/projects/AIonAI && uv run pytest -v`
Expected: every test from every module passes.

- [ ] **Step 6: Smoke-test the installed CLI**

Run: `cd /home/shimin/projects/AIonAI && uv run bench --help`
Expected: help text showing `run` subcommand and all flags.

Run: `cd /home/shimin/projects/AIonAI && uv run bench run --help`
Expected: help for `run` subcommand with `--models`, `--reasoning-effort`, etc.

- [ ] **Step 7: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add bench/cli.py tests/test_cli.py
git commit -m "feat(cli): wire argparse to runner, config, and output"
```

---

## Task 10: README with usage docs

**Files:**
- Create: `/home/shimin/projects/AIonAI/README.md`

- [ ] **Step 1: Write `README.md`**

```markdown
# bench — OpenRouter model comparison tool

Replay a multi-turn conversation against multiple LLMs via OpenRouter. Save each
model's transcript (`.md`) and metadata (`.json`) side-by-side for comparison.

## Install

Requires Python 3.11+ and [uv](https://github.com/astral-sh/uv).

    uv venv
    uv pip install -e .

Set your OpenRouter key:

    export OPENROUTER_API_KEY=sk-or-...

## Usage

    bench run convo.md \
        --models anthropic/claude-opus-4.7,openai/gpt-5,google/gemini-2.5-pro \
        --out runs/

### Conversation file format

Markdown with `# role` headings. Roles: `system` (optional, first), `user`, `assistant`.

    # system
    You are a helpful assistant.

    # user
    Explain quicksort.

    # user
    Now rewrite it in Rust.

### Reasoning / thinking

    bench run convo.md --models anthropic/claude-opus-4.7 --reasoning-effort high

### Default models (config file)

Create `./bench.toml` or `~/.config/bench/models.toml`:

    default_models = [
        "anthropic/claude-opus-4.7",
        "openai/gpt-5",
    ]

    [[models]]
    id = "anthropic/claude-opus-4.7"
    reasoning_effort = "high"

## Output

Each run creates `runs/<timestamp>-<slug>/` containing:

- `run.json` — reproducibility manifest
- `<model>.md` — human-readable transcript
- `<model>.json` — messages + per-turn metadata (tokens, latency, cost)

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--models` | (from config) | Comma-separated OpenRouter model IDs |
| `--out` | `runs` | Output directory |
| `--temperature` | `0` | |
| `--max-tokens` | `4096` | |
| `--concurrency` | `5` | Models run in parallel up to this cap |
| `--retries` | `3` | Per-turn attempts on retryable errors |
| `--reasoning-effort` | `off` | `off\|low\|medium\|high` |
| `--reasoning-max-tokens` | unset | Optional token budget |

Exit code: `0` all models succeeded, `1` any failed, `2` validation error.
```

- [ ] **Step 2: Commit**

```bash
cd /home/shimin/projects/AIonAI
git add README.md
git commit -m "docs: add README with install and usage"
```

---

## Self-review checklist (do this once before handoff)

- [ ] Every spec requirement has a corresponding task:
  - Markdown parser with role headings — Task 2
  - Round-trippable renderer + reasoning + error blocks — Task 3
  - TOML config with precedence and per-model overrides — Task 4
  - OpenRouter request building (params + reasoning) — Task 5
  - Happy path + retries + non-retryable + partial failure — Task 6
  - Concurrency cap + isolated failures — Task 7
  - Slugs, run dir, per-model files, run.json — Task 8
  - CLI wiring + validation + exit codes — Task 9
  - README — Task 10

- [ ] No placeholders (`TBD`, `TODO`, "handle appropriately", etc.) — verified

- [ ] Names consistent across tasks:
  - `Conversation`, `Message`, `ConversationError`, `parse`, `render`, `render_with_error` — consistent
  - `ModelConfig`, `RunConfig`, `ConfigError`, `resolve_config` — consistent
  - `ModelResult`, `TurnMetadata`, `ParsedResponse`, `run_model`, `build_request`, `parse_response` — consistent
  - `run_all` — consistent
  - `make_run_dir`, `write_run`, `slugify_filename`, `slugify_model` — consistent

- [ ] Every task has: failing test → run → minimal impl → run → commit
