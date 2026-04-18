# OpenRouter Model Comparison Bench — Design

**Status:** Approved
**Date:** 2026-04-17

## Summary

A Python CLI tool that replays a scripted multi-turn conversation against multiple LLMs via OpenRouter's unified API, saving each model's transcript and metadata for side-by-side comparison.

## Goals

- Reproducible head-to-head comparison: same inputs across every model in a run.
- Cover every provider OpenRouter supports (Anthropic, OpenAI, Google, Meta, Mistral, etc.) through one interface.
- Save human-readable transcripts AND machine-readable metadata per model.
- Capture reasoning/thinking output when available.
- Tolerate per-model failures without aborting the whole run.

## Non-goals

- Live/interactive chat. Conversations are scripted upfront and played back verbatim.
- Grading or scoring responses. The tool captures outputs; analysis is external.
- Per-turn branching or mid-run editing.
- A GUI.

## User experience

Single command, invoked from anywhere:

```
bench run CONVERSATION.md \
    --models anthropic/claude-opus-4.7,openai/gpt-5,google/gemini-2.5-pro \
    [--out runs/] \
    [--temperature 0] \
    [--max-tokens 4096] \
    [--concurrency 5] \
    [--retries 3] \
    [--reasoning-effort off|low|medium|high] \
    [--reasoning-max-tokens N]
```

- API key read from `OPENROUTER_API_KEY` env var. Not accepted on the command line.
- `--models` optional; falls back to a default list from config (see below).
- Output lands in `runs/<YYYY-MM-DD-HHMMSS>-<conversation-slug>/`, with one `.md` and one `.json` per model plus a `run.json` capturing the run's inputs. `<conversation-slug>` is the input filename stem lowercased with non-alphanumeric chars replaced by `-` (e.g., `My Quicksort Test.md` → `my-quicksort-test`).

## Configuration

Config file precedence (highest wins):

1. CLI flags
2. `./bench.toml` in the current working directory (project-local)
3. `~/.config/bench/models.toml` (user-global)

Config schema (TOML):

```toml
# default models used when --models is not passed
default_models = [
    "anthropic/claude-opus-4.7",
    "openai/gpt-5",
    "google/gemini-2.5-pro",
]

# optional per-model overrides
[[models]]
id = "anthropic/claude-opus-4.7"
reasoning_effort = "high"

[[models]]
id = "openai/gpt-5"
temperature = 0.2
```

Per-model overrides apply only to fields explicitly set; everything else inherits the CLI/global defaults.

## Input format

Markdown with heading-based role markers. Walk top-level `#` headings; content from each heading to the next (or to EOF) is that role's message.

```markdown
# system
You are a helpful assistant.

# user
Explain quicksort in plain English.

# assistant
Quicksort works by picking a pivot and...

# user
Now rewrite it in Rust.
```

- `# system` optional; if present, must be first heading.
- `# user` blocks become scripted turns in order.
- `# assistant` blocks allowed for priming (example exchanges) before the first `# user` that the model should answer.
- Role names are case-insensitive, trimmed.
- Recognised roles: `system`, `user`, `assistant`. Any other top-level `#` heading is a validation error.
- Content between headings is passed through verbatim, including code fences and nested `##`/`###` headings.

Validation errors (raised before any API call):

- No `# user` heading present.
- `# system` not the first heading.
- Unknown role heading.

## Output format

Per run: `runs/<YYYY-MM-DD-HHMMSS>-<conversation-slug>/`

```
runs/2026-04-17-143022-quicksort/
├── run.json
├── anthropic__claude-opus-4.7.md
├── anthropic__claude-opus-4.7.json
├── openai__gpt-5.md
├── openai__gpt-5.json
├── google__gemini-2.5-pro.md
└── google__gemini-2.5-pro.json
```

Model slugs: replace `/` with `__`.

### `<model>.md` — readable transcript

Identical in structure to the input (round-trippable). Assistant turns are inserted after each user turn. Reasoning, when present, appears as its own block before the assistant block.

````markdown
# system
You are a helpful assistant.

# user
Explain quicksort in plain English.

# assistant (reasoning)
The user wants a plain-English explanation...

# assistant
Quicksort picks a pivot and...

# user
Now rewrite it in Rust.

# assistant
```rust
fn quicksort(...) { ... }
```
````

If the run failed mid-conversation, a final `# error` block records the failure:

```markdown
# error
Retries exhausted after 3 attempts: httpx.ReadTimeout
```

### `<model>.json` — metadata and raw messages

```json
{
  "model": "anthropic/claude-opus-4.7",
  "params": {
    "temperature": 0,
    "max_tokens": 4096,
    "reasoning": {"effort": "high"}
  },
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "...", "reasoning": "..."}
  ],
  "turns": [
    {
      "index": 0,
      "latency_ms": 1240,
      "prompt_tokens": 88,
      "completion_tokens": 312,
      "reasoning_tokens": 410,
      "finish_reason": "stop"
    }
  ],
  "totals": {
    "prompt_tokens": 420,
    "completion_tokens": 1150,
    "reasoning_tokens": 410,
    "cost_usd": 0.0142,
    "wall_ms": 4820
  },
  "error": null
}
```

On failure, `error` holds a string; `turns` and `messages` contain completed turns only.

### `run.json` — reproducibility manifest

```json
{
  "started_at": "2026-04-17T14:30:22Z",
  "finished_at": "2026-04-17T14:30:48Z",
  "conversation_path": "CONVERSATION.md",
  "conversation_sha256": "abc...",
  "models": [...],
  "params": {"temperature": 0, "max_tokens": 4096, "reasoning_effort": "off"},
  "concurrency": 5,
  "retries": 3,
  "results": {
    "anthropic/claude-opus-4.7": "ok",
    "openai/gpt-5": "ok",
    "google/gemini-2.5-pro": "failed: timeout"
  }
}
```

## Reasoning / thinking support

OpenRouter exposes a unified `reasoning` parameter that it normalizes per provider:

- Anthropic → `thinking: {type: "enabled", budget_tokens: N}`
- OpenAI → `reasoning_effort: "low|medium|high"`
- Google → `thinkingConfig: {thinkingBudget: N}`

Our flags:

- `--reasoning-effort {off,low,medium,high}` (default `off`)
- `--reasoning-max-tokens N` (optional budget)

Behaviour:

- Applied to all models; non-reasoning models silently ignore the parameter via OpenRouter.
- Per-model overrides in config file for cases where one model needs different settings.
- Response `reasoning` field (when returned) is captured into both `.md` (as a `# assistant (reasoning)` block) and `.json` (`messages[].reasoning`, `turns[].reasoning_tokens`).

## Architecture

```
bench/
├── cli.py            # argparse, wires flags -> run config, invokes runner
├── config.py         # loads models.toml, merges with CLI flags
├── conversation.py   # markdown parser + renderer (round-trip)
├── runner.py         # orchestrates N models with async + semaphore
├── client.py         # single-model runner: calls OpenRouter, collects metadata
├── output.py         # writes run.json + per-model .md / .json
└── __main__.py       # entry point so `python -m bench` works
tests/
├── test_conversation.py
├── test_config.py
├── test_client.py
├── test_runner.py
└── fixtures/
pyproject.toml        # uv, entry point `bench = "bench.cli:main"`
```

### Module boundaries

- **`conversation.py`** — pure parsing/rendering. No I/O, no network. Trivially unit-testable.
- **`config.py`** — pure config resolution. Takes parsed CLI args + file paths, returns a resolved `RunConfig`. No I/O side effects other than reading files.
- **`client.py`** — handles exactly one model's conversation. Takes a `Conversation` + `ModelConfig` + an async OpenAI client, returns a `ModelResult`. No filesystem access.
- **`runner.py`** — the only module with concurrency. Uses `asyncio.Semaphore` to cap parallelism.
- **`output.py`** — the only module that writes files.
- **`cli.py`** — top-level wiring; no business logic.

### Data flow

```
CLI args
   |
   v
config.resolve(args, env, files) -> RunConfig
   |
   v
conversation.parse(path) -> Conversation
   |
   v
runner.run(RunConfig, Conversation) -> List[ModelResult]
   |                          \
   |                           +-- client.run(model, conversation) -> ModelResult   (N of these, under semaphore)
   v
output.write(run_dir, RunConfig, Conversation, results)
```

## Dependencies

- `openai` — SDK configured with OpenRouter's base URL (`https://openrouter.ai/api/v1`) and `OPENROUTER_API_KEY`.
- `httpx` — async HTTP (comes with `openai`).
- `tomllib` — stdlib (Python 3.11+) for TOML config.
- `pytest`, `pytest-asyncio`, `respx` — test deps.
- Standard library only otherwise (`argparse`, `asyncio`, `pathlib`, `hashlib`, `datetime`).

Python version: **3.11+** (for `tomllib` and good `asyncio` ergonomics).

## Error handling

### Retries (per turn, per model)

- Exponential backoff: 1s, 2s, 4s, 8s... capped at `--retries` attempts (default 3).
- Retry on: HTTP 429, 500–504, any subclass of `httpx.TimeoutException` (connect, read, write, pool), and `httpx.ConnectError`.
- Do NOT retry on: 400, 401, 403, 404 — these won't resolve with retry. Fail fast.

### Partial failures

- If a model exhausts retries mid-conversation, its `.md` and `.json` are written with everything completed so far, plus the error inline (`# error` block in `.md`, `error` field in `.json`).
- Other models keep running unaffected.

### Run-level behaviour

- One model failing never aborts the whole run.
- Exit code: `0` if all models succeeded, `1` if any failed. Stderr summary at the end lists failed models.
- Ctrl-C cancels outstanding tasks gracefully; already-completed work is written.

### Validation errors (before any API call)

- Empty `--models` list + no config default → error pointing at the config path.
- Conversation file with no `# user` turns → validation error.
- `OPENROUTER_API_KEY` missing → validation error.
- Unknown role heading in input → validation error identifying the line.

### Edge cases

- Model returns no content (possible for some reasoning models when output is entirely in reasoning tokens) → treated as a successful empty assistant turn, flagged in metadata (`"finish_reason": "stop", "empty": true`).

## Testing

### Unit tests (no network)

- `test_conversation.py` — parse fixtures; assert round-trip stability; error cases.
- `test_config.py` — precedence rules with fixture TOML + mocked args.
- `test_client.py` — mock OpenRouter via `respx`; success, reasoning responses, 429 retry, 401 no-retry, timeout, partial-turn failure, empty response.
- `test_runner.py` — concurrency semaphore respects limit; one model failing doesn't block others; cancellation cleans up.

### Integration test (opt-in)

- `test_integration.py` — tiny 1-turn conversation against one cheap model when `RUN_INTEGRATION=1` and real `OPENROUTER_API_KEY` set. Skipped otherwise.

### Fixtures

- `tests/fixtures/conversations/` — `simple.md`, `with-system.md`, `with-priming.md`, `malformed-no-user.md`.
- `tests/fixtures/openrouter/` — sample JSON responses (success, reasoning, error variants) for `respx` replay.

### TDD discipline

Tests written before implementation for each module.

## Open questions / future work

Deferred, not blocking:

- Resume a partial run (skip already-completed models in the output dir).
- Cost budget cap (`--max-cost-usd`) that halts the run if exceeded.
- A `bench diff` subcommand to render side-by-side comparisons of two models' outputs.
- Streaming output for live progress, not just final writes.
