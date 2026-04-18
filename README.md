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

Code fences and nested `##`/`###` headings inside content are preserved.

### Reasoning / thinking

    bench run convo.md --models anthropic/claude-opus-4.7 --reasoning-effort high

OpenRouter normalizes `--reasoning-effort` to the right per-provider parameter
(Anthropic `thinking.budget_tokens`, OpenAI `reasoning_effort`, Google
`thinkingConfig`). Models that don't support reasoning silently ignore it.

### Default models (config file)

Create `./bench.toml` (project-local) or `~/.config/bench/models.toml` (user):

    default_models = [
        "anthropic/claude-opus-4.7",
        "openai/gpt-5",
    ]

    [[models]]
    id = "anthropic/claude-opus-4.7"
    reasoning_effort = "high"
    temperature = 0.2

Project config overrides user config. CLI flags override both.

## Output

Each run creates `runs/<YYYY-MM-DD-HHMMSS>-<slug>/` containing:

- `run.json` — reproducibility manifest (conversation hash, models, params, per-model status)
- `<model>.md` — human-readable transcript (round-trippable with the input format when no reasoning is present)
- `<model>.json` — messages + per-turn metadata (tokens, latency, cost, reasoning tokens)

Model slugs replace `/` with `__`. E.g., `anthropic/claude-opus-4.7` → `anthropic__claude-opus-4.7.md`.

## Flags

| Flag | Default | Notes |
|---|---|---|
| `--models` | (from config) | Comma-separated OpenRouter model IDs |
| `--out` | `runs` | Output directory |
| `--temperature` | `0` | Applied to all models unless overridden in config |
| `--max-tokens` | `4096` | |
| `--concurrency` | `5` | Max models running in parallel |
| `--retries` | `3` | Per-turn attempts on retryable errors (429, 500–504, timeouts) |
| `--reasoning-effort` | `off` | `off` \| `low` \| `medium` \| `high` |
| `--reasoning-max-tokens` | unset | Optional reasoning token budget |

## Exit codes

- `0` — all models succeeded
- `1` — at least one model failed (partial transcripts still written)
- `2` — validation error (missing API key, malformed conversation, no models)

## Development

    uv pip install -e ".[dev]"
    uv run pytest
