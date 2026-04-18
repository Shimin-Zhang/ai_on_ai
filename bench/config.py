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
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"malformed TOML in {path}: {e}") from e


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

    if concurrency < 1:
        raise ConfigError(f"concurrency must be >= 1, got {concurrency}")
    if retries < 1:
        raise ConfigError(f"retries must be >= 1, got {retries}")

    reasoning_effort = _validate_effort(reasoning_effort, "top-level parameter")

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
