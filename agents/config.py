"""Settings for the agents, read from a local .env file (never committed) and the environment.

HOW TO READ THIS FILE
  `settings()` returns one Settings object. Values come from, in order of priority:
    1. real environment variables (so a CI job or a shell `set` can override anything)
    2. the .env file at the repository root (see .env.example for every key)
    3. the defaults below
  No third-party package is needed: the .env parser here handles KEY=VALUE lines, comments and quotes.

LLM endpoint
  VT ARC's OpenAI-compatible API (https://llm-api.arc.vt.edu/api/v1). LLM_MODEL=auto (the default) asks the
  endpoint which models are live and takes the first one from LLM_MODEL_PREFERENCE, falling back to the next
  one when a model is busy or missing. A role can be pinned with MODELER_MODEL / SKEPTIC_MODEL /
  INTERPRETER_MODEL. The skeptic is given a different model from the modeler when one is available
  (LLM diversity, mitigation 16 in the project document).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root (the folder that holds twin/ and agents/)
ENV_FILE = ROOT / ".env"

DEFAULT_PREFERENCE = "vt-arc-llm,GLM-5.3,DeepSeek-V4.1-Flash,gpt-oss-120b"


def _parse_env_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
            val = val[1:-1]
        elif " #" in val:                               # inline comment after an unquoted value
            val = val.split(" #", 1)[0].rstrip()
        out[key] = val
    return out


def _get(env: dict, key: str, default: str = "") -> str:
    return os.environ.get(key, env.get(key, default))


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str                                   # "auto" or a model id
    preference: tuple[str, ...]                  # order used by "auto"
    role_models: dict = field(default_factory=dict)   # {"modeler": "...", ...}; "" = use `model`
    temperature: float = 0.0
    max_tokens: int = 8000                       # ARC's non-streaming output limit
    timeout_s: float = 600.0                     # ARC can queue API requests at busy times
    max_retries: int = 3                         # per call, for busy (429/503) and network errors
    modeler_max_attempts: int = 4                # draft -> check -> repair attempts per modeler round
    skeptic_max_rounds: int = 3                  # modeler/skeptic rounds before the objections go to the user
    parse_max_retries: int = 2                   # re-asks when the LLM's JSON fails validation
    interpreter_max_retries: int = 2             # re-asks when the interpreter's citations or numbers fail
    interpreter_max_context_chars: int = 60000   # cap on base + modified model text sent to the interpreter
    log_dir: Path = ROOT / "work" / "llm_logs"

    @property
    def configured(self) -> bool:
        return bool(self.api_key)


def settings(env_file: Path | None = None) -> Settings:
    env = _parse_env_file(env_file or ENV_FILE)
    pref = tuple(m.strip() for m in _get(env, "LLM_MODEL_PREFERENCE", DEFAULT_PREFERENCE).split(",") if m.strip())
    return Settings(
        base_url=_get(env, "VT_ARC_BASE_URL", "https://llm-api.arc.vt.edu/api/v1").rstrip("/"),
        api_key=_get(env, "VT_ARC_API_KEY"),
        model=_get(env, "LLM_MODEL", "auto") or "auto",
        preference=pref,
        role_models={r: _get(env, f"{r.upper()}_MODEL") for r in ("modeler", "skeptic", "interpreter")},
        temperature=float(_get(env, "LLM_TEMPERATURE", "0")),
        max_tokens=int(_get(env, "LLM_MAX_TOKENS", "8000")),
        timeout_s=float(_get(env, "LLM_TIMEOUT_S", "600")),
        max_retries=int(_get(env, "LLM_MAX_RETRIES", "3")),
        modeler_max_attempts=int(_get(env, "MODELER_MAX_ATTEMPTS", "4")),
        skeptic_max_rounds=int(_get(env, "SKEPTIC_MAX_ROUNDS", "3")),
        parse_max_retries=int(_get(env, "LLM_PARSE_RETRIES", "2")),
        interpreter_max_retries=int(_get(env, "INTERPRETER_MAX_RETRIES", "2")),
        interpreter_max_context_chars=int(_get(env, "INTERPRETER_MAX_CONTEXT_CHARS", "60000")),
    )
