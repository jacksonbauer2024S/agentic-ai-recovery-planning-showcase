"""LLM access for every agent: VT ARC's OpenAI-compatible chat API, structured (Pydantic-validated) replies,
model auto-selection, retries and a call log.

HOW TO READ THIS FILE
  LLMClient(settings, role)      one client per agent role ("modeler", "skeptic", "interpreter")
    .model                       the model id this role uses (resolved once; "auto" -> best live model)
    .chat(messages)              plain text reply
    .chat_json(messages, Model)  reply parsed as JSON and validated with a Pydantic model; on invalid output
                                 the validation error is sent back and the model is asked again (bounded)
  FakeLLM(replies)               scripted stand-in with the same interface, for tests without network

Only the standard library is used for HTTP (urllib), so nothing beyond pydantic needs installing.
Every call is appended to work/llm_logs/<role>.jsonl (model, seconds, tokens, ok/error) for the latency and
cost budget (mitigation 6). Prompts and replies are logged in full only when LLM_LOG_CONTENT=1.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings, settings as load_settings

T = TypeVar("T", bound=BaseModel)

_MODEL_CACHE: dict[str, list[str]] = {}    # base_url -> live model ids
_ROLE_MODEL: dict[str, str] = {}            # role -> resolved model (shared so the skeptic can avoid the modeler's)


class LLMError(RuntimeError):
    pass


class LLMUnavailable(LLMError):
    """The endpoint cannot be reached or rejected the key: nothing an agent can fix by retrying."""


def extract_json(text: str):
    """The first JSON object in a reply (tolerates ```json fences and text before/after the object)."""
    if text is None:
        raise ValueError("empty reply")
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    candidate = m.group(1) if m else text
    start = candidate.find("{")
    if start < 0:
        raise ValueError("no JSON object in the reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(candidate)):
        ch = candidate[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(candidate[start:i + 1])
    raise ValueError("unterminated JSON object in the reply")


class _Base:
    role: str
    model: str

    def chat(self, messages: list[dict], **kw) -> str:            # pragma: no cover - interface
        raise NotImplementedError

    def chat_json(self, messages: list[dict], schema: Type[T], retries: int = 2, **kw) -> T:
        """Ask for JSON matching `schema`; re-ask with the exact validation error when the reply is invalid."""
        msgs = list(messages)
        last = ""
        for attempt in range(retries + 1):
            reply = self.chat(msgs, **kw)
            try:
                return schema.model_validate(extract_json(reply))
            except (ValueError, ValidationError) as e:
                last = str(e)
                msgs = list(messages) + [
                    {"role": "assistant", "content": reply[-4000:] if reply else ""},
                    {"role": "user", "content": "Your reply could not be used:\n" + last[:3000]
                     + "\nReply again with ONLY one JSON object that matches the requested format."}]
        raise LLMError(f"{self.role}: no valid {schema.__name__} after {retries + 1} attempts: {last[:500]}")


class LLMClient(_Base):
    def __init__(self, role: str = "modeler", cfg: Settings | None = None, avoid_model: str | None = None):
        self.cfg = cfg or load_settings()
        self.role = role
        if not self.cfg.configured:
            raise LLMUnavailable("VT_ARC_API_KEY is not set: put it in the .env file at the repository root")
        self._avoid = avoid_model
        self.model = self._resolve()

    # ---- HTTP
    def _request(self, path: str, body: dict | None = None, timeout: float | None = None) -> dict:
        req = urllib.request.Request(
            self.cfg.base_url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.cfg.api_key}", "Content-Type": "application/json",
                     "Accept": "application/json"},
            method="GET" if body is None else "POST")
        with urllib.request.urlopen(req, timeout=timeout or self.cfg.timeout_s) as r:
            return json.loads(r.read().decode())

    def live_models(self) -> list[str]:
        if self.cfg.base_url not in _MODEL_CACHE:
            try:
                data = self._request("/models", timeout=30)
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    raise LLMUnavailable(f"VT ARC rejected the API key (HTTP {e.code})") from e
                raise LLMUnavailable(f"cannot list models at {self.cfg.base_url}: HTTP {e.code}") from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raise LLMUnavailable(f"cannot reach {self.cfg.base_url}: {e}") from e
            _MODEL_CACHE[self.cfg.base_url] = [m.get("id") for m in data.get("data", []) if m.get("id")]
        return _MODEL_CACHE[self.cfg.base_url]

    def _candidates(self) -> list[str]:
        pinned = self.cfg.role_models.get(self.role) or ("" if self.cfg.model == "auto" else self.cfg.model)
        if pinned:
            return [pinned]
        live = self.live_models()
        order = [m for m in self.cfg.preference if m in live] + [m for m in live if m not in self.cfg.preference
                                                                  and "embed" not in m.lower()
                                                                  and "/" not in m]
        if self._avoid and len(order) > 1:          # skeptic on a different model than the modeler
            order = [m for m in order if m != self._avoid] + [self._avoid]
        if not order:
            raise LLMUnavailable(f"no chat model is live at {self.cfg.base_url} (live: {live})")
        return order

    def _resolve(self) -> str:
        if self.role in _ROLE_MODEL:
            return _ROLE_MODEL[self.role]
        self._order = self._candidates()
        _ROLE_MODEL[self.role] = self._order[0]
        return self._order[0]

    def _log(self, rec: dict) -> None:
        try:
            self.cfg.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.cfg.log_dir / f"{self.role}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
        except OSError:
            pass

    # ---- chat
    def chat(self, messages: list[dict], max_tokens: int | None = None, temperature: float | None = None) -> str:
        """Ask the models in preference order. Empty content caused by a reasoning-token limit moves to the
        next model immediately; only a network/HTTP failure is retried on the same model."""
        order = list(getattr(self, "_order", None) or [self.model])
        if self.model in order:
            order = [self.model] + [m for m in order if m != self.model]
        tried: list[str] = []
        received_response = False
        last_error = ""
        # Cached model lists can be stale. After one full pass, refresh the live list and try any new model once.
        for wave in range(2):
            for model in [m for m in order if m not in tried]:
                tried.append(model)
                for attempt in range(self.cfg.max_retries):
                    t0 = time.time()
                    limit = max_tokens or self.cfg.max_tokens
                    body = {"model": model, "messages": messages,
                            "temperature": self.cfg.temperature if temperature is None else temperature,
                            "max_tokens": limit, "seed": 7}
                    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "role": self.role, "model": model}
                    try:
                        data = self._request("/chat/completions", body)
                        received_response = True
                        msg = data["choices"][0]["message"]
                        text = msg.get("content") or ""
                        finish = data["choices"][0].get("finish_reason")
                        usage = data.get("usage") or {}
                        if not text.strip():
                            details = usage.get("completion_tokens_details") or {}
                            reasoning = int(details.get("reasoning_tokens") or 0)
                            last_error = (f"empty content (finish={finish!r}, "
                                          f"completion_tokens={usage.get('completion_tokens')}, "
                                          f"reasoning_tokens={reasoning}, max_tokens={limit})")
                            rec.update(ok=False, seconds=round(time.time() - t0, 1), usage=usage,
                                       finish=finish, error=last_error)
                            if os.environ.get("LLM_LOG_CONTENT") == "1":
                                rec.update(messages=messages, reply=text)
                            self._log(rec)
                            if finish == "length" or reasoning >= limit:
                                break                     # same prompt/limit will repeat: try the next model
                            time.sleep(min(30, 3 * 2 ** attempt))
                            continue
                        rec.update(ok=True, seconds=round(time.time() - t0, 1), usage=usage, finish=finish)
                        if os.environ.get("LLM_LOG_CONTENT") == "1":
                            rec.update(messages=messages, reply=text)
                        self._log(rec)
                        if model != self.model:              # remember the model that answered
                            self.model = _ROLE_MODEL[self.role] = model
                        return text
                    except urllib.error.HTTPError as e:
                        detail = e.read().decode(errors="replace")[:300]
                        rec.update(ok=False, seconds=round(time.time() - t0, 1), error=f"HTTP {e.code}: {detail}")
                        self._log(rec)
                        if e.code in (401, 403):
                            raise LLMUnavailable(f"VT ARC rejected the API key (HTTP {e.code})") from e
                        if e.code in (404, 400) and "model" in detail.lower():
                            break                             # this model is gone: try the next one
                        if e.code == 429:                     # our own concurrency limit: wait, same model
                            time.sleep(min(60, 5 * 2 ** attempt))
                            continue
                        if e.code in (500, 502, 503, 504):     # model overloaded or timed out: next model now
                            break
                        raise LLMError(f"HTTP {e.code} from VT ARC: {detail}") from e
                    except (urllib.error.URLError, TimeoutError, OSError, KeyError) as e:
                        rec.update(ok=False, seconds=round(time.time() - t0, 1),
                                   error=f"{type(e).__name__}: {e}")
                        self._log(rec)
                        last_error = f"{type(e).__name__}: {e}"
                        if isinstance(e, (TimeoutError,)) or "timed out" in str(e):
                            break                             # a slow model: do not wait for it again
                        time.sleep(min(30, 3 * 2 ** attempt))
            if wave == 0:
                # force a fresh /models lookup, then try models the cached order did not know about
                try:
                    _MODEL_CACHE.pop(self.cfg.base_url, None)
                    order = self._candidates()
                except LLMUnavailable:
                    break
        if received_response:
            raise LLMUnavailable(f"{self.role}: no usable reply from VT ARC after trying {tried}. "
                                 f"Last error: {last_error}")
        raise LLMUnavailable(f"{self.role}: no reply from VT ARC after trying {tried}")


class FakeLLM(_Base):
    """Scripted replies, for tests. `replies` is a list of strings (or callables taking the messages)."""

    def __init__(self, replies: list, role: str = "modeler", model: str = "fake"):
        self.replies, self.role, self.model = list(replies), role, model
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict], **kw) -> str:
        self.calls.append(messages)
        if not self.replies:
            raise LLMError("FakeLLM has no scripted reply left")
        r = self.replies.pop(0)
        return r(messages) if callable(r) else r


def client_for(role: str, avoid_model: str | None = None) -> LLMClient:
    return LLMClient(role, avoid_model=avoid_model)


def reset_model_cache() -> None:
    _MODEL_CACHE.clear()
    _ROLE_MODEL.clear()


Factory = Callable[[str], _Base]
