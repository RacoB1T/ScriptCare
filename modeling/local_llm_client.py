import json
import logging
import os
import threading
import time
from typing import Dict, Optional, Tuple
from urllib import error, request

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.getenv(
    "LOCAL_LLM_BASE_URL", "https://api.deepseek.com"
)
DEFAULT_MODEL = os.getenv("LOCAL_LLM_MODEL", "deepseek-v4-flash")

RETRYABLE_CODES = {429, 502, 503, 504}
MAX_RETRIES = 3
RETRY_BACKOFF = [1, 2, 4]

# Thread-safe accumulators for token usage and call counts
_usage_lock = threading.Lock()
_accum_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
_accum_elapsed: float = 0.0


def get_usage() -> Dict[str, int]:
    """Return a snapshot of accumulated token usage since last reset."""
    with _usage_lock:
        return dict(_accum_usage)


def get_elapsed() -> float:
    """Return accumulated LLM call wall-clock time in seconds."""
    with _usage_lock:
        return _accum_elapsed


def reset_usage() -> Tuple[Dict[str, int], float]:
    """Reset accumulators and return the usage/elapsed snapshot.

    Returns (usage_dict, elapsed_seconds).
    """
    global _accum_usage, _accum_elapsed
    with _usage_lock:
        snap_usage = dict(_accum_usage)
        snap_elapsed = _accum_elapsed
        _accum_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "calls": 0}
        _accum_elapsed = 0.0
    return snap_usage, snap_elapsed


def _normalize_base_url(base_url: Optional[str]) -> str:
    resolved = (base_url or DEFAULT_BASE_URL).rstrip("/")
    if not resolved:
        raise ValueError("base_url cannot be empty")
    return resolved


def chat_completion(
    user_prompt: str,
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    system_prompt: Optional[str] = None,
    max_tokens: int = 10000,
    temperature: float = 0.2,
    timeout: int = 120,
    api_key: Optional[str] = None,
    request_id: str = "",
    enable_thinking: bool = False,
    return_usage: bool = False,
) -> str:
    if not user_prompt:
        raise ValueError("user_prompt cannot be empty")

    resolved_model = model or DEFAULT_MODEL
    endpoint = f"{_normalize_base_url(base_url)}/chat/completions"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    payload = {
        "model": resolved_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if enable_thinking:
        payload["enable_thinking"] = True

    resolved_api_key = (
        api_key or os.getenv("LOCAL_LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    )
    headers = {"Content-Type": "application/json"}
    if resolved_api_key:
        headers["Authorization"] = f"Bearer {resolved_api_key}"

    rid_prefix = f"[{request_id}] " if request_id else ""

    t_start = time.time()
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            req = request.Request(
                endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with request.urlopen(req, timeout=timeout) as response:
                response_body = response.read().decode("utf-8")
            break
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "length" in detail.lower() and "max_length" in detail.lower():
                if return_usage:
                    return "", {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                return ""
            if exc.code in RETRYABLE_CODES and attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF[attempt]
                logger.warning(
                    "%sHTTP %d (attempt %d/%d), retrying in %ds...",
                    rid_prefix, exc.code, attempt + 1, MAX_RETRIES + 1, wait,
                )
                time.sleep(wait)
                last_error = exc
                continue
            raise RuntimeError(
                f"Local LLM request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except error.URLError as exc:
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF[attempt]
                logger.warning(
                    "%sURLError (attempt %d/%d): %s, retrying in %ds...",
                    rid_prefix, attempt + 1, MAX_RETRIES + 1, exc.reason, wait,
                )
                time.sleep(wait)
                last_error = exc
                continue
            raise RuntimeError(
                f"Unable to reach LLM service at {endpoint}: {exc.reason}"
            ) from exc

    elapsed = time.time() - t_start

    try:
        parsed = json.loads(response_body)
        content = parsed["choices"][0]["message"]["content"]
        if "</think>" in content:
            content = content.split("</think>", 1)[-1].strip()

        # Extract usage
        usage_raw = parsed.get("usage", {})
        call_usage = {
            "prompt_tokens": usage_raw.get("prompt_tokens", 0),
            "completion_tokens": usage_raw.get("completion_tokens", 0),
            "total_tokens": usage_raw.get("total_tokens", 0),
        }

        # Always accumulate to global tracker
        global _accum_usage, _accum_elapsed
        with _usage_lock:
            _accum_usage["prompt_tokens"] += call_usage["prompt_tokens"]
            _accum_usage["completion_tokens"] += call_usage["completion_tokens"]
            _accum_usage["total_tokens"] += call_usage["total_tokens"]
            _accum_usage["calls"] += 1
            _accum_elapsed += elapsed

        if return_usage:
            return content, call_usage
        return content
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        preview = response_body[:500]
        raise RuntimeError(
            f"LLM returned unexpected response format: {preview}"
        ) from exc
