"""Volcengine Batch API client — drop-in backend for local_llm_client.

Routes LLM calls through the Volcengine batch endpoint (`/batch/chat/completions`)
for lower cost at scale. Tracks token usage and elapsed time in thread-safe
global accumulators, matching the interface expected by test_volc_batch.py.
"""

import threading
import time
from typing import Dict, Optional, Tuple

from volcenginesdkarkruntime import Ark

# ── Thread-safe usage accumulators ──────────────────────────────────────
_usage_lock = threading.Lock()
_accum_usage: Dict[str, int] = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "calls": 0,
}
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
    """Reset accumulators and return the usage/elapsed snapshot."""
    global _accum_usage, _accum_elapsed
    with _usage_lock:
        snap_usage = dict(_accum_usage)
        snap_elapsed = _accum_elapsed
        _accum_usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "calls": 0,
        }
        _accum_elapsed = 0.0
    return snap_usage, snap_elapsed


async def batch_chat_completion(
    user_prompt: str,
    *,
    model: str,
    system_prompt: Optional[str] = None,
    max_tokens: int = 10000,
    temperature: float = 0.2,
    timeout: int = 86400,
    api_key: Optional[str] = None,
    request_id: str = "",
    enable_thinking: bool = False,
    return_usage: bool = False,
):
    """Async wrapper around the Volcengine batch chat completions endpoint.

    Uses the synchronous Ark client under the hood — this is intentionally
    sync inside async because callers go through ``asyncio.run()`` from
    ThreadPoolExecutor threads, where each thread owns its own event loop.
    """
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    client = Ark(
        api_key=api_key,
        timeout=timeout,
    )

    t_start = time.time()

    try:
        result = client.batch.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout,
        )
    except Exception:
        # Let the caller's error handling deal with it
        raise

    elapsed = time.time() - t_start

    # Extract content
    content = ""
    if result.choices and result.choices[0].message:
        content = result.choices[0].message.content or ""
    if "</think>" in content:
        content = content.split("</think>", 1)[-1].strip()

    # Extract usage
    usage_raw = result.usage
    call_usage = {
        "prompt_tokens": getattr(usage_raw, "prompt_tokens", 0) or 0,
        "completion_tokens": getattr(usage_raw, "completion_tokens", 0) or 0,
        "total_tokens": getattr(usage_raw, "total_tokens", 0) or 0,
    }

    # Accumulate
    global _accum_usage, _accum_elapsed
    with _usage_lock:
        for k in call_usage:
            _accum_usage[k] += call_usage[k]
        _accum_usage["calls"] += 1
        _accum_elapsed += elapsed

    if return_usage:
        return content, call_usage
    return content
