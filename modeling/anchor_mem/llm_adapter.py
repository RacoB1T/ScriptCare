"""Adapts med project's chat_completion() to AnchorMem's infer() interface.

AnchorMem expects:  infer(messages: List[dict]) -> (str, dict, bool)
  where messages = [{"role": "system", "content": ...}, {"role": "user", "content": ...}]

med provides:       chat_completion(user_prompt, *, system_prompt, model, base_url, api_key) -> str
"""

from typing import Dict, List, Optional, Tuple


class MedLLMAdapter:
    """Wraps med project's chat_completion into AnchorMem-compatible LLM interface."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: Optional[str] = None,
        max_tokens: int = 4000,
        temperature: float = 0.0,
        timeout: int = 300,
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.global_config = None

    def infer(self, messages: List[Dict], **kwargs) -> Tuple[str, Dict, bool]:
        """Convert AnchorMem message format to chat_completion call.

        Returns (response_str, metadata_dict, cache_hit_bool).
        """
        import sys
        import os
        _modeling_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if _modeling_dir not in sys.path:
            sys.path.insert(0, _modeling_dir)
        from local_llm_client import chat_completion

        system_prompt = None
        user_prompt = None

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = content
            elif role == "user":
                user_prompt = content

        if not user_prompt and system_prompt:
            user_prompt = system_prompt
            system_prompt = None
        elif not user_prompt:
            user_prompt = ""

        max_tokens = kwargs.get("max_tokens", self.max_tokens)
        temperature = kwargs.get("temperature", self.temperature)

        response, usage = chat_completion(
            user_prompt=user_prompt,
            model=kwargs.get("model", self.model),
            base_url=kwargs.get("base_url", self.base_url),
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=self.timeout,
            api_key=self.api_key,
            return_usage=True,
        )

        metadata = {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "finish_reason": "stop",
        }

        return response, metadata, False
