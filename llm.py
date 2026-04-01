"""LLM Client for Paper Analyst — supports regular + extended thinking."""

import time
import logging
from typing import Optional

import anthropic

logger = logging.getLogger(__name__)

BASE_URL = "http://localhost:8787"
API_KEY = "02f1817243ff4f13b258e5c9e9a769b0"

SONNET = "claude-sonnet-4-6"
OPUS = "claude-opus-4-6"


class LLMClient:
    def __init__(self, model: str = SONNET, max_retries: int = 10):
        self.model = model
        self.max_retries = max_retries
        self.client = anthropic.Anthropic(base_url=BASE_URL, api_key=API_KEY, timeout=120.0)
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def chat(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 1.0,
    ) -> str:
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": messages,
            "temperature": temperature,
        }
        if system:
            kwargs["system"] = system

        for attempt in range(self.max_retries):
            try:
                response = self.client.messages.create(**kwargs)
                self.total_input_tokens += response.usage.input_tokens
                self.total_output_tokens += response.usage.output_tokens
                text = ""
                for block in response.content:
                    if block.type == "text":
                        text += block.text
                return text
            except (anthropic.RateLimitError, anthropic.APIStatusError) as e:
                wait = min(2 ** attempt * 5, 120)
                logger.warning(f"API error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            except anthropic.APIConnectionError as e:
                wait = min(2 ** attempt * 5, 120)
                logger.warning(f"Connection error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)

        raise RuntimeError(f"LLM request failed after {self.max_retries} retries")

    def think(
        self,
        messages: list[dict],
        system: Optional[str] = None,
        max_tokens: int = 16000,
        thinking_budget: int = 10000,
    ) -> tuple[str, str]:
        """Extended thinking call. Returns (thinking_text, response_text)."""
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "thinking": {"type": "enabled", "budget_tokens": thinking_budget},
            "messages": messages,
            "betas": ["interleaved-thinking-2025-05-14"],
        }
        if system:
            kwargs["system"] = system

        for attempt in range(self.max_retries):
            try:
                response = self.client.beta.messages.create(**kwargs)
                self.total_input_tokens += response.usage.input_tokens
                self.total_output_tokens += response.usage.output_tokens
                thinking_text = ""
                response_text = ""
                for block in response.content:
                    if block.type == "thinking":
                        thinking_text += block.thinking
                    elif block.type == "text":
                        response_text += block.text
                return thinking_text, response_text
            except (anthropic.RateLimitError, anthropic.APIStatusError) as e:
                wait = min(2 ** attempt * 5, 120)
                logger.warning(f"API error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)
            except anthropic.APIConnectionError as e:
                wait = min(2 ** attempt * 5, 120)
                logger.warning(f"Connection error (attempt {attempt+1}): {e}. Retrying in {wait}s...")
                time.sleep(wait)

        raise RuntimeError(f"LLM think request failed after {self.max_retries} retries")
