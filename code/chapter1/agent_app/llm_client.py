"""Wrapper around OpenAI-compatible chat completion API."""

from __future__ import annotations

import logging
from typing import List, Dict

from openai import OpenAI

try:  # pragma: no cover - import shim for script execution
    from .config import AppConfig
    from .prompt import AGENT_SYSTEM_PROMPT
except ImportError:  # Fallback when running as a standalone script
    from config import AppConfig  # type: ignore  # noqa: F401
    from prompt import AGENT_SYSTEM_PROMPT  # type: ignore  # noqa: F401

logger = logging.getLogger(__name__)


class LLMClient:
    """Thin wrapper for sending chat completions."""

    def __init__(self, config: AppConfig):
        self._client = OpenAI(
            api_key=config.openai_api_key,
            base_url=config.openai_base_url,
        )
        self._model = config.openai_model

    def generate(self, history: List[Dict[str, str]]) -> str:
        """Send conversation history to the model and return the response text."""

        messages = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, *history]
        logger.info("调用大语言模型...")
        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            stream=False,
        )
        logger.info("模型响应成功")
        return response.choices[0].message.content

