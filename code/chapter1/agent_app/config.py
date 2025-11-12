"""Application configuration utilities."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


@dataclass
class AppConfig:
    """Configuration values required by the agent."""

    openai_api_key: str
    openai_base_url: str
    openai_model: str
    tavily_api_key: Optional[str] = None


def load_config(env_path: Optional[Path] = None) -> AppConfig:
    """Load configuration from a .env file and validate required fields."""

    if env_path is None:
        project_root = Path(__file__).resolve().parents[3]
        env_path = project_root / ".env"

    if not env_path.exists():
        raise FileNotFoundError(f"未找到 .env 文件: {env_path}")

    load_dotenv(env_path)

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_id = os.getenv("OPENAI_MODEL")
    tavily_key = os.getenv("TAVILY_API_KEY")

    missing = [
        name
        for name, value in {
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": base_url,
            "OPENAI_MODEL": model_id,
        }.items()
        if not value or value.startswith("your_")
    ]
    if missing:
        raise ValueError(f".env 配置缺失或无效: {', '.join(missing)}")

    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    return AppConfig(
        openai_api_key=api_key,
        openai_base_url=base_url,
        openai_model=model_id,
        tavily_api_key=tavily_key,
    )

