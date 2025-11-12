"""Utility tools available to the travel agent."""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict

import requests
from tavily import TavilyClient

logger = logging.getLogger(__name__)

ToolFunc = Callable[..., str]


def get_weather(city: str) -> str:
    """Query real-time weather information for a city."""

    url = f"https://wttr.in/{city}?format=j1"
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        current_condition = data["current_condition"][0]
        weather_desc = current_condition["weatherDesc"][0]["value"]
        temp_c = current_condition["temp_C"]
        return f"{city}当前天气：{weather_desc}，气温{temp_c}摄氏度"
    except requests.RequestException as exc:
        logger.error("查询天气失败: %s", exc)
        return f"错误：查询天气时遇到网络问题 - {exc}"
    except (KeyError, IndexError) as exc:
        logger.error("解析天气数据失败: %s", exc)
        return f"错误：解析天气数据失败，可能是城市名称无效 - {exc}"


def get_attraction(city: str, weather: str) -> str:
    """Recommend attractions based on the city and weather conditions."""

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置TAVILY_API_KEY。"

    tavily = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]

        formatted = [
            f"- {item['title']}: {item['content']}"
            for item in response.get("results", [])
        ]
        if not formatted:
            return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息：\n" + "\n".join(formatted)
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("执行 Tavily 搜索失败: %s", exc)
        return f"错误：执行Tavily搜索时出现问题 - {exc}"


TOOL_REGISTRY: Dict[str, ToolFunc] = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}

