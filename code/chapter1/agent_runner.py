"""Refactored agent workflow for chapter 1."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests
from dotenv import load_dotenv
from openai import OpenAI
from tavily import TavilyClient

AGENT_SYSTEM_PROMPT = """
你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 行动格式:
你的回答必须严格遵循以下格式。首先是你的思考过程，然后是你要执行的具体行动，每次回复只输出一对Thought-Action：
Thought: [这里是你的思考过程和下一步计划]
Action: [这里是你要调用的工具，格式为 function_name(arg_name="arg_value")]

# 任务完成:
当你收集到足够的信息，能够回答用户的最终问题时，你必须在`Action:`字段后使用 `finish(answer="...")` 来输出最终答案。

请开始吧！
"""

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@dataclass
class AppConfig:
    """Runtime configuration loaded from .env."""

    openai_api_key: str
    openai_base_url: str
    openai_model: str
    tavily_api_key: Optional[str] = None


def load_config() -> AppConfig:
    """Load and validate configuration from the project .env file."""

    project_root = Path(__file__).resolve().parents[2]
    env_path = project_root / ".env"
    if not env_path.exists():
        raise FileNotFoundError(f"未找到 .env 文件: {env_path}")

    load_dotenv(env_path)

    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    model_id = os.getenv("OPENAI_MODEL")
    tavily_key = os.getenv("TAVILY_API_KEY")

    missing_fields = [
        name
        for name, value in {
            "OPENAI_API_KEY": api_key,
            "OPENAI_BASE_URL": base_url,
            "OPENAI_MODEL": model_id,
        }.items()
        if not value or value.startswith("your_")
    ]
    if missing_fields:
        raise ValueError(f".env 配置缺失或无效: {', '.join(missing_fields)}")

    if tavily_key:
        os.environ["TAVILY_API_KEY"] = tavily_key

    return AppConfig(
        openai_api_key=api_key,
        openai_base_url=base_url,
        openai_model=model_id,
        tavily_api_key=tavily_key,
    )


def get_weather(city: str) -> str:
    """查询城市天气情况。"""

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
    """根据城市与天气推荐景点。"""

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "错误：未配置TAVILY_API_KEY。"

    tavily = TavilyClient(api_key=api_key)
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        response = tavily.search(query=query, search_depth="basic", include_answer=True)
        if response.get("answer"):
            return response["answer"]

        formatted_results = [
            f"- {result['title']}: {result['content']}"
            for result in response.get("results", [])
        ]
        if not formatted_results:
            return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息：\n" + "\n".join(formatted_results)
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("执行 Tavily 搜索失败: %s", exc)
        return f"错误：执行Tavily搜索时出现问题 - {exc}"


ToolFunc = Callable[..., str]
TOOL_REGISTRY: Dict[str, ToolFunc] = {
    "get_weather": get_weather,
    "get_attraction": get_attraction,
}


@dataclass
class ConversationState:
    """Track conversation history for the agent."""

    history: List[str] = field(default_factory=list)

    def add(self, entry: str) -> None:
        self.history.append(entry)

    def as_prompt(self) -> str:
        return "\n".join(self.history)


@dataclass
class AgentAction:
    name: str
    arguments: Dict[str, str]


class LLMClient:
    """Thin wrapper around OpenAI-compatible chat completion API."""

    def __init__(self, config: AppConfig):
        self._client = OpenAI(api_key=config.openai_api_key, base_url=config.openai_base_url)
        self._model = config.openai_model

    def generate(self, prompt: str) -> str:
        logger.info("调用大语言模型...")
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            stream=False,
        )
        answer = response.choices[0].message.content
        logger.info("模型响应成功")
        return answer


THOUGHT_ACTION_PATTERN = re.compile(
    r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)", re.DOTALL
)
ACTION_LINE_PATTERN = re.compile(r"Action:\s*(\w+)\((.*?)\)")
ARGUMENT_PATTERN = re.compile(r'(\w+)="([^"]*)"')


def extract_thought_action_block(output: str) -> str:
    """Extract the first valid Thought/Action block if extra text is returned."""

    match = THOUGHT_ACTION_PATTERN.search(output)
    return match.group(1).strip() if match else output.strip()


def parse_action(block: str) -> Optional[AgentAction]:
    """Parse Action line from LLM output."""

    match = ACTION_LINE_PATTERN.search(block)
    if not match:
        return None

    name, raw_args = match.group(1), match.group(2)
    arguments = {key: value for key, value in ARGUMENT_PATTERN.findall(raw_args)}
    return AgentAction(name=name, arguments=arguments)


def run_tool(action: AgentAction) -> str:
    """Execute registered tool based on action."""

    if action.name == "finish":
        return action.arguments.get("answer", "")

    tool = TOOL_REGISTRY.get(action.name)
    if not tool:
        return f"错误：未定义的工具 '{action.name}'"

    return tool(**action.arguments)


def run_agent(initial_prompt: str, max_steps: int = 5) -> str:
    """Run the agent loop and return the final answer."""

    config = load_config()
    client = LLMClient(config)
    state = ConversationState(history=[f"用户请求: {initial_prompt}"])

    for step in range(1, max_steps + 1):
        logger.info("=== 循环 %s ===", step)
        llm_output = client.generate(state.as_prompt())
        block = extract_thought_action_block(llm_output)
        logger.info("模型输出:\n%s", block)
        state.add(block)

        action = parse_action(block)
        if not action:
            raise ValueError("解析错误：模型输出中未找到 Action。")

        if action.name == "finish":
            answer = action.arguments.get("answer", "")
            logger.info("任务完成: %s", answer)
            return answer

        observation = run_tool(action)
        observation_entry = f"Observation: {observation}"
        logger.info(observation_entry)
        state.add(observation_entry)

    raise RuntimeError("达到最大循环次数仍未完成任务。")


def main() -> None:
    """CLI entry point."""

    default_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
    try:
        answer = run_agent(default_prompt)
        print(f"最终答案: {answer}")
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("运行失败: %s", exc)


if __name__ == "__main__":
    main()

