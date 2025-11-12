"""Command-line entry point for the chapter 1 travel agent."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

try:  # pragma: no cover - support running as script
    from .config import AppConfig, load_config
    from .llm_client import LLMClient
    from .tools import TOOL_REGISTRY
except ImportError:
    import sys
    from pathlib import Path

    package_path = Path(__file__).resolve().parent
    if str(package_path) not in sys.path:
        sys.path.insert(0, str(package_path))

    from config import AppConfig, load_config  # type: ignore  # noqa: F401
    from llm_client import LLMClient  # type: ignore  # noqa: F401
    from tools import TOOL_REGISTRY  # type: ignore  # noqa: F401

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


@dataclass
class ConversationState:
    """Track the conversation between user and agent."""

    messages: List[Dict[str, str]] = field(default_factory=list)

    def add_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})


@dataclass
class AgentAction:
    name: str
    arguments: Dict[str, str]


THOUGHT_ACTION_PATTERN = re.compile(
    r"(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)",
    re.DOTALL,
)
ACTION_LINE_PATTERN = re.compile(r"Action:\s*(\w+)\((.*?)\)")
ARGUMENT_PATTERN = re.compile(r'(\w+)="([^"]*)"')


def extract_thought_action_block(output: str) -> str:
    match = THOUGHT_ACTION_PATTERN.search(output)
    return match.group(1).strip() if match else output.strip()


def parse_action(block: str) -> Optional[AgentAction]:
    match = ACTION_LINE_PATTERN.search(block)
    if not match:
        return None

    name, raw_args = match.group(1), match.group(2)
    arguments = {key: value for key, value in ARGUMENT_PATTERN.findall(raw_args)}
    return AgentAction(name=name, arguments=arguments)


def run_tool(action: AgentAction) -> str:
    if action.name == "finish":
        return action.arguments.get("answer", "")

    tool = TOOL_REGISTRY.get(action.name)
    if not tool:
        return f"错误：未定义的工具 '{action.name}'"

    return tool(**action.arguments)


def run_agent(prompt: str, max_steps: int = 5, config: Optional[AppConfig] = None) -> str:
    cfg = config or load_config()
    client = LLMClient(cfg)
    state = ConversationState(messages=[])
    state.add_user(prompt)

    for step in range(1, max_steps + 1):
        logger.info("=== 循环 %s ===", step)
        response_text = client.generate(state.messages)
        block = extract_thought_action_block(response_text)
        logger.info("模型输出:\n%s", block)
        state.add_assistant(block)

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
        state.add_user(observation_entry)

    raise RuntimeError("达到最大循环次数仍未完成任务。")


def main() -> None:
    default_prompt = "你好，请帮我查询一下今天北京的天气，然后根据天气推荐一个合适的旅游景点。"
    try:
        answer = run_agent(default_prompt)
        print(f"最终答案: {answer}")
    except Exception as exc:  # pylint: disable=broad-except
        logger.error("运行失败: %s", exc)


if __name__ == "__main__":
    main()

