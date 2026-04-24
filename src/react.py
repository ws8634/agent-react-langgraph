import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from src.state import AgentState, record_step
from src.tools import ToolRegistry, get_default_registry


class BaseLLMAdapter(ABC):
    @abstractmethod
    def generate_thought(self, state: AgentState) -> str:
        pass

    @abstractmethod
    def decide_action(self, state: AgentState) -> Dict[str, Any]:
        pass


class MockLLMAdapter(BaseLLMAdapter):
    def __init__(self):
        self._call_count = 0

    def generate_thought(self, state: AgentState) -> str:
        query = state["user_query"]
        self._call_count += 1
        if "天气" in query or "weather" in query.lower():
            return "用户想查询天气信息，我需要调用天气查询工具来获取当前天气情况。"
        elif "计算" in query or "calculate" in query.lower() or "+" in query or "-" in query:
            return "用户需要进行计算，我应该调用计算器工具来执行数学运算。"
        else:
            return "这是一个简单的查询，我可以直接回答，不需要调用工具。"

    def decide_action(self, state: AgentState) -> Dict[str, Any]:
        query = state["user_query"]
        thought = state.get("thought", "")
        self._call_count += 1

        if "天气" in query or "weather" in query.lower() or "天气" in thought:
            return {
                "tool_name": "get_weather",
                "tool_input": {"location": "北京"},
                "needs_tool": True,
            }
        elif "计算" in query or "calculate" in query.lower() or "+" in query:
            import re
            match = re.search(r"(\d+)\s*[+]\s*(\d+)", query)
            if match:
                a, b = int(match.group(1)), int(match.group(2))
                return {
                    "tool_name": "calculator",
                    "tool_input": {"a": a, "b": b, "op": "+"},
                    "needs_tool": True,
                }
            return {
                "tool_name": "calculator",
                "tool_input": {"a": 1, "b": 1, "op": "+"},
                "needs_tool": True,
            }
        else:
            return {
                "tool_name": None,
                "tool_input": None,
                "needs_tool": False,
                "direct_answer": f"根据您的问题 '{query}'，我的回答是：这是一个不需要调用工具的简单查询。",
            }


@dataclass
class ReactNodes:
    llm_adapter: BaseLLMAdapter
    tool_registry: ToolRegistry

    def thought_node(self, state: AgentState) -> AgentState:
        thought = self.llm_adapter.generate_thought(state)
        new_state = {**state, "thought": thought}
        return record_step(new_state, node_name="thought", thought=thought)

    def action_node(self, state: AgentState) -> AgentState:
        action_decision = self.llm_adapter.decide_action(state)
        needs_tool = action_decision["needs_tool"]
        action_record: Dict[str, Any] = {
            "needs_tool": needs_tool,
        }

        if needs_tool:
            action_record["tool_name"] = action_decision["tool_name"]
            action_record["tool_input"] = action_decision["tool_input"]
            new_state = {
                **state,
                "needs_next_tool": True,
                "action_name": action_decision["tool_name"],
                "action_input": action_decision["tool_input"],
            }
        else:
            action_record["direct_answer"] = action_decision.get("direct_answer", "")
            new_state = {
                **state,
                "needs_next_tool": False,
                "observation": action_decision.get("direct_answer", ""),
            }

        return record_step(new_state, node_name="action", action=action_record)

    def observation_node(self, state: AgentState) -> AgentState:
        tool_name = state.get("action_name")
        tool_input = state.get("action_input") or {}

        if not tool_name:
            error_msg = "No tool name provided for observation"
            new_state = {**state, "error": error_msg}
            return record_step(new_state, node_name="observation", observation=error_msg)

        try:
            result = self.tool_registry.execute(tool_name, **tool_input)
            observation = result.content if result.success else f"[Error] {result.error}"
            action_record: Dict[str, Any] = {
                "needs_tool": True,
                "tool_name": tool_name,
                "tool_input": tool_input,
            }
            new_state = {**state, "observation": observation}
            return record_step(new_state, node_name="observation", action=action_record, observation=observation)
        except Exception as e:
            error_msg = f"Tool execution error: {str(e)}"
            new_state = {**state, "error": error_msg, "observation": error_msg}
            return record_step(new_state, node_name="observation", observation=error_msg)


def should_continue(state: AgentState) -> str:
    needs_next_tool = state.get("needs_next_tool")
    if needs_next_tool is True:
        return "use_tool"
    return "finish"


def create_react_graph(
    llm_adapter: Optional[BaseLLMAdapter] = None,
    tool_registry: Optional[ToolRegistry] = None,
) -> "StateGraph":
    from src.graph import StateGraph

    if llm_adapter is None:
        llm_adapter = MockLLMAdapter()
    if tool_registry is None:
        tool_registry = get_default_registry()

    react_nodes = ReactNodes(llm_adapter=llm_adapter, tool_registry=tool_registry)

    graph = StateGraph()

    graph.add_node("thought", react_nodes.thought_node)
    graph.add_node("action", react_nodes.action_node)
    graph.add_node("observation", react_nodes.observation_node)

    graph.set_finish_node("__finish__")

    graph.add_edge("thought", "action")
    graph.add_conditional_edges(
        source="action",
        condition=should_continue,
        targets={
            "use_tool": "observation",
            "finish": "__finish__",
        },
    )
    graph.add_edge("observation", "__finish__")

    graph.set_entry_point("thought")

    return graph
