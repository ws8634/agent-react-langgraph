#!/usr/bin/env python3
"""
Demo script for ReAct state graph execution engine.

This script demonstrates a complete ReAct cycle:
Thought -> Action -> Observation

Two scenarios are demonstrated:
1. Query requiring tool call (weather / calculator)
2. Query that can be answered directly (no tool needed)
"""

import json
from typing import Dict, Any

from src.state import AgentState, create_initial_state
from src.tools import ToolRegistry, get_default_registry
from src.react import create_react_graph


def get_weather(location: str = "北京") -> str:
    """模拟天气查询工具"""
    weather_data: Dict[str, Dict[str, Any]] = {
        "北京": {"temperature": "18°C", "condition": "晴", "humidity": "45%"},
        "上海": {"temperature": "22°C", "condition": "多云", "humidity": "60%"},
        "深圳": {"temperature": "26°C", "condition": "小雨", "humidity": "80%"},
    }
    data = weather_data.get(location, {"temperature": "20°C", "condition": "未知"})
    return f"{location}当前天气：温度 {data['temperature']}，{data.get('condition', '未知')}，湿度 {data.get('humidity', 'N/A')}"


def calculator(a: int, b: int, op: str = "+") -> str:
    """模拟计算器工具"""
    if op == "+":
        result = a + b
    elif op == "-":
        result = a - b
    elif op == "*":
        result = a * b
    elif op == "/":
        result = a / b if b != 0 else "Error: Division by zero"
    else:
        return f"Error: Unknown operation '{op}'"
    return f"计算结果：{a} {op} {b} = {result}"


def setup_tools(registry: ToolRegistry) -> None:
    """注册示例工具"""
    registry.register_func("get_weather", get_weather)
    registry.register_func("calculator", calculator)


def print_trajectory(state: AgentState) -> None:
    """打印执行轨迹"""
    print("\n" + "=" * 60)
    print("执行轨迹 (Trajectory)")
    print("=" * 60)

    steps = state.get("steps", [])
    for step in steps:
        print(f"\n[步骤 {step['step']}] 节点: {step['node_name']}")
        print("-" * 40)

        if step.get("thought"):
            print(f"💭 Thought: {step['thought']}")
        if step.get("action"):
            action = step["action"]
            print(f"⚡ Action:")
            print(f"   - needs_tool: {action.get('needs_tool', False)}")
            if action.get("tool_name"):
                print(f"   - tool_name: {action['tool_name']}")
            if action.get("tool_input"):
                print(f"   - tool_input: {json.dumps(action['tool_input'], ensure_ascii=False)}")
            if action.get("direct_answer"):
                print(f"   - direct_answer: {action['direct_answer']}")
        if step.get("observation"):
            print(f"👁️ Observation: {step['observation']}")

    print("\n" + "=" * 60)
    print("最终状态 (Final State)")
    print("=" * 60)
    print(f"用户查询: {state['user_query']}")
    print(f"当前节点: {state['current_node']}")
    print(f"是否完成: {state['is_complete']}")
    if state.get("error"):
        print(f"错误信息: {state['error']}")
    if state.get("observation"):
        print(f"最终观察: {state['observation']}")
    print("=" * 60)


def run_demo(query: str, registry: ToolRegistry, demo_name: str) -> AgentState:
    """运行单个演示"""
    print(f"\n{'#' * 60}")
    print(f"# {demo_name}")
    print(f"# 查询: {query}")
    print("#" * 60)

    graph = create_react_graph(tool_registry=registry)
    compiled_graph = graph.compile()

    initial_state = create_initial_state(query)
    final_state = compiled_graph.invoke(initial_state)

    print_trajectory(final_state)
    return final_state


def main() -> None:
    """主函数"""
    print("=" * 60)
    print("类 LangGraph 状态图执行引擎 - ReAct Demo")
    print("=" * 60)

    registry = get_default_registry()
    setup_tools(registry)

    print("\n已注册的工具:", registry.list_tools())

    run_demo(
        query="北京今天天气怎么样？",
        registry=registry,
        demo_name="场景1: 需要调用工具 (天气查询)",
    )

    run_demo(
        query="计算 15 + 27 等于多少？",
        registry=registry,
        demo_name="场景2: 需要调用工具 (计算器)",
    )

    run_demo(
        query="你好，介绍一下你自己。",
        registry=registry,
        demo_name="场景3: 无需调用工具 (直接回答)",
    )

    print("\n\n" + "=" * 60)
    print("所有演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
