import sys
from typing import Any, Dict, List, Optional, TypedDict

if sys.version_info >= (3, 11):
    from typing import Required
else:
    from typing_extensions import Required


class StepRecord(TypedDict, total=False):
    step: Required[int]
    node_name: Required[str]
    thought: Optional[str]
    action: Optional[Dict[str, Any]]
    observation: Optional[str]
    timestamp: Optional[str]


class AgentState(TypedDict, total=False):
    user_query: Required[str]
    current_node: Required[str]
    thought: Optional[str]
    needs_next_tool: Optional[bool]
    action_name: Optional[str]
    action_input: Optional[Dict[str, Any]]
    observation: Optional[str]
    steps: Required[List[StepRecord]]
    is_complete: Required[bool]
    error: Optional[str]


def create_initial_state(user_query: str) -> AgentState:
    return AgentState(
        user_query=user_query,
        current_node="__start__",
        thought=None,
        needs_next_tool=None,
        action_name=None,
        action_input=None,
        observation=None,
        steps=[],
        is_complete=False,
        error=None,
    )


def record_step(
    state: AgentState,
    node_name: str,
    thought: Optional[str] = None,
    action: Optional[Dict[str, Any]] = None,
    observation: Optional[str] = None,
) -> AgentState:
    step_number = len(state["steps"]) + 1
    step_record: StepRecord = {
        "step": step_number,
        "node_name": node_name,
    }
    if thought is not None:
        step_record["thought"] = thought
    if action is not None:
        step_record["action"] = action
    if observation is not None:
        step_record["observation"] = observation

    return {**state, "steps": [*state["steps"], step_record]}
