from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Union

from src.state import AgentState


NodeFunc = Callable[[AgentState], AgentState]
ConditionFunc = Callable[[AgentState], str]


@dataclass
class Node:
    name: str
    func: NodeFunc

    def execute(self, state: AgentState) -> AgentState:
        return self.func(state)


@dataclass
class Edge:
    source: str
    target: str


@dataclass
class ConditionalEdge:
    source: str
    condition: ConditionFunc
    targets: Dict[str, str] = field(default_factory=dict)

    def get_target(self, state: AgentState) -> str:
        result = self.condition(state)
        if result in self.targets:
            return self.targets[result]
        raise ValueError(f"Conditional edge returned unknown result: {result}")


AnyEdge = Union[Edge, ConditionalEdge]


@dataclass
class CompiledGraph:
    nodes: Dict[str, Node]
    edges: List[AnyEdge]
    entry_point: str
    exit_points: List[str]

    def _get_next_node(self, current_node: str, state: AgentState) -> Optional[str]:
        for edge in self.edges:
            if isinstance(edge, Edge) and edge.source == current_node:
                return edge.target
            if isinstance(edge, ConditionalEdge) and edge.source == current_node:
                return edge.get_target(state)
        return None

    def invoke(self, initial_state: AgentState, max_steps: int = 50) -> AgentState:
        state = {**initial_state, "current_node": self.entry_point}
        steps = 0

        while steps < max_steps:
            current_node_name = state["current_node"]

            if current_node_name in self.exit_points:
                state["is_complete"] = True
                break

            if current_node_name not in self.nodes:
                state["error"] = f"Unknown node: {current_node_name}"
                break

            node = self.nodes[current_node_name]
            state = node.execute(state)

            if state.get("error"):
                break

            next_node = self._get_next_node(current_node_name, state)
            if next_node is None:
                state["error"] = f"No edge from node: {current_node_name}"
                break

            state["current_node"] = next_node
            steps += 1

        if steps >= max_steps:
            state["error"] = f"Exceeded max steps ({max_steps})"

        return state


class StateGraph:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[AnyEdge] = []
        self._entry_point: Optional[str] = None
        self._exit_points: List[str] = []

    def add_node(self, name: str, func: NodeFunc) -> None:
        if name in self.nodes:
            raise ValueError(f"Node '{name}' already exists")
        self.nodes[name] = Node(name=name, func=func)

    def add_edge(self, source: str, target: str) -> None:
        if source not in self.nodes:
            raise ValueError(f"Source node '{source}' does not exist")
        if target not in self.nodes and target not in self._exit_points:
            raise ValueError(f"Target node '{target}' does not exist")
        self.edges.append(Edge(source=source, target=target))

    def add_conditional_edges(
        self,
        source: str,
        condition: ConditionFunc,
        targets: Dict[str, str],
    ) -> None:
        if source not in self.nodes:
            raise ValueError(f"Source node '{source}' does not exist")
        for result, target in targets.items():
            if target not in self.nodes and target not in self._exit_points:
                raise ValueError(f"Target node '{target}' for result '{result}' does not exist")
        self.edges.append(ConditionalEdge(source=source, condition=condition, targets=targets))

    def set_entry_point(self, name: str) -> None:
        if name not in self.nodes:
            raise ValueError(f"Entry point node '{name}' does not exist")
        self._entry_point = name

    def set_finish_node(self, name: str) -> None:
        if name not in self.nodes:
            self.add_node(name, lambda s: s)
        self._exit_points.append(name)

    def compile(self) -> CompiledGraph:
        if self._entry_point is None:
            raise ValueError("Entry point not set")
        if not self._exit_points:
            raise ValueError("No finish nodes set")
        return CompiledGraph(
            nodes=self.nodes.copy(),
            edges=self.edges.copy(),
            entry_point=self._entry_point,
            exit_points=self._exit_points.copy(),
        )
