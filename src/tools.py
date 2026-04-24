from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional


class ToolError(Exception):
    pass


class UnknownToolError(ToolError):
    pass


class ToolExecutionError(ToolError):
    pass


@dataclass
class ToolResult:
    success: bool
    content: str
    error: Optional[str] = None


class BaseTool(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def run(self, **kwargs: Any) -> ToolResult:
        pass


class SimpleTool(BaseTool):
    def __init__(self, name: str, func: Callable[..., str]):
        self._name = name
        self._func = func

    @property
    def name(self) -> str:
        return self._name

    def run(self, **kwargs: Any) -> ToolResult:
        try:
            result = self._func(**kwargs)
            return ToolResult(success=True, content=str(result))
        except Exception as e:
            return ToolResult(success=False, content="", error=str(e))


@dataclass
class ToolRegistry:
    _tools: Dict[str, BaseTool] = field(default_factory=dict)

    def register(self, tool: BaseTool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' already registered")
        self._tools[tool.name] = tool

    def register_func(self, name: str, func: Callable[..., str]) -> None:
        tool = SimpleTool(name=name, func=func)
        self.register(tool)

    def get_tool(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise UnknownToolError(f"Unknown tool: {name}")
        return self._tools[name]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def execute(self, tool_name: str, **kwargs: Any) -> ToolResult:
        try:
            tool = self.get_tool(tool_name)
            return tool.run(**kwargs)
        except UnknownToolError:
            raise
        except Exception as e:
            raise ToolExecutionError(f"Error executing tool '{tool_name}': {e}")


_default_registry: Optional[ToolRegistry] = None


def get_default_registry() -> ToolRegistry:
    global _default_registry
    if _default_registry is None:
        _default_registry = ToolRegistry()
    return _default_registry
