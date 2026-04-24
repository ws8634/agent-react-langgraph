# 类 LangGraph 状态图执行引擎

一个最小可运行的「类 LangGraph」状态图执行引擎，用于单轮 ReAct（Thought → Action → Observation）流程。

## 功能特性

- **图执行引擎**: 支持显式定义节点、有向边、条件边
- **ReAct 语义**: Thought → Action → Observation 完整循环
- **动态工具注册**: 按名称注册和调用工具，支持错误处理
- **状态追踪**: 完整记录每步的 Thought、Action、Observation 轨迹
- **可扩展设计**: LLM 接口预留扩展点，便于后续接入真实大模型

## 安装依赖

```bash
pip install -r requirements.txt
```

依赖说明:
- `typing_extensions>=4.0.0`: Python 3.8-3.10 版本需要，用于 `Required` 类型标记

## 运行 Demo

```bash
python demo.py
```

Demo 会演示三种场景：

1. **场景1: 需要调用工具（天气查询）**
   - 输入: "北京今天天气怎么样？"
   - 流程: Thought → Action（调用 get_weather）→ Observation

2. **场景2: 需要调用工具（计算器）**
   - 输入: "计算 15 + 27 等于多少？"
   - 流程: Thought → Action（调用 calculator）→ Observation

3. **场景3: 无需调用工具（直接回答）**
   - 输入: "你好，介绍一下你自己。"
   - 流程: Thought → Action（直接回答）→ 完成

## 模块结构

### 1. 状态模块 (`src/state.py`)

定义系统的状态数据结构：

- **`AgentState`**: 主状态 TypedDict，包含：
  - `user_query`: 用户原始查询
  - `current_node`: 当前执行节点
  - `thought`: 当前思考内容
  - `action_name`: 要调用的工具名
  - `action_input`: 工具调用参数
  - `observation`: 工具执行结果或直接回答
  - `steps`: 执行轨迹列表
  - `is_complete`: 是否完成标志
  - `error`: 错误信息

- **`StepRecord`**: 单步记录 TypedDict，用于轨迹追踪

- **辅助函数**:
  - `create_initial_state()`: 创建初始状态
  - `record_step()`: 记录执行步骤到轨迹

### 2. 图引擎模块 (`src/graph.py`)

实现状态图执行的核心逻辑：

- **`Node`**: 节点封装，包含名称和执行函数
- **`Edge`**: 固定有向边（Source → Target）
- **`ConditionalEdge`**: 条件边，根据状态决定下一跳
- **`StateGraph`**: 图构建器
  - `add_node()`: 添加节点
  - `add_edge()`: 添加固定边
  - `add_conditional_edges()`: 添加条件边
  - `set_entry_point()`: 设置入口节点
  - `set_finish_node()`: 设置终止节点
  - `compile()`: 编译为可执行图

- **`CompiledGraph`**: 编译后的可执行图
  - `invoke()`: 执行图，从入口到出口

### 3. 工具模块 (`src/tools.py`)

实现动态工具注册与执行：

- **`BaseTool`**: 工具抽象基类
  - `name`: 工具名称属性
  - `run()`: 执行方法

- **`SimpleTool`**: 简单工具封装，将函数包装为 Tool

- **`ToolRegistry`**: 工具注册表
  - `register()`: 注册 Tool 实例
  - `register_func()`: 直接注册函数
  - `get_tool()`: 获取工具
  - `execute()`: 执行工具调用
  - `list_tools()`: 列出所有已注册工具

- **异常类**:
  - `ToolError`: 工具错误基类
  - `UnknownToolError`: 未知工具错误
  - `ToolExecutionError`: 执行错误

### 4. ReAct 模块 (`src/react.py`)

实现 ReAct 语义节点与图构建：

- **`BaseLLMAdapter`**: LLM 适配器抽象基类（预留扩展点）
  - `generate_thought()`: 生成思考内容
  - `decide_action()`: 决定下一步动作

- **`MockLLMAdapter`**: 模拟 LLM 实现，用于演示
  - 根据关键词判断是否需要调用工具
  - 模拟生成 Thought 和 Action

- **`ReactNodes`**: ReAct 节点集合
  - `thought_node()`: 思考节点
  - `action_node()`: 动作节点
  - `observation_node()`: 观察节点

- **`should_continue()`**: 条件路由函数
  - 判断是调用工具还是直接完成

- **`create_react_graph()`**: 创建预定义的 ReAct 图

## 图结构说明

ReAct 图的节点与边定义：

```
┌──────────┐     ┌──────────┐
│  thought │ ──▶ │  action  │
└──────────┘     └─────┬────┘
                       │
         ┌─────────────┼─────────────┐
         ▼             ▼             ▼
    ┌──────────┐  ┌──────────┐  ┌──────────┐
    │use_tool  │  │  finish   │  │  (其他)  │
    │          │  │          │  │          │
    └─────┬────┘  └──────────┘  └──────────┘
          │
          ▼
    ┌──────────┐     ┌──────────┐
    │observation│ ──▶ │ __finish__│
    └──────────┘     └──────────┘
```

**节点说明**:
- `thought`: 生成思考内容
- `action`: 决定动作（调用工具 or 直接回答）
- `observation`: 执行工具并获取结果
- `__finish__`: 终止节点

**边说明**:
- `thought → action`: 固定边
- `action → ?`: 条件边
  - `use_tool`: 去 `observation` 节点
  - `finish`: 直接去 `__finish__`
- `observation → __finish__`: 固定边

## 扩展指南

### 接入真实 LLM

继承 `BaseLLMAdapter` 并实现两个方法：

```python
from src.react import BaseLLMAdapter
from src.state import AgentState

class RealLLMAdapter(BaseLLMAdapter):
    def __init__(self, model_name: str):
        self.model_name = model_name
    
    def generate_thought(self, state: AgentState) -> str:
        # 调用真实 LLM 生成思考
        query = state["user_query"]
        # ... 实现你的 LLM 调用逻辑
        return "思考内容..."
    
    def decide_action(self, state: AgentState) -> dict:
        # 调用真实 LLM 决定动作
        # 返回格式: {"needs_tool": bool, "tool_name": str, "tool_input": dict}
        # 或: {"needs_tool": False, "direct_answer": str}
        return {"needs_tool": False, "direct_answer": "回答"}
```

### 注册自定义工具

```python
from src.tools import ToolRegistry, SimpleTool

def my_tool(param1: str, param2: int) -> str:
    return f"执行结果: {param1}, {param2}"

registry = ToolRegistry()
registry.register_func("my_tool", my_tool)

# 或者继承 BaseTool
class MyTool(BaseTool):
    @property
    def name(self) -> str:
        return "my_tool"
    
    def run(self, **kwargs) -> ToolResult:
        # 实现工具逻辑
        return ToolResult(success=True, content="结果")

registry.register(MyTool())
```

### 自定义图结构

```python
from src.graph import StateGraph
from src.state import AgentState

def custom_node(state: AgentState) -> AgentState:
    # 自定义节点逻辑
    return {**state, "custom_field": "value"}

graph = StateGraph()
graph.add_node("custom", custom_node)
# ... 添加其他节点和边
graph.set_entry_point("custom")
graph.set_finish_node("__finish__")

compiled = graph.compile()
result = compiled.invoke(initial_state)
```

## 注意事项

1. **边匹配规则**: 自同一节点出发若存在多条可匹配边，当前实现为按边列表顺序取第一条命中的。`StateGraph` 按 `add_edge` / `add_conditional_edges` 的调用顺序维护 `edges` 列表，`_get_next_node` 遍历时返回第一个匹配的边的目标节点。

2. **条件边路由**: `add_conditional_edges` 的 `targets` 字典的键必须与 `condition` 函数的返回值完全匹配

3. **工具参数**: 工具调用的参数会以关键字参数传递，确保工具函数的参数名与 `tool_input` 字典的键一致

4. **错误处理**: 工具执行时的异常会被捕获并转换为 `ToolExecutionError`，不会静默吞错

5. **最大步数**: `invoke()` 方法默认最大步数为 50，防止无限循环

## License

MIT
