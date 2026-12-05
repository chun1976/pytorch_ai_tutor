#!/usr/bin/env python3
"""Step 22.1: tools — calculator, knowledge search, mock weather, memory wrappers.

Every tool is a plain function plus a schema; nothing here knows about the LLM.
"""
from __future__ import annotations

import ast
import operator
from typing import Any, Callable

from agent_core import ToolRegistry, ToolSpec

MAX_EXPRESSION = 200

_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
            ast.FloorDiv: operator.floordiv}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    """Safe arithmetic: AST whitelist, no names, no attribute access, no calls."""
    if len(expression) > MAX_EXPRESSION:
        raise ValueError("expression too long")
    tree = ast.parse(expression, mode="eval")
    value = _eval_node(tree)
    if value.is_integer():
        return str(int(value))
    return f"{value:.10g}"


WEATHER = {"beijing": "晴，18°C", "shanghai": "多云，21°C", "shenzhen": "阵雨，26°C"}
WEATHER_ALIASES = {"北京": "beijing", "上海": "shanghai", "深圳": "shenzhen"}


def weather(city: str) -> str:
    key = city.strip().lower()
    key = WEATHER_ALIASES.get(city.strip(), key)
    return WEATHER.get(key, f"没有 {city} 的天气数据")


def build_registry(knowledge: Any | None = None,
                   memory: Any | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="calculator", description="计算算术表达式（只支持 + - * / ** % // 与括号）",
        parameters={"expression": "算术表达式字符串"}, fn=calculator,
        required=("expression",)))

    if knowledge is not None:
        registry.register(ToolSpec(
            name="search_kb", description="在本地知识库中检索事实，返回带置信度的条目",
            parameters={"query": "检索词"}, fn=lambda query: knowledge.search_text(query),
            required=("query",)))

    registry.register(ToolSpec(
        name="weather", description="查询城市天气（演示用 mock）",
        parameters={"city": "城市名"}, fn=weather, required=("city",)))

    if memory is not None:
        registry.register(ToolSpec(
            name="remember", description="把一条长期记忆写入当前会话",
            parameters={"content": "要记住的内容", "category": "fact|episode|directive"},
            fn=lambda content, category="episode": memory.remember(content, category=category),
            required=("content",)))
        registry.register(ToolSpec(
            name="recall", description="从记忆中检索相关内容",
            parameters={"query": "检索词", "budget": "字符预算（可选）"},
            fn=lambda query, budget=800: memory.recall_text(query, budget=int(budget)),
            required=("query",)))
    return registry
