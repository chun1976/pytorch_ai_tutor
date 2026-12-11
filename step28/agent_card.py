#!/usr/bin/env python3
"""Step 28: AgentCard — the only thing a peer is allowed to trust."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class AgentCard:
    name: str
    capabilities: list[str]
    endpoints: dict
    input_schema: dict
    cost_hint: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict) -> "AgentCard":
        for key in ("name", "capabilities", "endpoints", "input_schema"):
            if key not in payload:
                raise ValueError(f"invalid_arguments: missing '{key}'")
        if not isinstance(payload["capabilities"], list) or not payload["capabilities"]:
            raise ValueError("invalid_arguments: capabilities must be a non-empty list")
        if not isinstance(payload["endpoints"], dict) or "tasks" not in payload["endpoints"]:
            raise ValueError("invalid_arguments: endpoints.tasks is required")
        return cls(name=payload["name"], capabilities=list(payload["capabilities"]),
                   endpoints=dict(payload["endpoints"]),
                   input_schema=dict(payload["input_schema"]),
                   cost_hint=dict(payload.get("cost_hint", {})))

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def as_dict(self) -> dict:
        return {"name": self.name, "capabilities": self.capabilities,
                "endpoints": self.endpoints, "input_schema": self.input_schema,
                "cost_hint": self.cost_hint}
