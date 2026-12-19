#!/usr/bin/env python3
"""Step 27: online learning for knowledge objects — feedback, gate, promotion, rollback.

Scope: non-parametric versioned object updates. No model weights, no network, no LLM.
Persisted state is derived from an append-only ``events.jsonl`` log plus ``state.json``.
"""
from __future__ import annotations

import itertools
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from registry import KnowledgeObject, call, parse_version

OPS = ("+", "-", "*")
PLACEHOLDER = re.compile(r"\{([a-z])\}")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# Bounded rule synthesis from feedback
# ---------------------------------------------------------------------------
def enumerate_expression_trees(variables: tuple[str, ...] = ("a", "b", "c")):
    """Enumerate (tree, canonical_string) with each variable once and two binary ops."""
    seen: set[str] = set()
    for x, y, z in itertools.permutations(variables):
        for op1, op2 in itertools.product(OPS, repeat=2):
            for shape in ("left", "right"):
                if shape == "left":
                    tree = (x, op1, y, op2, z)
                    expr = f"(({{{x}}}{op1}{{{y}}}){op2}{{{z}}})"
                else:
                    tree = (x, op1, y, op2, z)
                    expr = f"({{{x}}}{op1}({{{y}}}{op2}{{{z}}}))"
                if expr in seen:
                    continue
                seen.add(expr)
                yield (shape, op1, op2), expr


def _eval_placeholder(expression: str, values: dict[str, float]):
    rendered = PLACEHOLDER.sub(lambda match: repr(values[match.group(1)]), expression)
    # Only digits, operators, spaces, parentheses are allowed here.
    if not re.fullmatch(r"[0-9eE.+\-*() ]+", rendered):
        raise ValueError(f"unsafe synthesized expression: {expression}")
    return eval(rendered, {"__builtins__": {}}, {})  # noqa: S307 - bounded arithmetic


def induce_candidate(feedback: list[dict]) -> dict:
    """Return the lexicographically first bounded expression matching all feedback.

    feedback rows: {"inputs": {"a": .., "b": .., "c": ..}, "expected": value}.
    """
    matches: list[str] = []
    for _shape, expression in enumerate_expression_trees():
        if all(
            abs(float(_eval_placeholder(expression, row["inputs"])) -
                float(row["expected"])) < 1e-9
            for row in feedback
        ):
            matches.append(expression)
    if not matches:
        return {"ok": False, "reason": "no_candidate", "matches": 0}
    matches.sort()
    return {"ok": True, "expression": matches[0], "matches": len(matches)}


def build_object_payload(name: str, version: str, expression: str) -> dict:
    parse_version(version)
    return {
        "name": name,
        "version": version,
        "signature": {
            "inputs": {"a": "number", "b": "number", "c": "number"},
            "outputs": {"value": "number"},
        },
        "steps": [{"tool": "calc", "args": {"expression": expression}}],
        "requires": ["calc"],
        # Output-numeric verifier; dynamic expected values are checked by tasks/gate.
        "verifier": {"tool": "calc", "args": {"expression": "{s0.value}+0"}},
    }


# ---------------------------------------------------------------------------
# Evaluation + gate
# ---------------------------------------------------------------------------
def score_object(obj: KnowledgeObject, tasks: list[dict], runtime) -> list[dict]:
    rows = []
    for task in tasks:
        result = call(obj, task["inputs"], runtime)
        actual = result.get("output", {}).get("value") if result["ok"] else None
        ok = int(result["ok"] and actual is not None and
                 abs(float(actual) - float(task["expected"])) < 1e-9)
        rows.append({"id": task["id"], "ok": ok, "expected": task["expected"],
                     "actual": actual})
    return rows


def _ok_vector(rows) -> list[int]:
    return [int(r["ok"]) if isinstance(r, dict) else int(r) for r in rows]


def paired_bootstrap(deltas: list[float], rounds: int = 2000,
                     seed: int = 42) -> tuple[float, float, float]:
    n = len(deltas)
    mean = sum(deltas) / n
    rng = random.Random(seed)
    boots = sorted(
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(rounds)
    )
    return (round(mean, 6), round(boots[int(0.025 * rounds)], 6),
            round(boots[int(0.975 * rounds)], 6))


def gate_decision(base_eval, cand_eval, base_guard, cand_guard,
                  rounds: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap CI on 40 held-out tasks + zero-regression guard."""
    b = _ok_vector(base_eval)
    c = _ok_vector(cand_eval)
    gb = _ok_vector(base_guard)
    gc = _ok_vector(cand_guard)
    if not (len(b) == len(c) and len(gb) == len(gc)):
        raise ValueError("paired vectors must have equal lengths")
    deltas = [c[i] - b[i] for i in range(len(b))]
    mean, ci_low, ci_high = paired_bootstrap(deltas, rounds=rounds, seed=seed)
    regressions = sum(1 for x, y in zip(gb, gc) if x == 1 and y == 0)
    accepted = bool(ci_low > 0 and regressions == 0)
    if regressions > 0:
        reason = "regression"
    elif ci_low <= 0:
        reason = "no_significant_gain"
    else:
        reason = "accepted"
    return {
        "accepted": accepted,
        "reason": reason,
        "eval": {
            "tasks": len(b), "base_rate": round(sum(b) / len(b), 3),
            "candidate_rate": round(sum(c) / len(c), 3),
            "delta": {"mean": mean, "ci95": [ci_low, ci_high]},
        },
        "guard": {
            "tasks": len(gb), "base_pass": sum(gb), "candidate_pass": sum(gc),
            "regressions": regressions,
        },
    }


# ---------------------------------------------------------------------------
# Persistent version state machine
# ---------------------------------------------------------------------------
class OnlineUpdateRegistry:
    """Append-only event log + materialized state for online object updates."""

    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.objects_dir = self.root / "objects"
        self.state_path = self.root / "state.json"
        self.events_path = self.root / "events.jsonl"
        self.objects_dir.mkdir(parents=True, exist_ok=True)
        if self.events_path.exists():
            self.state = self._replay_events()
            self._save_state()
        elif self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = self._empty_state()

    @staticmethod
    def _empty_state() -> dict:
        return {"current": {}, "versions": {}, "event_count": 0}

    def _entry(self, name: str, version: str) -> dict:
        try:
            return self.state["versions"][name][version]
        except KeyError as exc:
            raise KeyError(f"unknown object version: {name}@{version}") from exc

    def _append_event(self, event: dict) -> None:
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        self._apply_event(event)
        self._save_state()

    def _save_state(self) -> None:
        self.state_path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def _write_object(self, obj_payload: dict) -> Path:
        path = self.objects_dir / f"{obj_payload['name']}.v{obj_payload['version']}.json"
        path.write_text(json.dumps(obj_payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        return path

    def _apply_event(self, event: dict) -> None:
        kind = event["type"]
        name = event.get("name")
        version = event.get("version")
        if kind == "register":
            obj = event["object"]
            entries = self.state["versions"].setdefault(name, {})
            entries[version] = {
                "version": version,
                "status": "current" if event.get("initial") else "candidate",
                "promoted": bool(event.get("initial")),
                "gate": None,
            }
            if event.get("initial"):
                self.state["current"][name] = version
        elif kind == "gate":
            self._entry(name, version)["gate"] = event["gate"]
        elif kind == "promote":
            previous = event.get("previous")
            if previous and previous != version:
                self._entry(name, previous)["status"] = "superseded"
            entry = self._entry(name, version)
            entry["status"] = "current"
            entry["promoted"] = True
            self.state["current"][name] = version
        elif kind == "reject":
            entry = self._entry(name, version)
            entry["status"] = "rejected"
            entry["reason"] = event["reason"]
        elif kind == "rollback":
            self._entry(name, event["from"])["status"] = "rolled_back"
            self._entry(name, event["to"])["status"] = "current"
            self.state["current"][name] = event["to"]
        else:
            raise ValueError(f"unknown event type: {kind}")
        self.state["event_count"] = int(self.state.get("event_count", 0)) + 1

    def _replay_events(self) -> dict:
        state = self._empty_state()
        self.state = state
        for line in self.events_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event["type"] == "register":
                self._write_object(event["object"])
            self._apply_event(event)
        return state

    # ------------------------------------------------------------------ API
    @property
    def event_count(self) -> int:
        return int(self.state.get("event_count", 0))

    def current_version(self, name: str) -> str | None:
        return self.state["current"].get(name)

    def load_object(self, name: str, version: str) -> KnowledgeObject:
        path = self.objects_dir / f"{name}.v{version}.json"
        return KnowledgeObject.from_file(path)

    def register(self, obj_payload: dict, *, initial: bool = False) -> dict:
        name, version = obj_payload["name"], obj_payload["version"]
        parse_version(version)
        if version in self.state["versions"].get(name, {}):
            raise ValueError(f"already registered: {name}@{version}")
        if initial and self.state["current"].get(name):
            raise ValueError(f"{name} already has a current version")
        # Validate object schema via KnowledgeObject before mutating state.
        KnowledgeObject(
            name=name, version=version, signature=obj_payload["signature"],
            steps=obj_payload["steps"], requires=obj_payload.get("requires", []),
            verifier=obj_payload.get("verifier"),
        )
        self._write_object(obj_payload)
        event = {"type": "register", "name": name, "version": version,
                 "initial": bool(initial), "object": obj_payload, "at": _now()}
        self._append_event(event)
        return event

    def record_gate(self, name: str, version: str, gate: dict) -> dict:
        entry = self._entry(name, version)
        if entry["status"] != "candidate":
            raise ValueError(f"not a candidate: {name}@{version}")
        previous = self.state["current"].get(name)
        self._append_event({"type": "gate", "name": name, "version": version,
                            "gate": gate, "at": _now()})
        if gate["accepted"]:
            self._append_event({"type": "promote", "name": name, "version": version,
                                "previous": previous, "at": _now()})
            return {"accepted": True, "reason": gate["reason"],
                    "current": self.state["current"][name],
                    "events": self.event_count}
        self._append_event({"type": "reject", "name": name, "version": version,
                            "reason": gate["reason"], "at": _now()})
        return {"accepted": False, "reason": gate["reason"],
                "current": self.state["current"].get(name),
                "events": self.event_count}

    def rollback(self, name: str, target_version: str) -> dict:
        entry = self._entry(name, target_version)
        if not entry.get("promoted"):
            raise ValueError(f"{name}@{target_version} was never promoted")
        current = self.state["current"].get(name)
        if current == target_version:
            return {"changed": False, "current": current, "events": self.event_count}
        event = {"type": "rollback", "name": name, "from": current,
                 "to": target_version, "at": _now()}
        self._append_event(event)
        return {"changed": True, "current": self.state["current"][name],
                "from": current, "events": self.event_count}

    def events(self) -> list[dict]:
        if not self.events_path.exists():
            return []
        return [json.loads(line) for line in
                self.events_path.read_text(encoding="utf-8").splitlines() if line.strip()]
