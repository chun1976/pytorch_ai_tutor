#!/usr/bin/env python3
"""Step 27: knowledge objects — versioned, callable units (DLL semantics).

A knowledge object is a chain-of-thought trace that has been made *callable*:

    {
      "name": "sum_two_files",
      "version": "1.1.0",
      "signature": {"inputs": {"a": "path", "b": "path"},
                    "outputs": {"value": "number"}},
      "steps": [{"tool": "read_file", "args": {"path": "{a}"}},
                {"tool": "calc", "args": {"expression": "{s0.content}+{b}"}}],
      "requires": ["read_file", "calc"]
    }

Rules borrowed from DLLs:
  - a signature and a version are mandatory;
  - callers may pin a version; the registry resolves the highest compatible one;
  - calling is repeatable and side-effect free for the same inputs;
  - a failure inside the object never escapes as an exception.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_version(value: str) -> tuple[int, int, int]:
    match = SEMVER.match(value)
    if not match:
        raise ValueError(f"not semver: {value}")
    return tuple(int(part) for part in match.groups())  # type: ignore[return-value]


def satisfies(version: str, spec: str) -> bool:
    """Only ``exact`` and ``^major.minor`` are supported — enough for the course."""
    current = parse_version(version)
    if spec in ("", "*", None):
        return True
    if spec.startswith("^"):
        base = parse_version(spec[1:])
        return current[0] == base[0] and current >= base
    return current == parse_version(spec)


@dataclass
class KnowledgeObject:
    name: str
    version: str
    signature: dict
    steps: list[dict]
    requires: list[str] = field(default_factory=list)
    verifier: dict | None = None

    @classmethod
    def from_file(cls, path: Path) -> "KnowledgeObject":
        payload = json.loads(path.read_text(encoding="utf-8"))
        for key in ("name", "version", "signature", "steps"):
            if key not in payload:
                raise ValueError(f"{path.name}: missing '{key}'")
        parse_version(payload["version"])
        return cls(name=payload["name"], version=payload["version"],
                   signature=payload["signature"], steps=payload["steps"],
                   requires=payload.get("requires", []),
                   verifier=payload.get("verifier"))


class Registry:
    def __init__(self, directory: Path | str):
        self.directory = Path(directory)
        self.objects: dict[tuple[str, str], KnowledgeObject] = {}
        self.reload()

    def reload(self) -> None:
        self.objects.clear()
        for path in sorted(self.directory.glob("*.json")):
            obj = KnowledgeObject.from_file(path)
            self.objects[(obj.name, obj.version)] = obj

    def resolve(self, name: str, spec: str = "") -> KnowledgeObject:
        candidates = [obj for (obj_name, _), obj in self.objects.items() if obj_name == name]
        if not candidates:
            raise KeyError(f"unknown knowledge object: {name}")
        matching = [obj for obj in candidates if satisfies(obj.version, spec)]
        if not matching:
            raise KeyError(f"{name}: no version satisfies '{spec}'")
        return max(matching, key=lambda obj: parse_version(obj.version))


def _render(template: str, variables: dict) -> str:
    def replace(match: re.Match) -> str:
        return str(_lookup(variables, match.group(1)))
    return re.sub(r"\{([A-Za-z0-9_.]+)\}", replace, template)


def _lookup(variables: dict, dotted: str):
    current = variables
    for part in dotted.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            raise KeyError(f"missing variable: {dotted}")
    return current


def call(obj: KnowledgeObject, inputs: dict, runtime) -> dict:
    """Execute the object; never raises for object-level failures."""
    variables = {**inputs}
    trace = []
    for position, step in enumerate(obj.steps):
        tool = step["tool"]
        try:
            args = {key: _render(str(value), variables) for key, value in step["args"].items()}
        except KeyError as exc:
            return {"ok": False, "error": {"code": "invalid_arguments", "message": str(exc)},
                    "trace": trace, "object": obj.name, "version": obj.version}
        response = runtime.call(tool, args,
                                idempotency_key=f"{obj.name}-{obj.version}-{position}-{sorted(inputs.items())}")
        trace.append({"step": position, "tool": tool, "ok": response["ok"],
                      "error": (response["error"] or {}).get("code")})
        if not response["ok"]:
            return {"ok": False, "error": response["error"], "trace": trace,
                    "object": obj.name, "version": obj.version}
        variables[f"s{position}"] = response["result"]
        if "as" in step:
            variables[step["as"]] = response["result"]

    output = variables.get(f"s{len(obj.steps) - 1}", {})
    if obj.verifier:
        try:
            args = {key: _render(str(value), variables)
                    for key, value in obj.verifier.get("args", {}).items()}
            checked = runtime.call(obj.verifier["tool"], args)
        except KeyError as exc:
            return {"ok": False, "error": {"code": "internal", "message": str(exc)},
                    "trace": trace, "object": obj.name, "version": obj.version}
        if not checked["ok"]:
            return {"ok": False, "error": {"code": "verification_failed",
                                           "message": "verifier rejected the result"},
                    "trace": trace, "object": obj.name, "version": obj.version}
        expect = obj.verifier.get("expect")
        if expect and any(checked["result"].get(key) != value for key, value in expect.items()):
            return {"ok": False,
                    "error": {"code": "verification_failed",
                              "message": f"expected {expect}, got {checked['result']}"},
                    "trace": trace, "object": obj.name, "version": obj.version}
    return {"ok": True, "output": output, "trace": trace,
            "object": obj.name, "version": obj.version}
