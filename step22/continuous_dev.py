#!/usr/bin/env python3
"""Step 22.9: continuous development — version registry with an eval gate.

Minimal but real: a candidate is promoted only if its metric beats the current
version by a margin; every promotion and rollback is persisted so the decision
can be replayed.
"""
from __future__ import annotations

import json
import time
from pathlib import Path


class VersionRegistry:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.state = {"versions": [], "current": None}
        if self.path.exists():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))

    def register(self, version: str, metrics: dict, notes: str = "") -> dict:
        entry = {"version": version, "metrics": metrics, "notes": notes,
                 "created_at": _now(), "status": "candidate"}
        self.state["versions"] = [v for v in self.state["versions"] if v["version"] != version]
        self.state["versions"].append(entry)
        self.save()
        return entry

    def current(self) -> dict | None:
        if not self.state["current"]:
            return None
        return next(v for v in self.state["versions"] if v["version"] == self.state["current"])

    def gate(self, candidate: str, metric: str = "success_rate",
             min_delta: float = 0.01) -> dict:
        entry = self._get(candidate)
        baseline = self.current()
        if baseline is None:
            return self._decide(entry, True, "no baseline", None)
        delta = entry["metrics"].get(metric, 0.0) - baseline["metrics"].get(metric, 0.0)
        return self._decide(entry, delta >= min_delta,
                            f"delta={delta:+.4f} (min {min_delta})", delta)

    def rollback(self, version: str) -> dict:
        entry = self._get(version)
        for other in self.state["versions"]:
            if other["version"] == self.state["current"]:
                other["status"] = "rolled_back"
        entry["status"] = "current"
        self.state["current"] = version
        self.save()
        return {"current": version}

    def history(self) -> list[dict]:
        return sorted(self.state["versions"], key=lambda v: v["created_at"])

    # -- internals ---------------------------------------------------------
    def _get(self, version: str) -> dict:
        for entry in self.state["versions"]:
            if entry["version"] == version:
                return entry
        raise KeyError(f"unknown version: {version}")

    def _decide(self, entry: dict, accepted: bool, reason: str,
                delta: float | None) -> dict:
        entry["status"] = "current" if accepted else "rejected"
        entry["gate"] = {"accepted": accepted, "reason": reason, "delta": delta}
        if accepted:
            self.state["current"] = entry["version"]
        self.save()
        return {"version": entry["version"], "accepted": accepted, "reason": reason,
                "delta": delta}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
