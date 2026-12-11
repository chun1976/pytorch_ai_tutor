#!/usr/bin/env python3
"""Step 28: append-only event trace (JSONL), one line per decision."""
from __future__ import annotations

import json
import time
from pathlib import Path


class Trace:
    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields) -> None:
        record = {"ts": round(time.time(), 3), "event": event, **fields}
        if self.path:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
