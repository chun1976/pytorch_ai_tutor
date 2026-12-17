#!/usr/bin/env python3
"""Step 26: E5 multi-scope memory experiment stays fixed at 30 questions."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

_STEP26 = Path(__file__).parent.parent / "step26"
if str(_STEP26) not in sys.path:
    sys.path.insert(0, str(_STEP26))

import eval_multiscope  # noqa: E402


def test_e5_scenarios_are_fixed_30():
    facts = eval_multiscope.scenarios()
    assert len(facts) == 30
    assert len({fact["id"] for fact in facts}) == 30
    assert {scope: sum(1 for f in facts if f["scope"] == scope)
            for scope in eval_multiscope.SCOPES} == {"user": 10, "app": 10, "agent": 10}
    assert sum(1 for f in facts if f["update"] and not f.get("weak")) == 12
    assert sum(1 for f in facts if not f["update"] and not f.get("expire")) == 12
    assert sum(1 for f in facts if f.get("expire")) == 4
    assert sum(1 for f in facts if f.get("weak")) == 2
    for fact in facts:
        decoys = eval_multiscope.decoys_for(fact)
        assert len(decoys) == 2
        assert all(scope != fact["scope"] for scope, _ in decoys)


def test_e5_answer_check_matches_whole_token():
    assert eval_multiscope.answer_ok("alpha1", "project 1 uses framework alpha1") == 1
    assert eval_multiscope.answer_ok("alpha1", "project 10 uses framework alpha10") == 0
    assert eval_multiscope.answer_ok("unknown", "unknown") == 1
    assert eval_multiscope.answer_ok("unknown", "project 1 uses framework alpha1") == 0


def test_e5_run_reports_30_questions(tmp_path):
    out = tmp_path / "e5.json"
    subprocess.run([sys.executable, str(_STEP26 / "eval_multiscope.py"), "--out", str(out)],
                   check=True, cwd=str(_STEP26), capture_output=True, text=True)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["questions"] == 30
    assert payload["corpus_targets"] == 30 and payload["corpus_decoys"] == 60
    assert len(payload["rows"]) == 30
    for name in ("structured_scoped", "structured_unscoped", "flat"):
        assert 0.0 <= payload["accuracy"][name] <= 1.0
    for key in ("structured_scoped_minus_flat", "structured_scoped_minus_unscoped"):
        low, high = payload[key]["ci95"]
        assert low <= high
