#!/usr/bin/env python3
"""Step 29: task set, skill gate, four arms and the four acceptance criteria."""
from __future__ import annotations

import sys
from pathlib import Path

_STEP29 = Path(__file__).parent.parent / "step29"
for folder in ("step29", "step25", "step26", "step27"):
    path = str(Path(__file__).parent.parent / folder)
    if path not in sys.path:
        sys.path.insert(0, path)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from arms import Agent  # noqa: E402
from distill import kd_loss, load_ids  # noqa: E402
from eval_suite import evaluate  # noqa: E402
from memory_store import MemoryStore  # noqa: E402
from capstone2_report import write_report  # noqa: E402
from skill_gate import build as build_skills  # noqa: E402
from task_set import build_tasks  # noqa: E402


def _seeded(tmp_path):
    memory = MemoryStore(tmp_path / "memory")
    for task in build_tasks():
        if "fact" in task:
            memory.write(scope="user", kind="fact", content=task["fact"],
                         reason="test", ttl_days=365, confidence=0.9)
    skills, gate = build_skills(tmp_path / "skills")
    return memory, skills, gate


def test_task_mix():
    tasks = build_tasks()
    assert len(tasks) == 40
    groups = {g: sum(1 for t in tasks if t["group"] == g) for g in ("memory", "skill", "both")}
    assert groups == {"memory": 10, "skill": 10, "both": 20}


def test_skill_gate_accepts_one_rejects_one(tmp_path):
    _, _, gate = _seeded(tmp_path)
    assert len(gate["accepted"]) == 1
    assert len(gate["rejected"]) == 1
    assert gate["accepted"][0]["passed"] == gate["accepted"][0]["total"]


def test_arms_attribute_improvements(tmp_path):
    memory, skills, _ = _seeded(tmp_path)
    tasks = build_tasks()
    memory_task = next(t for t in tasks if t["group"] == "memory")
    skill_task = next(t for t in tasks if t["group"] == "skill")

    assert Agent(memory=memory).answer(memory_task)["ok"] is True
    assert Agent().answer(memory_task)["ok"] is False
    assert Agent(skills=skills).answer(skill_task)["ok"] is True
    assert Agent().answer(skill_task)["ok"] is False


def test_four_criteria_pass(tmp_path):
    memory, skills, _ = _seeded(tmp_path)
    payload = evaluate(build_tasks(), memory, skills)
    _, _, gate = _seeded(tmp_path)
    result = write_report(tmp_path, payload, gate=gate)
    assert result["passed"], result["criteria"]
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "metrics.json").exists()


def test_kd_loss_is_token_mean_not_batchmean():
    """KL must average over B*T tokens, not only the batch dimension."""
    torch.manual_seed(0)
    student = torch.randn(2, 5, 7)
    teacher = torch.randn(2, 5, 7)
    got = kd_loss(student, teacher, temperature=2.0)
    log_t = F.log_softmax(teacher / 2.0, dim=-1)
    per_token = (log_t.exp() * (log_t - F.log_softmax(student / 2.0, dim=-1))).sum(-1)
    assert torch.allclose(got, per_token.mean() * 4.0)
    batchmean = F.kl_div(F.log_softmax(student / 2.0, dim=-1), log_t.exp(),
                         reduction="batchmean") * 4.0
    assert torch.allclose(got, batchmean / 5.0)


def test_load_ids_wraps_documents_with_bos_eos(tmp_path):
    class DummyTokenizer:
        _vocab = {"<bos>": 1, "<eos>": 2}
        def encode(self, text):
            return [5, 6] if text == "doc" else [7]

    path = tmp_path / "val.txt"
    path.write_text("doc\n\nother\n", encoding="utf-8")
    ids = load_ids(DummyTokenizer(), path)
    assert ids.tolist() == [1, 5, 6, 2, 1, 7, 2]
