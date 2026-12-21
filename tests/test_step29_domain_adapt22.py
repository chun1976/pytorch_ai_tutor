#!/usr/bin/env python3
"""Step 29 (#22): frozen-base LoRA isolation, metrics and verifier smoke tests."""
from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

_STEP29 = Path(__file__).parent.parent / "step29"
if str(_STEP29) not in sys.path:
    sys.path.insert(0, str(_STEP29))

import domain_adapt22 as da  # noqa: E402
import verify_domain_adaptation22 as verify22  # noqa: E402


def _tiny_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = da.GPTConfig(d_model=32, n_heads=4, n_layers=2, n_kv_heads=2,
                       vocab_size=32, max_seq_len=32, ffn_hidden=64)
    return da.GPT(cfg)


def test_lora_injection_freezes_base_and_toggle_off_is_exact():
    model = _tiny_model(0)
    model.eval()
    ids = torch.randint(0, 32, (2, 12))
    with torch.no_grad():
        base_logits = model(ids)["logits"].clone()
    base_hash = da.base_state_sha256(model)

    torch.manual_seed(1)
    replaced = da.inject_lora(model, rank=4, alpha=8.0, dropout=0.1)
    assert replaced == 6                      # 2 layers x (W_q, W_k, W_v)
    for module in model.modules():
        if isinstance(module, da.LoRALinear):
            assert module.lora_A.weight.device == module.base.weight.device
            assert module.lora_B.weight.device == module.base.weight.device
            assert module.lora_A.weight.dtype == module.base.weight.dtype
            assert module.lora_B.weight.dtype == module.base.weight.dtype
    da.freeze_non_lora(model)
    trainable, total = da.count_parameters(model)
    assert trainable > 0 and total == sum(p.numel() for p in model.parameters())
    assert all("lora_" in n for n, p in model.named_parameters() if p.requires_grad)
    assert da.base_state_sha256(model) == base_hash

    da.set_adapter_enabled(model, False)
    with torch.no_grad():
        off = model(ids)["logits"]
    assert torch.equal(off, base_logits)
    da.set_adapter_enabled(model, True)
    with torch.no_grad():
        on = model(ids)["logits"]
    assert torch.allclose(on, base_logits)     # B initialised zero -> ON == OFF

    # make adapter active; OFF still exact base, ON differs
    for module in model.modules():
        if isinstance(module, da.LoRALinear):
            with torch.no_grad():
                module.lora_B.weight.fill_(0.1)
    da.set_adapter_enabled(model, False)
    with torch.no_grad():
        off2 = model(ids)["logits"]
    da.set_adapter_enabled(model, True)
    with torch.no_grad():
        on2 = model(ids)["logits"]
    assert torch.equal(off2, base_logits)
    assert not torch.allclose(on2, base_logits)


def test_lora_only_gradients_and_base_hash_stays_fixed():
    model = _tiny_model(0)
    ids = torch.randint(0, 32, (2, 12))
    base_hash = da.base_state_sha256(model)
    torch.manual_seed(2)
    da.inject_lora(model, rank=4, alpha=8.0, dropout=0.1)
    da.freeze_non_lora(model)
    params = da.trainable_parameters(model)
    opt = torch.optim.AdamW(params, lr=1e-3)
    out = model(ids, labels=ids)
    out["loss"].backward()
    for name, param in model.named_parameters():
        if "lora_" not in name:
            assert param.grad is None
    opt.step()
    assert da.base_state_sha256(model) == base_hash


def _blocks(*, domain_base=1.0, domain_kd=0.9, adapter_off_d=1.1,
            adapter_on_d=0.88, general_base=1.0, domain_kd_g=1.4,
            adapter_off_g=1.0, adapter_on_g=1.15):
    def b(value):
        return {seed: [value] * 4 for seed in (42, 43, 44)}
    return {
        "domain_base": {"domain_test": b(domain_base), "general_test": b(1.3)},
        "domain_kd": {"domain_test": b(domain_kd), "general_test": b(domain_kd_g)},
        "general_base": {"domain_test": b(1.2), "general_test": b(general_base)},
        "adapter_off": {"domain_test": b(adapter_off_d), "general_test": b(adapter_off_g)},
        "adapter_on": {"domain_test": b(adapter_on_d), "general_test": b(adapter_on_g)},
    }


def test_summarize_adapt22_confirmed_and_interference():
    summary = da.summarize_adapt22(_blocks(), gate_passed=True, rounds=100)
    assert summary["verdict"] == "confirmed"
    assert summary["benefit"]["passed"] is True
    assert summary["benefit"]["benefit"] == pytest.approx(0.625)
    assert summary["benefit"]["gap_reduction"] == pytest.approx(0.625)
    assert summary["benefit"]["gap_adapter_ci95"][0] == pytest.approx(0.15)
    assert summary["benefit"]["gap_adapter_ci95"][1] == pytest.approx(0.15)
    assert summary["retention"]["passed"] is True
    assert summary["retention"]["retention_ratio"] == pytest.approx(1.2)
    assert summary["retention"]["delta_replay_vs_base"] == \
        summary["retention"]["delta_adapter_vs_base"]
    assert summary["ppl"]["general_test"]["base_off"] == \
        summary["ppl"]["general_test"]["adapter_off"]
    assert summary["interference"]["general"]["classification"] == "positive_interference"
    assert summary["interference"]["general"]["delta"] == pytest.approx(0.15)
    assert summary["interference"]["domain_effect"]["delta"] == pytest.approx(-0.22)


def test_summarize_adapt22_partial_and_refuted_and_not_confirmed():
    partial = da.summarize_adapt22(_blocks(adapter_on_d=1.0), gate_passed=True, rounds=100)
    assert partial["verdict"] == "partial"
    assert partial["benefit"]["passed"] is True
    assert partial["retention"]["passed"] is False

    refuted = da.summarize_adapt22(_blocks(adapter_on_d=1.0, adapter_on_g=1.5),
                                   gate_passed=True, rounds=100)
    assert refuted["verdict"] == "refuted"

    not_conf = da.summarize_adapt22(_blocks(adapter_on_d=1.0, adapter_on_g=1.3),
                                    gate_passed=True, rounds=100)
    assert not_conf["verdict"] == "not_confirmed"

    gate_fail = da.summarize_adapt22(_blocks(), gate_passed=False, rounds=100)
    assert gate_fail["verdict"] == "manipulation_failed"


def _stage_result(stage: str, verdict: str) -> dict:
    diagnostic = stage in ("P1", "P2")
    return {
        "stage": stage,
        "verdict": verdict,
        "diagnostic_only": diagnostic,
        "final_verdict_applicable": not diagnostic,
        "manipulation": {
            "base_weight_drift": 0,
            "base_sha_before_after_equal": True,
            "only_lora_gradients": True,
            "adapter_off_equals_base": True,
            "adapter_off_max_logit_diff": 0.0,
            "adapter_off_vs_baseline_max_abs_diff": 1e-7,
            "errors": [],
        },
    }


def test_stage_gates_and_p2_configs_are_frozen():
    assert da.STAGE_SEEDS == {"P1": [42], "P2": [42], "P3": [42, 43, 44]}
    assert [(c["rank"], c["alpha"]) for c in da.P2_DIAGNOSTIC_CONFIGS] == \
        [(2, 4.0), (8, 16.0)]
    assert all(c["alpha"] / c["rank"] == 2.0 for c in da.P2_DIAGNOSTIC_CONFIGS)

    p1 = _stage_result("P1", "diagnostic_only")
    assert da.stage_passed(p1, "P1") is True
    assert da.stage_passed(p1, "P3") is False
    assert da.stage_passed({**p1, "final_verdict_applicable": True}, "P1") is False
    assert da.stage_passed({**p1, "verdict": "confirmed"}, "P1") is False
    assert da.stage_passed(_stage_result("P2", "diagnostic_only"), "P2") is True
    assert da.stage_passed(_stage_result("P3", "confirmed"), "P3") is True
    assert da.stage_passed(_stage_result("P3", "partial"), "P3") is True
    assert da.stage_passed(_stage_result("P3", "manipulation_failed"), "P3") is False
    bad = _stage_result("P3", "confirmed")
    bad["manipulation"]["adapter_off_equals_base"] = False
    assert da.manipulation_passed(bad) is False
    assert da.stage_passed(bad, "P3") is False


def test_kernel_imports_os_and_orchestrates_p1_p2_p3():
    src = (_STEP29 / "domain_adapt22_kernel.py").read_text(encoding="utf-8")
    compile(src, "domain_adapt22_kernel.py", "exec")
    assert "import os" in src
    for marker in ('run_stage("P1"', 'run_stage("P2"', 'run_stage("P3"'):
        assert marker in src
    assert "verify_domain_adaptation22.py" in src


def _make_main_fixture(tmp_path: Path):
    tok_path = _STEP29.parent / "step12" / "data" / "tokenizer.json"
    if not tok_path.exists():
        pytest.skip("requires step12 tokenizer.json")
    tok = da.BPETokenizer.load(tok_path)
    vocab = len(tok)
    text = ("the quick brown fox jumps over the lazy dog. " * 8).strip()
    paths = {
        "domain/train.txt": tmp_path / "domain_train.txt",
        "domain/dev.txt": tmp_path / "domain_dev.txt",
        "domain/test.txt": tmp_path / "domain_test.txt",
        "general/train.txt": tmp_path / "general_train.txt",
        "general/dev.txt": tmp_path / "general_dev.txt",
        "general/test.txt": tmp_path / "general_test.txt",
        "shared_train.txt": tmp_path / "shared_train.txt",
    }
    for key, path in paths.items():
        path.write_text("\n".join([text, text]) + "\n", encoding="utf-8")
    paths["shared_train.txt"].write_text(
        paths["domain/train.txt"].read_text(encoding="utf-8")
        + paths["general/train.txt"].read_text(encoding="utf-8"), encoding="utf-8")

    torch.manual_seed(42)
    base = da.distill.build_student(vocab, 42)
    base_payload = {"config": asdict(base.config), "model": base.state_dict()}
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    for seed in (42, 43, 44):
        torch.save(base_payload, base_dir / f"seed{seed}.pt")
    teacher_path = tmp_path / "teacher.pt"
    torch.save(base_payload, teacher_path)

    d_test = da.load_ids(tok, paths["domain/test.txt"])
    g_test = da.load_ids(tok, paths["general/test.txt"])
    d_dev = da.load_ids(tok, paths["domain/dev.txt"])
    seq_len = 8
    base.eval()
    off_d = da.eval_blocks(base, d_test, seq_len=seq_len, batch_size=2,
                           device=torch.device("cpu"))
    off_g = da.eval_blocks(base, g_test, seq_len=seq_len, batch_size=2,
                           device=torch.device("cpu"))
    dev_n = (len(d_dev) - 1) // seq_len
    arrays = {
        "gate/teacher/domain_dev": np.array([-1.0] * dev_n),
        **{f"gate/domain_base/seed{s}/domain_dev": np.array([0.0] * dev_n)
           for s in (42, 43, 44)},
    }
    for seed in (42, 43, 44):
        arrays[f"test/domain_base/seed{seed}/domain_test"] = np.array(off_d)
        arrays[f"test/domain_base/seed{seed}/general_test"] = np.array(off_g)
        arrays[f"test/domain_kd/seed{seed}/domain_test"] = np.array(
            [x - 0.05 for x in off_d])
        arrays[f"test/domain_kd/seed{seed}/general_test"] = np.array(
            [x + 0.1 for x in off_g])
        arrays[f"test/general_base/seed{seed}/domain_test"] = np.array(off_d)
        arrays[f"test/general_base/seed{seed}/general_test"] = np.array(off_g)
    baseline_path = tmp_path / "baseline.npz"
    np.savez_compressed(baseline_path, **arrays)
    return tok_path, paths, base_dir, teacher_path, baseline_path


def _run_main(tmp_path: Path, stage: str, tok_path: Path, paths: dict,
              base_dir: Path, teacher_path: Path, baseline_path: Path,
              *, rank: int = 4, alpha: float = 8.0,
              label: str | None = None) -> Path:
    out = tmp_path / f"result_{stage}_{label or 'main'}.json"
    cmd = [
        sys.executable, str(_STEP29 / "domain_adapt22.py"),
        "--base-dir", str(base_dir), "--teacher", str(teacher_path),
        "--tokenizer", str(tok_path),
        "--domain-train", str(paths["domain/train.txt"]),
        "--domain-dev", str(paths["domain/dev.txt"]),
        "--domain-test", str(paths["domain/test.txt"]),
        "--general-train", str(paths["general/train.txt"]),
        "--general-dev", str(paths["general/dev.txt"]),
        "--general-test", str(paths["general/test.txt"]),
        "--shared-train", str(paths["shared_train.txt"]),
        "--baseline-blocks", str(baseline_path),
        "--stage", stage,
        "--seeds", *[str(s) for s in da.STAGE_SEEDS[stage]],
        "--lora-rank", str(rank), "--lora-alpha", str(alpha),
        "--steps", "1", "--batch-size", "2", "--seq-len", "8",
        "--dev-every", "1", "--eval-batch-size", "2",
        "--device", "cpu", "--out", str(out),
        "--blocks-out", str(tmp_path / f"blocks_{stage}_{label or 'main'}.npz"),
        "--checkpoint-dir", str(tmp_path / f"ckpt_{stage}_{label or 'main'}"),
    ]
    if label:
        cmd += ["--diagnostic-label", label]
    proc = subprocess.run(cmd, cwd=str(_STEP29), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return out


def test_main_p1_and_p3_smoke_contract(tmp_path: Path):
    tok_path, paths, base_dir, teacher_path, baseline_path = \
        _make_main_fixture(tmp_path)
    p1_path = _run_main(tmp_path, "P1", tok_path, paths, base_dir,
                        teacher_path, baseline_path)
    p1 = json.loads(p1_path.read_text(encoding="utf-8"))
    assert p1["stage"] == "P1"
    assert p1["verdict"] == "diagnostic_only"
    assert p1["diagnostic_only"] is True
    assert p1["final_verdict_applicable"] is False
    assert da.stage_passed(p1, "P1") is True
    assert p1["manipulation"]["adapter_off_equals_base"] is True
    assert p1["lora"]["init_rng"]
    assert set(p1["data_sha256"]) == set(da.DATA_SHA_KEYS)
    assert all(v for v in p1["data_sha256"].values())
    assert len(p1["benefit"]["gap_adapter_ci95"]) == 2
    assert p1["benefit"]["gap_reduction"] == p1["benefit"]["benefit"]
    assert p1["retention"]["delta_replay_vs_base"] == \
        p1["retention"]["delta_adapter_vs_base"]
    assert p1["ppl"]["general_test"]["base_off"] == \
        p1["ppl"]["general_test"]["adapter_off"]
    assert p1["gate_reference"]["passed"] is True
    assert set(p1["gate_reference"]["per_seed_teacher_minus_baseline"]) == \
        {"42", "43", "44"}

    verified = verify22.verify_package(
        p1_path, tmp_path / "blocks_P1_main.npz", baseline_path,
        provenance_path=None, check_frozen_inputs=False,
    )
    assert verified["ok"], verified["errors"]
    strict = verify22.verify_package(
        p1_path, tmp_path / "blocks_P1_main.npz", baseline_path,
        provenance_path=None, check_frozen_inputs=True,
    )
    assert strict["ok"] is False
    assert any(e.startswith("frozen.") for e in strict["errors"])

    p2_path = _run_main(tmp_path, "P2", tok_path, paths, base_dir,
                        teacher_path, baseline_path,
                        rank=2, alpha=4.0, label="r2a4")
    p2 = json.loads(p2_path.read_text(encoding="utf-8"))
    assert p2["stage"] == "P2"
    assert p2["diagnostic_label"] == "r2a4"
    assert p2["lora"]["scale"] == 2.0
    assert p2["verdict"] == "diagnostic_only"
    assert p2["final_verdict_applicable"] is False
    assert da.stage_passed(p2, "P2") is True
    assert p2["diagnostic_summary_verdict"] is not None

    p3_path = _run_main(tmp_path, "P3", tok_path, paths, base_dir,
                        teacher_path, baseline_path)
    p3 = json.loads(p3_path.read_text(encoding="utf-8"))
    assert p3["stage"] == "P3"
    assert p3["diagnostic_only"] is False
    assert p3["final_verdict_applicable"] is True
    assert p3["verdict"] in ("confirmed", "partial", "refuted", "not_confirmed")
    assert da.stage_passed(p3, "P3") is True
    assert p3["seeds"] == [42, 43, 44]
    assert set(p3["base_checkpoints"]) == {"42", "43", "44"}


def test_train_lora_adapter_cpu_smoke():
    model = _tiny_model(0)
    teacher = _tiny_model(1).eval()
    ids = torch.randint(0, 32, (300,))
    dev_d = torch.randint(0, 32, (1 + 2 * 8,))
    dev_g = torch.randint(0, 32, (1 + 2 * 8,))
    base_hash = da.base_state_sha256(model)
    torch.manual_seed(3)
    da.inject_lora(model, rank=4, alpha=8.0, dropout=0.1)
    da.freeze_non_lora(model)
    curve, info = da.train_lora_adapter(
        model, teacher, ids, steps=2, batch_size=2, seq_len=8, lr=1e-3,
        alpha=0.5, temperature=2.0, seed=42, device=torch.device("cpu"),
        domain_dev_ids=dev_d, general_dev_ids=dev_g, dev_every=2,
        eval_batch_size=2,
    )
    assert len(curve) == 1 and curve[0]["step"] == 2
    assert curve[0]["domain_dev"]["blocks"] == 2
    assert curve[0]["general_dev"]["blocks"] == 2
    assert info["only_lora_gradients"] is True
    assert da.base_state_sha256(model) == base_hash


@pytest.mark.skipif(
    not (_STEP29 / "results" / "domain_adapt22.json").exists(),
    reason="requires archived #22 T4 artifacts",
)
def test_archived_domain_adapt22_artifacts_recompute_exactly():
    packages = [
        ("domain_adapt22.json", "domain_adapt22_blocks.npz",
         "domain_adapt22_provenance.json"),
    ]
    for result_name, blocks_name, prov_name in packages:
        result = verify22.verify_package(
            _STEP29 / "results" / result_name,
            _STEP29 / "results" / blocks_name,
            _STEP29 / "results" / "domain_replay_blocks.npz",
            _STEP29 / "results" / prov_name if prov_name else None,
            check_fingerprints=prov_name is not None,
            check_frozen_inputs=True,
        )
        assert result["ok"], (result_name, result["errors"])
    for name, blocks in (
        ("domain_adapt22_p1.json", "domain_adapt22_p1_blocks.npz"),
        ("domain_adapt22_p2_r2a4.json", "domain_adapt22_p2_r2a4_blocks.npz"),
        ("domain_adapt22_p2_r8a16.json", "domain_adapt22_p2_r8a16_blocks.npz"),
    ):
        payload = json.loads((_STEP29 / "results" / name).read_text(encoding="utf-8"))
        assert payload["verdict"] == "diagnostic_only"
        assert payload["final_verdict_applicable"] is False
        assert payload["manipulation"]["adapter_off_equals_base"] is True
        assert (_STEP29 / "results" / blocks).exists()
        assert bool(payload["gate_reference"]["passed"]) is True
        assert set(payload["gate_reference"]["per_seed_teacher_minus_baseline"]) == \
            {"42", "43", "44"}
