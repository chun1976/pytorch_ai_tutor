#!/usr/bin/env python3
"""Step 29 (#22): frozen-base LoRA isolation, metrics and verifier smoke tests."""
from __future__ import annotations

import sys
from pathlib import Path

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
    assert summary["retention"]["passed"] is True
    assert summary["retention"]["retention_ratio"] == pytest.approx(1.2)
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
    result = verify22.verify_package(
        _STEP29 / "results" / "domain_adapt22.json",
        _STEP29 / "results" / "domain_adapt22_blocks.npz",
        _STEP29 / "results" / "domain_replay_blocks.npz",
        _STEP29 / "results" / "domain_adapt22_provenance.json",
    )
    assert result["ok"], result["errors"]
