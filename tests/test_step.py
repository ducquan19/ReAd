"""End-to-end check of one AdPO step on a tiny random TinyLLaVA stand-in."""
import copy
from types import SimpleNamespace

import pytest
import torch

from adpo.encoders import FeatureFn
from adpo.lvlm import TinyLLaVAAdapter
from adpo.train import adpo_step, lr_at
from tests.fake_tinyllava import FakeTinyLlava, prompt_builder


def _setup(seed=0):
    torch.manual_seed(seed)
    model = FakeTinyLlava()
    adapter = TinyLLaVAAdapter(model, prompt_builder=prompt_builder, max_new_tokens=6,
                               autocast_dtype=None)
    proj = torch.nn.Linear(32, 16, bias=False).requires_grad_(False)
    return model, adapter, FeatureFn("proj_cls", projection=proj)


CFG = SimpleNamespace(eps=4.0, pgd_steps=3, pgd_stepsize=1.0, beta=0.1, lam=1.0,
                      pref_loss="dpo", la_reduction="sum")
QS = ["What is the content of the image?", "Describe the image in detail.", "What does it show?"]


def test_batched_logps_match_single():
    torch.manual_seed(1)
    model, adapter, _ = _setup()
    x = torch.rand(3, 3, 32, 32)
    resp = [torch.tensor([5, 9, 2]), torch.tensor([7, 2]), torch.tensor([11, 12, 13, 14, 2])]
    with torch.no_grad():
        batch, n = adapter.response_logps(x, QS, resp)
        single = torch.cat([adapter.response_logps(x[i:i + 1], QS[i:i + 1], resp[i:i + 1])[0]
                            for i in range(3)])
    assert torch.allclose(batch, single, atol=1e-4), (batch, single)
    assert n.tolist() == [3, 2, 5]


def test_generate_is_left_padding_invariant():
    model, adapter, _ = _setup()
    x = torch.rand(3, 3, 32, 32)
    batch = adapter.generate(x, QS)
    single = [adapter.generate(x[i:i + 1], QS[i:i + 1])[0] for i in range(3)]
    for a, b in zip(batch, single):
        assert torch.equal(a, b)
        assert 1 <= a.numel() <= 6


def test_policy_equals_ref_at_init_gives_log2():
    model, adapter, f = _setup()
    loss, st = adpo_step(adapter, f, torch.rand(3, 3, 32, 32), QS,
                         SimpleNamespace(**{**vars(CFG), "lam": 0.0}))
    assert abs(st["L_P"] - 0.693147) < 1e-4  # h = 0 when policy == reference


def test_step_updates_only_policy_tower():
    model, adapter, f = _setup()
    ref_before = copy.deepcopy(adapter.ref_tower.state_dict())
    lm_before = copy.deepcopy(model.language_model.state_dict())
    pol_before = copy.deepcopy(adapter.policy_tower.state_dict())
    opt = torch.optim.AdamW(adapter.policy_tower.parameters(), lr=1e-3)
    loss, st = adpo_step(adapter, f, torch.rand(3, 3, 32, 32), QS, CFG)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in adapter.policy_tower.parameters()]
    assert any(g is not None and g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in model.language_model.parameters())
    assert all(p.grad is None for p in model.connector.parameters())
    assert all(p.grad is None for p in adapter.ref_tower.parameters())
    opt.step()
    assert all(torch.equal(v, adapter.ref_tower.state_dict()[k]) for k, v in ref_before.items())
    assert all(torch.equal(v, model.language_model.state_dict()[k]) for k, v in lm_before.items())
    assert any(not torch.equal(v, adapter.policy_tower.state_dict()[k]) for k, v in pol_before.items())
    # the vision tower in the model must still be the policy tower after use_tower swaps
    assert model.vision_tower._vision_tower is adapter.policy_tower
    for k in ("L_P", "L_A", "reward_acc", "frac_identical_pairs", "cos_adv_vs_orig"):
        assert k in st


def test_lr_schedule():
    assert lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert lr_at(9, 1.0, 10, 100) == pytest.approx(1.0)
    assert lr_at(100, 1.0, 10, 100) == pytest.approx(0.0, abs=1e-9)
