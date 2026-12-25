import math

import torch
from transformers import CLIPVisionConfig, CLIPVisionModel

from adpo.attack import pgd_feature_attack
from adpo.encoders import FeatureFn
from adpo.losses import adversarial_loss, adversarial_nll, preference_loss


def _tiny_clip():
    cfg = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                           num_attention_heads=4, image_size=32, patch_size=8)
    return CLIPVisionModel(cfg)


def test_pgd_respects_constraints_and_increases_loss():
    torch.manual_seed(0)
    m = _tiny_clip()
    f = FeatureFn("pooled")
    x = torch.rand(4, 3, 32, 32)
    with torch.no_grad():
        tgt = f(m, x)
    eps = 4 / 255
    x_adv = pgd_feature_attack(f, m, x, tgt, eps=eps, steps=10, stepsize=1 / 255)
    assert (x_adv - x).abs().max() <= eps + 1e-6
    assert x_adv.min() >= 0 and x_adv.max() <= 1
    with torch.no_grad():
        d_adv = ((f(m, x_adv) - tgt) ** 2).sum(1).mean()
        d_rnd = ((f(m, (x + torch.empty_like(x).uniform_(-eps, eps)).clamp(0, 1)) - tgt) ** 2).sum(1).mean()
    assert d_adv > d_rnd
    assert all(p.grad is None for p in m.parameters())  # attack must not touch param grads


def test_patch_feature_mode_runs():
    m = _tiny_clip()
    f = FeatureFn("patch", layer=-2)
    out = f(m, torch.rand(2, 3, 32, 32))
    assert out.shape == (2, 16 * 32)


def test_dpo_values():
    z = torch.zeros(3)
    loss, st = preference_loss(z, z, z, z, beta=0.1)
    assert abs(loss.item() - math.log(2)) < 1e-6 and st["reward_margin"] == 0
    pw, pl = torch.tensor([2.0]), torch.tensor([-1.0])
    loss, _ = preference_loss(pw, pl, torch.zeros(1), torch.zeros(1), beta=0.5)
    assert abs(loss.item() - (-math.log(1 / (1 + math.exp(-1.5))))) < 1e-6


def test_adversarial_nll_reductions():
    s = torch.tensor([-10.0, -4.0]); n = torch.tensor([5, 2])
    assert adversarial_nll(s, n, "sum").item() == 7.0
    assert adversarial_nll(s, n, "mean").item() == 2.0


def _toks():
    logp = torch.log(torch.tensor([[0.5, 0.25, 0.9], [0.1, 0.8, 0.3]]))
    mask = torch.tensor([[True, True, False], [True, True, True]])
    return (logp * mask).requires_grad_(True), mask


def test_adversarial_loss_sft_equals_nll():
    tok, mask = _toks()
    for r in ("sum", "mean"):
        ref = adversarial_nll((tok * mask).sum(-1), mask.sum(-1), r)
        assert torch.allclose(adversarial_loss(tok, mask, "sft", r), ref)


def test_adversarial_loss_dft_value_and_gradient():
    tok, mask = _toks()
    p = tok.detach().exp() * mask
    want = (-(p * tok.detach()).sum(-1)).mean()
    loss = adversarial_loss(tok, mask, "dft", "sum")
    assert torch.allclose(loss, want)
    loss.backward()
    # d/d logp_t = -sg(p_t) / B on answer tokens, 0 on padding (no gradient through the weight)
    assert torch.allclose(tok.grad, -p / 2)
    assert (tok.grad[~mask] == 0).all()
    # DFT down-weights unlikely tokens relative to SFT
    assert loss < adversarial_loss(tok.detach(), mask, "sft", "sum")


def test_preference_coef_matches_autograd():
    from adpo.losses import preference_coef
    for kind in ("dpo", "ipo"):
        h = torch.tensor([-30.0, -1.0, 0.0, 2.0], requires_grad=True)
        z = torch.zeros(4)
        loss, _ = preference_loss(h, z, z, z, beta=0.1, kind=kind)
        (g,) = torch.autograd.grad(loss * 4, h)           # undo the batch mean
        assert torch.allclose(preference_coef(h.detach(), 0.1, kind), -g, atol=1e-6)
    assert abs(preference_coef(torch.tensor([-1e4]), 0.1).item() - 0.1) < 1e-6  # saturates at beta


def test_pair_stats_prefix_and_conflict():
    from types import SimpleNamespace
    from adpo.diagnostics import pair_stats
    y_w, y_l = [torch.tensor([1, 2, 3])], [torch.tensor([1, 2, 9, 9])]
    # answer tokens sit after a 2-token prompt, as in response_logps
    p = torch.tensor([[1.0, 1.0, 0.9, 0.05, 0.5]])
    mask = torch.tensor([[False, False, True, True, True]])
    cfg = SimpleNamespace(la_kind="dft", la_reduction="sum", lam=1.0)
    st = pair_stats(y_w, y_l, p.log() * mask, mask, torch.tensor([0.08]), cfg)
    assert abs(st["prefix_frac"] - 2 / 3) < 1e-6
    assert abs(st["conflict_tok_frac"] - 1 / 3) < 1e-6      # only the shared token with p 0.05
    assert abs(st["p_min_adv"] - 0.05) < 1e-6 and abs(st["frac_tok_p_lt_0.1"] - 1 / 3) < 1e-6
    # SFT weights are 1 > beta: PIO never outweighs AIO
    st = pair_stats(y_w, y_l, p.log() * mask, mask, torch.tensor([0.08]),
                    SimpleNamespace(la_kind="sft", la_reduction="sum", lam=1.0))
    assert st["conflict_tok_frac"] == 0
