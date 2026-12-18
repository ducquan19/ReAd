import math

import torch
from transformers import CLIPVisionConfig, CLIPVisionModel

from adpo.attack import pgd_feature_attack
from adpo.encoders import FeatureFn
from adpo.losses import adversarial_nll, preference_loss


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
