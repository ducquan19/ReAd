"""PGD used to build x_adv during training (AdPO Eq. 4).

This is a port of FARE's ``train/pgd_train.py`` (RobustVLM repo): l_inf PGD with
momentum 0.9 on sign-normalised gradients, uniform random start in the eps-ball,
and clamping to [0, 1]. FARE uses step size 1/255 and 10 iterations; AdPO states
"10-step PGD under the l_inf norm" and does not give the step size, so we keep
FARE's 1/255.
"""
from typing import Callable

import torch


def pgd_feature_attack(
    feature_fn: Callable,
    model: torch.nn.Module,
    x01: torch.Tensor,
    target_features: torch.Tensor,
    eps: float,
    steps: int = 10,
    stepsize: float = 1.0 / 255,
    momentum: float = 0.9,
    random_start: bool = True,
) -> torch.Tensor:
    """Maximise mean_i || f(x_i + d_i) - target_i ||_2^2 s.t. ||d||_inf <= eps.

    ``model`` is put in eval mode for the attack and its previous mode restored.
    Returns a detached adversarial batch in [0, 1].
    """
    assert x01.min() >= -1e-6 and x01.max() <= 1 + 1e-6, "images must be in [0,1]"
    was_training = model.training
    model.eval()
    x01 = x01.detach()
    target = target_features.detach().float()

    if random_start:
        delta = torch.empty_like(x01).uniform_(-eps, eps)
        delta = torch.clamp(x01 + delta, 0, 1) - x01
    else:
        delta = torch.zeros_like(x01)
    velocity = torch.zeros_like(x01)

    for _ in range(steps):
        delta.requires_grad_(True)
        with torch.enable_grad():
            feats = feature_fn(model, x01 + delta)
            loss = ((feats - target) ** 2).sum(dim=1).mean()
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            grad = torch.nan_to_num(grad)
            velocity = momentum * velocity + grad.sign()
            velocity = velocity.sign()
            delta = delta + stepsize * velocity
            delta = torch.clamp(delta, -eps, eps)
            delta = torch.clamp(x01 + delta, 0, 1) - x01
        delta = delta.detach()

    model.train(was_training)
    return (x01 + delta).detach()
