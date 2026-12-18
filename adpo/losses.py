"""AdPO objective: L = L_P + lambda * L_A (Eq. 5-7)."""
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def preference_loss(
    policy_w: torch.Tensor, policy_l: torch.Tensor,
    ref_w: torch.Tensor, ref_l: torch.Tensor,
    beta: float = 0.1, kind: str = "dpo",
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Preferred image optimisation L_P (Eq. 5).

    policy_w = log pi_theta(y_w | x_clean, prompt), summed over answer tokens
    policy_l = log pi_theta(y_l | x_adv,   prompt)
    ref_*    = same under the frozen reference (original encoder).
    ``kind="ipo"`` is provided because the paper's Table 3 reports IPO as a variant.
    """
    h = (policy_w - ref_w) - (policy_l - ref_l)
    if kind == "dpo":
        loss = -F.logsigmoid(beta * h)
    elif kind == "ipo":
        loss = (h - 1.0 / (2.0 * beta)) ** 2
    else:
        raise ValueError(f"unknown preference loss {kind}")
    with torch.no_grad():
        stats = {
            "reward_margin": (beta * h).mean().item(),
            "reward_acc": (h > 0).float().mean().item(),
            "reward_w": (beta * (policy_w - ref_w)).mean().item(),
            "reward_l": (beta * (policy_l - ref_l)).mean().item(),
        }
    return loss.mean(), stats


def adversarial_nll(sum_logp_w_adv: torch.Tensor, n_tokens: torch.Tensor,
                    reduction: str = "sum") -> torch.Tensor:
    """Adversarial image optimisation L_A (Eq. 6): -sum_t log pi(y_w^t | x_adv, ...).

    Eq. 6 sums over the T answer tokens; ``reduction="mean"`` divides by T per sample
    (a common alternative, offered for ablation). The batch is always averaged.
    """
    if reduction == "sum":
        per_sample = -sum_logp_w_adv
    elif reduction == "mean":
        per_sample = -sum_logp_w_adv / n_tokens.clamp(min=1)
    else:
        raise ValueError(reduction)
    return per_sample.mean()
