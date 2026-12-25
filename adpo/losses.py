"""AdPO objective: L = L_PIO + lambda * L_AIO.

ICLR 2026 version: L_PIO is DPO (Eq. 5); L_AIO uses dynamic fine-tuning (Eq. 7), i.e.
each answer token's log-prob is weighted by its own stop-gradient probability.
The plain NLL of the arXiv v1 (``adversarial_nll``) is kept as the "SFT" ablation.
"""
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


def preference_coef(h: torch.Tensor, beta: float = 0.1, kind: str = "dpo") -> torch.Tensor:
    """-d loss_i / d h_i per sample: the weight PIO puts on g(y_w, x) - g(y_l, x_adv).

    For DPO this is beta * sigmoid(-beta h) in (0, beta); used by the diagnostics.
    """
    if kind == "dpo":
        return beta * torch.sigmoid(-beta * h)
    if kind == "ipo":
        return -2.0 * (h - 1.0 / (2.0 * beta))
    raise ValueError(f"unknown preference loss {kind}")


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


def adversarial_loss(tok_logp: torch.Tensor, mask: torch.Tensor, kind: str = "dft",
                     reduction: str = "sum") -> torch.Tensor:
    """Adversarial image optimisation L_AIO on y_w given x_adv.

    tok_logp, mask: [B, T] token log-probs of y_w (0 outside the answer) and answer mask.
    kind="dft": -sum_t sg(p_t) * log p_t   (ICLR Eq. 7, dynamic fine-tuning)
    kind="sft": -sum_t log p_t             (arXiv Eq. 6 / ICLR Table 12 ablation)
    reduction="mean" divides each sample by its answer length; the batch is averaged.
    """
    m = mask.to(tok_logp.dtype)
    if kind == "dft":
        w = tok_logp.detach().exp() * m
    elif kind == "sft":
        w = m
    else:
        raise ValueError(f"unknown L_A kind {kind}")
    return adversarial_nll((w * tok_logp).sum(-1), mask.sum(-1), reduction)
