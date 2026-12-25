"""Diagnostics for the preference-collapse analysis (ReAdPO T0).

Notation of readpo-t0-gradient-conflict-proof.md: u = beta * h,
h = r(y_w, x) - r(y_l, x_adv), g(y, x) = grad_theta log pi_theta(y | x).

pair_stats      cheap, every step: prefix overlap of y_w / y_l, p_t of y_w on x_adv, and the
                share of answer tokens where the PIO push-down outweighs the AIO pull-up
                (Prop. 4': lam * w_t < c, with c = -dL_P/dh, w_t = p_t for DFT).
gradient_probe  every --diag_every steps on a fixed image set, one sample at a time:
                rho = <g_adv, g_cl> / |g_adv|^2, |g_cl|, |g_adv|, cos(d_P, d_A) and
                |d_P| / (lam |d_A|), over the encoder parameters that receive gradients.
"""
from collections import Counter
from typing import Dict, List, Optional

import torch

from .attack import pgd_feature_attack
from .losses import adversarial_loss, preference_coef


def common_prefix(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(a.numel(), b.numel())
    if n == 0:
        return 0
    diff = (a[:n].cpu() != b[:n].cpu()).nonzero()
    return int(diff[0]) if diff.numel() else n


def token_f1(a: torch.Tensor, b: torch.Tensor) -> float:
    """Bag-of-tokens F1 between two answers: a cheap lexical similarity."""
    ca, cb = Counter(a.tolist()), Counter(b.tolist())
    common = sum((ca & cb).values())
    if common == 0:
        return 0.0
    p, r = common / b.numel(), common / a.numel()
    return 2 * p * r / (p + r)


@torch.no_grad()
def pair_stats(y_w: List[torch.Tensor], y_l: List[torch.Tensor],
               tok_w_adv: Optional[torch.Tensor], mask_w: Optional[torch.Tensor],
               pio_coef: Optional[torch.Tensor], cfg) -> Dict[str, float]:
    """tok_w_adv, mask_w: [B, T] token log-probs of y_w on x_adv and answer mask (None if
    lam == 0). pio_coef: [B] -dL_P/dh per sample (None without a preference loss)."""
    B = len(y_w)
    k = [common_prefix(a, b) for a, b in zip(y_w, y_l)]
    out = {"prefix_frac": sum(ki / max(1, a.numel()) for ki, a in zip(k, y_w)) / B,
           "tok_f1": sum(token_f1(a, b) for a, b in zip(y_w, y_l)) / B}
    if tok_w_adv is None:
        return out
    m = mask_w
    p = tok_w_adv.detach().float().exp()
    out["p_min_adv"] = torch.where(m, p, torch.ones_like(p)).min(-1).values.mean().item()
    out["p_mean_adv"] = ((p * m).sum(-1) / m.sum(-1).clamp(min=1)).mean().item()
    out["frac_tok_p_lt_0.1"] = ((p < 0.1) & m).sum().item() / max(1, m.sum().item())
    if pio_coef is not None:
        w = p if cfg.la_kind == "dft" else torch.ones_like(p)
        if cfg.la_reduction == "mean":
            w = w / m.sum(-1, keepdim=True).clamp(min=1)
        pos = m.long().cumsum(-1) - 1                         # index of the token in its answer
        shared = m & (pos < torch.tensor(k, device=m.device).unsqueeze(-1))
        conflict = shared & (cfg.lam * w < pio_coef.to(m.device).float().unsqueeze(-1))
        out["conflict_tok_frac"] = conflict.sum().item() / max(1, m.sum().item())
    return out


def _flat_grad(params, objective: torch.Tensor) -> torch.Tensor:
    for p in params:
        p.grad = None
    objective.backward()
    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).float().flatten()
                   for p in params])
    for p in params:
        p.grad = None
    return g


def gradient_probe(adapter, feature_fn, x01: torch.Tensor, questions: List[str], cfg,
                   seed: int = 0) -> Dict:
    """Per-sample gradient geometry of PIO and AIO. Leaves .grad of the policy tower at None
    and does not touch the global RNG (the attack uses a fixed seed, so probes at different
    steps see the same random start)."""
    device = adapter.device
    x01 = x01.to(device)
    params = [p for p in adapter.policy_tower.parameters() if p.requires_grad]
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        with torch.no_grad():
            target = feature_fn(adapter.ref_tower, x01)
        x_adv = pgd_feature_attack(feature_fn, adapter.policy_tower, x01, target,
                                   eps=cfg.eps / 255.0, steps=cfg.pgd_steps,
                                   stepsize=cfg.pgd_stepsize / 255.0)
    with torch.no_grad(), adapter.use_tower("policy"):
        y_w = adapter.generate(x01, questions)
        y_l = adapter.generate(x_adv, questions)

    use_pref = cfg.pref_loss != "none"
    rows = []
    for i in range(x01.shape[0]):
        xi, ai, qi = x01[i:i + 1], x_adv[i:i + 1], questions[i:i + 1]
        with adapter.use_tower("policy"):
            pw = adapter.response_logps(xi, qi, [y_w[i]])[0].sum()
            g_cl = _flat_grad(params, pw)
            pwa = adapter.response_logps(ai, qi, [y_w[i]])[0].sum()
            g_adv = _flat_grad(params, pwa)
            _, _, tok, m = adapter.response_logps(ai, qi, [y_w[i]], per_token=True)
            d_a = _flat_grad(params, -adversarial_loss(tok, m, cfg.la_kind, cfg.la_reduction))
            pl = adapter.response_logps(ai, qi, [y_l[i]])[0].sum()
            g_l = _flat_grad(params, pl)
        row = {"identical": bool(y_w[i].numel() == y_l[i].numel() and torch.equal(y_w[i], y_l[i])),
               "prefix_frac": common_prefix(y_w[i], y_l[i]) / max(1, y_w[i].numel()),
               "len_w": y_w[i].numel(), "len_l": y_l[i].numel(),
               "rho": (g_adv @ g_cl / (g_adv @ g_adv).clamp(min=1e-30)).item(),
               "norm_g_cl": g_cl.norm().item(), "norm_g_adv": g_adv.norm().item(),
               "norm_d_A": d_a.norm().item(),
               "p_min_adv": tok.detach()[m].exp().min().item()}
        if use_pref:
            with torch.no_grad(), adapter.use_tower("ref"):
                rw = adapter.response_logps(xi, qi, [y_w[i]])[0].sum()
                rl = adapter.response_logps(ai, qi, [y_l[i]])[0].sum()
            h = (pw.detach() - rw) - (pl.detach() - rl)
            c = preference_coef(h.reshape(1), cfg.beta, cfg.pref_loss).item()
            diff = g_cl - g_l                                   # d_P = c * diff
            dn = diff.norm()
            row.update(u=(cfg.beta * h).item(), pio_coef=c,
                       cos_dP_dA=(torch.sign(torch.tensor(c)) * (diff @ d_a)
                                  / (dn * d_a.norm()).clamp(min=1e-30)).item(),
                       ratio_dP_lam_dA=(abs(c) * dn / (cfg.lam * d_a.norm()).clamp(min=1e-30)).item()
                       if cfg.lam > 0 else float("nan"))
            del diff
        rows.append(row)
        del g_cl, g_adv, d_a, g_l
    keys = [k for k, v in rows[0].items() if isinstance(v, float)]
    summary = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    summary["n_identical"] = sum(r["identical"] for r in rows)
    return {"summary": summary, "rows": rows}
