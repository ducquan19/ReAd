"""AdPO training (unofficial re-implementation).

One optimisation step on a batch of clean images x:
  1. target   = phi_org(x)                                (frozen original encoder)
  2. x_adv    = PGD_10( max ||phi(x_adv) - target||^2 )   (Eq. 4, current encoder phi)
  3. y_w      = policy LVLM answer on x      (greedy, prompt from the 18 templates)
     y_l      = policy LVLM answer on x_adv  (same prompt)
  4. L_P      = DPO(  log pi(y_w|x) - log ref(y_w|x)  vs  log pi(y_l|x_adv) - log ref(y_l|x_adv) )
     L_A      = -log pi(y_w | x_adv)          (answer tokens only)
  5. loss     = L_P + lambda * L_A ; update phi only.

Paper settings (Sec. 4): ImageNet images without labels, eps in {2,4}/255,
10-step PGD, AdamW lr 1e-5 wd 1e-4, 2 epochs, batch 128, beta 0.1, lambda 1.
Unstated details are flagged as ASSUMPTION in the help strings and in
REPRODUCTION_NOTES.md.

Multi-GPU: launch with torchrun; each rank holds the full model and gradients of
the vision tower are all-reduced manually after each micro-batch accumulation.

Interruptions: rerun the same command to continue from ``out_dir/resume.pt`` (see resume.py).
"""
import argparse
import json
import math
import os
import random
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from .attack import pgd_feature_attack
from .encoders import FeatureFn
from .losses import adversarial_nll, preference_loss
from .prompts import sample_prompts
from .resume import (ResumableSampler, load_resume, run_signature, save_resume, step_seed,
                     stop_requested, trim_log)


# --------------------------------------------------------------------------- core
def adpo_step(adapter, feature_fn: FeatureFn, x01: torch.Tensor, questions: List[str],
              cfg) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute the AdPO loss for one micro-batch. Gradients flow only into the
    policy vision tower. Returns (loss, stats)."""
    device = adapter.device
    x01 = x01.to(device, non_blocking=True)

    with torch.no_grad():
        target = feature_fn(adapter.ref_tower, x01)
    x_adv = pgd_feature_attack(
        feature_fn, adapter.policy_tower, x01, target,
        eps=cfg.eps / 255.0, steps=cfg.pgd_steps, stepsize=cfg.pgd_stepsize / 255.0,
    )

    # online preference pairs from the current policy (Sec. 3.3)
    with adapter.use_tower("policy"):
        y_w = adapter.generate(x01, questions)
        y_l = adapter.generate(x_adv, questions)

    with adapter.use_tower("policy"):
        pol_w, n_w = adapter.response_logps(x01, questions, y_w)
        pol_l, _ = adapter.response_logps(x_adv, questions, y_l)
        pol_w_adv = None
        if cfg.lam > 0:
            pol_w_adv, _ = adapter.response_logps(x_adv, questions, y_w)
    with torch.no_grad(), adapter.use_tower("ref"):
        ref_w, _ = adapter.response_logps(x01, questions, y_w)
        ref_l, _ = adapter.response_logps(x_adv, questions, y_l)

    l_p, pstats = preference_loss(pol_w, pol_l, ref_w, ref_l, beta=cfg.beta, kind=cfg.pref_loss)
    l_a = adversarial_nll(pol_w_adv, n_w, cfg.la_reduction) if pol_w_adv is not None \
        else torch.zeros((), device=device)
    loss = l_p + cfg.lam * l_a

    with torch.no_grad():
        f_adv = feature_fn(adapter.policy_tower, x_adv)
        f_cln = feature_fn(adapter.policy_tower, x01)
        cos_adv = torch.nn.functional.cosine_similarity(f_adv, target, dim=1).mean().item()
        cos_cln = torch.nn.functional.cosine_similarity(f_cln, target, dim=1).mean().item()
    same = sum(int(a.numel() == b.numel() and torch.equal(a, b)) for a, b in zip(y_w, y_l))
    stats = {
        "loss": loss.item(), "L_P": l_p.item(), "L_A": l_a.item(),
        "cos_adv_vs_orig": cos_adv, "cos_clean_vs_orig": cos_cln,
        "len_w": sum(t.numel() for t in y_w) / len(y_w),
        "len_l": sum(t.numel() for t in y_l) / len(y_l),
        # fraction of pairs with identical answers: tracks how informative the
        # preference pairs remain as the encoder becomes robust
        "frac_identical_pairs": same / len(y_w),
        **pstats,
    }
    return loss, stats


# ---------------------------------------------------------------------- schedule
def lr_at(step: int, base_lr: float, warmup: int, total: int) -> float:
    """Linear warmup then cosine decay to 0 (same shape as FARE's cosine_lr)."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    e = step - warmup
    es = max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * e / es)) * base_lr


# ------------------------------------------------------------------------- main
def build_args(argv=None):
    ap = argparse.ArgumentParser("AdPO training (unofficial)")
    ap.add_argument("--model_path", required=True,
                    help="TinyLLaVA Factory checkpoint with CLIP ViT-L/14 + OpenELM-450M-Instruct")
    ap.add_argument("--base_clip", default="openai/clip-vit-large-patch14",
                    help="source of the frozen visual projection for the proj_cls attack feature")
    ap.add_argument("--conv_version", default="llama")
    ap.add_argument("--imagenet_train", required=True, help="ImageNet train folder (labels unused)")
    ap.add_argument("--max_images", type=int, default=None, help="subset for pilot runs")
    ap.add_argument("--out_dir", required=True)
    # attack (Eq. 4)
    ap.add_argument("--eps", type=float, default=2.0, help="l_inf radius in /255 units (paper: 2 or 4)")
    ap.add_argument("--pgd_steps", type=int, default=10, help="paper: 10")
    ap.add_argument("--pgd_stepsize", type=float, default=1.0,
                    help="in /255 units. ASSUMPTION: FARE's 1/255 (not stated in AdPO)")
    ap.add_argument("--attack_feature", default="proj_cls", choices=["proj_cls", "pooled", "patch"],
                    help="ASSUMPTION: projected CLS as in FARE (Eq. 4 says 'encoded features')")
    # objective (Eq. 5-7)
    ap.add_argument("--beta", type=float, default=0.1, help="paper: 0.1")
    ap.add_argument("--lam", type=float, default=1.0, help="paper: 1")
    ap.add_argument("--pref_loss", default="dpo", choices=["dpo", "ipo"])
    ap.add_argument("--la_reduction", default="sum", choices=["sum", "mean"],
                    help="Eq. 6 sums over answer tokens")
    # generation
    ap.add_argument("--prompt_mode", default="random", choices=["random", "fixed"],
                    help="ASSUMPTION: uniform choice among the 18 Appendix-B templates")
    ap.add_argument("--max_new_tokens", type=int, default=64, help="ASSUMPTION: not stated")
    # optimisation (Sec. 4)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=128, help="global batch (paper: 128)")
    ap.add_argument("--micro_batch", type=int, default=8, help="per-GPU micro-batch")
    ap.add_argument("--epochs", type=float, default=2.0, help="paper: 2")
    ap.add_argument("--warmup_frac", type=float, default=0.07,
                    help="ASSUMPTION: FARE's 7%% linear warmup + cosine decay")
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--grad_ckpt", type=int, default=0, help="gradient checkpointing in the LLM")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--resume_every", type=int, default=200,
                    help="overwrite out_dir/resume.pt every N steps")
    return ap.parse_args(argv)


def _init_dist():
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
        return rank, world
    return 0, 1


def _save(adapter, base_proj_weight, out_dir, tag):
    from .convert import hf_vision_to_openclip
    d = os.path.join(out_dir, tag)
    os.makedirs(d, exist_ok=True)
    sd = {k: v.detach().cpu() for k, v in adapter.policy_tower.state_dict().items()}
    torch.save(sd, os.path.join(d, "vision_tower_hf.pt"))
    torch.save(hf_vision_to_openclip(sd, base_proj_weight), os.path.join(d, "openclip_visual.pt"))


def load_adapter(args, device):
    """Load the proxy LVLM. Returns (adapter, attack feature fn, CLIP projection weight)."""
    from transformers import CLIPVisionModelWithProjection
    from tinyllava.model.load_model import load_pretrained_model
    from .lvlm import TinyLLaVAAdapter

    model, _, _, _ = load_pretrained_model(args.model_path, device=str(device))
    model.to(device)
    vt_cfg = model.vision_tower._vision_tower.config
    if not (vt_cfg.hidden_size == 1024 and vt_cfg.patch_size == 14 and vt_cfg.image_size == 224):
        raise ValueError(
            "AdPO trains CLIP ViT-L/14 @224 so the encoder transfers to LLaVA-1.5/OpenFlamingo. "
            f"Got hidden={vt_cfg.hidden_size} patch={vt_cfg.patch_size} img={vt_cfg.image_size}. "
            "The public TinyLLaVA-OpenELM-450M checkpoints use ViT-B/16; build one with "
            "scripts/build_tinyllava_vitl.sh first.")
    adapter = TinyLLaVAAdapter(model, conv_version=args.conv_version,
                               max_new_tokens=args.max_new_tokens,
                               autocast_dtype=torch.bfloat16 if args.bf16 else None,
                               grad_ckpt=bool(args.grad_ckpt))
    base = CLIPVisionModelWithProjection.from_pretrained(args.base_clip)
    projection = base.visual_projection.requires_grad_(False).to(device)
    feature_fn = FeatureFn(args.attack_feature, projection=projection)
    return adapter, feature_fn, projection.weight.detach().cpu()


def main(argv=None):
    args = build_args(argv)
    rank, world = _init_dist()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")

    from .data import UnlabeledImageFolder
    adapter, feature_fn, base_proj_w = load_adapter(args, device)

    ds = UnlabeledImageFolder(args.imagenet_train, max_images=args.max_images, seed=args.seed)
    sampler = ResumableSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
    dl = DataLoader(ds, batch_size=args.micro_batch, sampler=sampler, num_workers=args.num_workers,
                    drop_last=True, pin_memory=device.type == "cuda")

    assert args.batch_size % (args.micro_batch * world) == 0, "batch_size must be divisible by micro_batch*world"
    accum = args.batch_size // (args.micro_batch * world)
    total_steps = int(args.epochs * len(ds) / args.batch_size)
    warmup = int(args.warmup_frac * total_steps)

    params = [p for p in adapter.policy_tower.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    signature = run_signature(args, world, len(ds))
    step, epoch, batches_in_epoch, seconds = 0, 0, 0, 0.0
    ck = load_resume(args.out_dir, adapter.policy_tower, opt, signature)
    if ck is not None:
        step, epoch, batches_in_epoch = ck["step"], ck["epoch"], ck["batches_in_epoch"]
        seconds = ck["seconds"]
    log_path = os.path.join(args.out_dir, "log.jsonl")

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        trim_log(log_path, step)
        with open(os.path.join(args.out_dir, "args.json"), "w") as f:
            json.dump(vars(args) | {"total_steps": total_steps, "warmup": warmup, "accum": accum,
                                    "world": world, "n_images": len(ds)}, f, indent=2)
        print(f"images={len(ds)} total_steps={total_steps} warmup={warmup} accum={accum} world={world} "
              f"start_step={step}", flush=True)

    t0 = time.time() - seconds  # "sec" in the log counts training time over all jobs
    stopped = False
    sampler.set_epoch(epoch)
    sampler.start = batches_in_epoch * args.micro_batch
    it = iter(dl)
    adapter.policy_tower.train()
    while step < total_steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args.lr, warmup, total_steps)
        torch.manual_seed(step_seed(args.seed, rank, step))  # PGD random start
        rng = random.Random(step_seed(args.seed, rank, step))  # prompt choice
        opt.zero_grad(set_to_none=True)
        agg: Dict[str, float] = {}
        for _ in range(accum):
            try:
                x = next(it)
            except StopIteration:
                epoch, batches_in_epoch = epoch + 1, 0
                sampler.set_epoch(epoch)
                sampler.start = 0
                it = iter(dl)
                x = next(it)
            batches_in_epoch += 1
            questions = sample_prompts(x.shape[0], args.prompt_mode, rng)
            loss, stats = adpo_step(adapter, feature_fn, x, questions, args)
            (loss / accum).backward()
            for k, v in stats.items():
                agg[k] = agg.get(k, 0.0) + v / accum
        if world > 1:
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        opt.step()
        step += 1

        if rank == 0 and (step % args.log_every == 0 or step == 1):
            agg.update(step=step, lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1))
            print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in agg.items()}),
                  flush=True)
            with open(log_path, "a") as f:
                f.write(json.dumps(agg) + "\n")
        if rank == 0 and step % args.save_every == 0:
            _save(adapter, base_proj_w, args.out_dir, f"step_{step}")
        if rank == 0 and step == total_steps:
            _save(adapter, base_proj_w, args.out_dir, "final")
        stopped = step < total_steps and stop_requested(args.out_dir, rank, world, device)
        if rank == 0 and (stopped or step % args.resume_every == 0 or step == total_steps):
            save_resume(args.out_dir, adapter.policy_tower, opt, step, epoch, batches_in_epoch,
                        time.time() - t0, signature)
        if stopped:
            break

    if rank == 0:
        if stopped:
            os.remove(os.path.join(args.out_dir, "STOP"))
            print(f"stopped at step {step}/{total_steps}; rerun the same command to continue")
        else:
            open(os.path.join(args.out_dir, "DONE"), "w").close()
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
