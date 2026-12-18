"""GPU check with the real proxy checkpoint (run from the repo root, see slurm/smoke.sbatch).

  python -m scripts.smoke_real --model_path CKPT --imagenet_train DIR [--micro_batch 8]

Checks what the CPU unit tests cannot: batched generation and scoring under CUDA bf16, the
export to open_clip, memory, and the time per step. Exits with an error if a check fails.
Also read the printed answers: y_w should describe the image, y_l should differ from it.
"""
import argparse
import math
import time

import torch

from adpo.convert import hf_vision_to_openclip
from adpo.data import UnlabeledImageFolder
from adpo.prompts import ADPO_PROMPTS
from adpo.train import adpo_step, build_args, load_adapter

ap = argparse.ArgumentParser()
ap.add_argument("--model_path", required=True)
ap.add_argument("--imagenet_train", required=True)
ap.add_argument("--micro_batch", type=int, default=8)
ap.add_argument("--eps", type=float, default=2)
a = ap.parse_args()
args = build_args(["--model_path", a.model_path, "--imagenet_train", a.imagenet_train, "--out_dir",
                   "unused", "--eps", str(a.eps), "--grad_ckpt", "1"])
device = torch.device("cuda")
torch.manual_seed(0)
adapter, feature_fn, proj = load_adapter(args, device)
ds = UnlabeledImageFolder(a.imagenet_train, max_images=a.micro_batch)
x = torch.stack([ds[i] for i in range(a.micro_batch)]).to(device)
qs = [ADPO_PROMPTS[i % len(ADPO_PROMPTS)] for i in range(a.micro_batch)]  # different lengths -> padding
failed = []


def check(name, ok, info=""):
    print(f"[{'ok' if ok else 'FAIL'}] {name} {info}", flush=True)
    if not ok:
        failed.append(name)


# bf16 rounding may flip a late token, so compare the first tokens and the total log-prob only
batch = adapter.generate(x, qs)
single = [adapter.generate(x[i:i + 1], qs[i:i + 1])[0] for i in range(len(qs))]
same = sum(torch.equal(b[:3], s[:3]) for b, s in zip(batch, single))
check("batched generation agrees with one-by-one", same >= 0.75 * len(qs), f"first 3 tokens equal: {same}/{len(qs)}")
check("no empty answers", all(b.numel() > 1 for b in batch), f"lengths {[b.numel() for b in batch]}")
with torch.no_grad():
    lb = adapter.response_logps(x, qs, single)[0]
    ls = torch.cat([adapter.response_logps(x[i:i + 1], qs[i:i + 1], single[i:i + 1])[0] for i in range(len(qs))])
rel = ((lb - ls).abs() / ls.abs().clamp(min=1)).max().item()
check("batched scoring agrees with one-by-one", rel < 0.05, f"max relative difference {rel:.4f}")

args.lam = 1.0
torch.cuda.reset_peak_memory_stats()
times = []
for _ in range(3):
    torch.cuda.synchronize(); t = time.time()
    loss, st = adpo_step(adapter, feature_fn, x, qs, args)
    loss.backward()
    torch.cuda.synchronize(); times.append(time.time() - t)
check("L_P = log 2 before training", abs(st["L_P"] - math.log(2)) < 0.02, f"L_P {st['L_P']:.4f}")
check("finite loss", math.isfinite(st["loss"]), f"L_A {st['L_A']:.2f}")
check("attack moves the features", st["cos_adv_vs_orig"] < 0.9, f"cosine {st['cos_adv_vs_orig']:.3f}")

import open_clip  # noqa: E402
oc = open_clip.create_model("ViT-L-14-quickgelu", pretrained=None).visual
sd = {k: v.cpu() for k, v in adapter.policy_tower.state_dict().items()}
oc.load_state_dict(hf_vision_to_openclip(sd, proj))
oc = oc.eval().to(device)
with torch.no_grad():
    d = (oc(feature_fn.normalize(x)) - feature_fn(adapter.policy_tower, x)).abs().max().item()
check("exported open_clip encoder gives the same features", d < 1e-2, f"max diff {d:.1e}")

from adpo.attack import pgd_feature_attack  # noqa: E402
with torch.no_grad():
    tgt = feature_fn(adapter.ref_tower, x)
x_adv = pgd_feature_attack(feature_fn, adapter.policy_tower, x, tgt, a.eps / 255)
y_l = adapter.generate(x_adv, qs)
for i in range(min(4, len(qs))):
    print(f"\n{ds.files[i]}\n  Q   {qs[i]}\n  y_w {adapter.decode(batch[i])}\n  y_l {adapter.decode(y_l[i])}")

sec = min(times)
per_image = sec / a.micro_batch
print(f"\npeak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB at micro_batch {a.micro_batch}; "
      f"{sec:.1f} s per micro-batch")
n = 1_281_167 * 2
print("2 epochs of ImageNet (compute only): " +
      ", ".join(f"{g} GPU {n * per_image / g / 3600:.0f} h" for g in (1, 2, 4, 8)))
raise SystemExit(f"{len(failed)} check(s) failed: {failed}" if failed else 0)
