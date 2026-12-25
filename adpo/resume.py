"""Stop/resume support, so that a run can span several Slurm jobs.

``resume.pt`` in the output folder holds the policy tower, the optimizer and the position
in the data. Random numbers are re-seeded from (seed, rank, step) at every step, so no RNG
state has to be stored and a resumed run follows exactly the same path as an unbroken one.

Files in the output folder:
  resume.pt  latest resume point (overwritten)
  STOP       created from outside (e.g. by the Slurm script shortly before the time limit):
             the trainer finishes the current step, writes resume.pt, removes STOP and exits
  DONE       written when training has finished
"""
import json
import os
from itertools import islice
from typing import Dict, Optional

import torch
import torch.distributed as dist
from torch.utils.data import DistributedSampler

# settings that may differ between the jobs of one run without changing the result
_FREE = {"out_dir", "num_workers", "log_every", "save_every", "resume_every", "grad_ckpt",
         "imagenet_train", "diag_every", "diag_images", "log_pairs"}


class ResumableSampler(DistributedSampler):
    """DistributedSampler that can skip the first ``start`` samples of this rank's epoch."""
    start = 0

    def __iter__(self):
        return islice(super().__iter__(), self.start, None)


def step_seed(seed: int, rank: int, step: int) -> int:
    return (seed * 1_000_003 + step) * 1_009 + rank


def run_signature(args, world: int, n_images: int) -> Dict:
    sig = {k: v for k, v in vars(args).items() if k not in _FREE}
    return {**sig, "world": world, "n_images": n_images}


def save_resume(out_dir: str, tower, opt, step: int, epoch: int, batches_in_epoch: int,
                seconds: float, signature: Dict) -> None:
    path = os.path.join(out_dir, "resume.pt")
    torch.save({"tower": tower.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                "batches_in_epoch": batches_in_epoch, "seconds": seconds, "signature": signature},
               path + ".tmp")
    os.replace(path + ".tmp", path)  # atomic: being killed here keeps the previous file


def load_resume(out_dir: str, tower, opt, signature: Dict) -> Optional[Dict]:
    path = os.path.join(out_dir, "resume.pt")
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=True)
    old = ck["signature"]
    diff = {k: (old.get(k), signature.get(k)) for k in old.keys() | signature.keys()
            if old.get(k) != signature.get(k)}
    if diff:
        raise ValueError(f"{path} was written with other settings (saved, now): {diff}. "
                         "Use a new --out_dir, or the original settings.")
    tower.load_state_dict(ck["tower"])
    opt.load_state_dict(ck["opt"])
    return ck


def trim_log(log_path: str, step: int) -> None:
    """Drop log lines after ``step`` (steps that are about to be replayed)."""
    if not os.path.exists(log_path):
        return
    keep = []
    with open(log_path) as f:
        for line in f:
            try:
                if json.loads(line)["step"] <= step:
                    keep.append(line)
            except json.JSONDecodeError:  # line cut short when the job was killed
                pass
    with open(log_path, "w") as f:
        f.writelines(keep)


def stop_requested(out_dir: str, rank: int, world: int, device) -> bool:
    """True on every rank if STOP exists; rank 0 decides so that all ranks agree."""
    flag = torch.tensor([int(rank == 0 and os.path.exists(os.path.join(out_dir, "STOP")))],
                        device=device)
    if world > 1:
        dist.broadcast(flag, src=0)
    return bool(flag.item())
