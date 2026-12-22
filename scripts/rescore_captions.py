"""Recover COCO / Flickr30k scores of eval jobs that failed at SPICE (before scripts/robustvlm_run.py).

  python scripts/rescore_captions.py DATA_DIR LOG...      (in the RobustVLM environment)

Such a job had finished the attack and saved its best captions, then crashed while scoring them.
For each log this computes CIDEr from the saved captions and writes the results.json RobustVLM
would have written, so collect_results.py picks it up. Logs whose results.json exists are skipped.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustvlm_run import cider  # noqa: E402

ANNOTATIONS = {"coco": "coco/annotations/captions_val2014.json",
               "flickr30": "flickr30k/dataset_flickr30k_coco_style.json"}


def find(pattern, text):
    m = re.search(pattern, text, re.M)
    return m.group(1).strip() if m else None


def rescore(data, log):
    with open(log, encoding="utf-8", errors="replace") as f:
        text = f.read()
    task, eps, ckpt = (find(p, text) for p in (r"^== \S+\s+task=(\S+)", r"^== .*\beps=(\d+)", r"^== .*\bckpt=(\S+)"))
    out = find(r"Results will be saved to (.*)", text)
    best = find(r"Saving \*\*best\*\* generated captions to (.*)", text)
    if task not in ANNOTATIONS or not out:
        return
    name = f"{os.path.basename(log)} ({task}, eps {eps})"
    if os.path.exists(out):
        print(f"ok   {name}: results.json exists")
        return
    if not best or not os.path.exists(best):
        print(f"--   {name}: no saved captions (still running, or failed before the end)")
        return
    score = cider(best, os.path.join(data, ANNOTATIONS[task]))["CIDEr"] * 100
    results = {
        "model": ["--vision_encoder_pretrained", ckpt],
        "attack": {"attack_str": "ensemble", "eps": int(eps) / 255, "steps": 100, "mask_out": "none",
                   "targeted": False},
        task: [{"shots": 0, "trials": {"cider": [score], "success_rate": [None]},
                "mean": {"cider": score, "success_rate": None}, "captions": best}],
        "note": "CIDEr recomputed from the saved captions by scripts/rescore_captions.py",
    }
    with open(out, "w") as f:
        json.dump(results, f)
    print(f"new  {name}: CIDEr {score:.2f}")


if __name__ == "__main__":
    for path in sys.argv[2:]:
        rescore(sys.argv[1], path)
