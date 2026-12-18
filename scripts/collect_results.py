"""Print the LLaVA-1.5-7B scores under results/ next to Table 1 of the paper.

  python scripts/collect_results.py [results_dir]        (standard library only)
"""
import glob
import json
import os
import sys

TASKS = ["coco", "flickr30", "textvqa", "vqav2"]
PAPER = {  # clean, 2/255, 4/255
    "CLIP": [(115.5, 4.0, 3.1), (77.5, 1.6, 1.0), (37.1, 0.5, 0.0), (74.5, 2.9, 0.0)],
    "FARE2": [(109.9, 53.6, 31.0), (71.1, 29.5, 17.5), (31.9, 14.7, 9.1), (71.7, 34.9, 23.0)],
    "FARE4": [(102.4, 57.1, 40.9), (61.6, 31.4, 22.8), (27.6, 15.8, 10.9), (68.3, 40.7, 30.5)],
    "AdPO2": [(114.3, 62.7, 40.7), (73.8, 32.4, 18.1), (32.2, 16.5, 10.2), (71.9, 34.1, 23.1)],
    "AdPO4": [(109.2, 65.3, 47.8), (65.7, 33.8, 24.1), (30.0, 16.0, 10.1), (70.0, 41.1, 32.4)],
}


def scores(label_dir):
    """{(task, eps): score}; a later run of the same setting replaces an earlier one."""
    out = {}
    for path in sorted(glob.glob(os.path.join(label_dir, "results", "*", "results.json")),
                       key=os.path.getmtime):
        with open(path) as f:
            r = json.load(f)
        atk = r["attack"]
        eps = 0 if atk["attack_str"] in (None, "none") else round(atk["eps"] * 255)
        for task in TASKS:
            if r.get(task):
                mean = r[task][0]["mean"]
                out[task, eps] = mean["cider"] if isinstance(mean, dict) else mean
    return out


def main(root):
    labels = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) \
        if os.path.isdir(root) else []
    if not labels:
        raise SystemExit(f"no results under {root}")
    print("clean / 2/255 / 4/255   (COCO, Flickr30k: CIDEr; TextVQA, VQAv2: accuracy)")
    for label in labels:
        got = scores(os.path.join(root, label))
        ref = PAPER.get(label.split("_")[0])  # AdPO2_sum -> AdPO2; pilots have no reference
        print(f"\n{label}")
        for i, task in enumerate(TASKS):
            ours = " / ".join(f"{got[task, e]:5.1f}" if (task, e) in got else "    -" for e in (0, 2, 4))
            line = f"  {task:9s} ours {ours}"
            if ref:
                line += "   paper " + " / ".join(f"{v:5.1f}" for v in ref[i])
            print(line)


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "results"))
