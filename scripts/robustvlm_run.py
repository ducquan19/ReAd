"""Run RobustVLM's `python -m vlm_eval.run_evaluation ...` with CIDEr computed on its own.

RobustVLM scores captions with pycocoevalcap's COCOEvalCap, which also runs SPICE. SPICE downloads
Stanford CoreNLP on first use, which fails on compute nodes without internet, after the whole
attack has run. The paper reports CIDEr only, and CIDEr does not depend on the other metrics,
so this computes exactly the CIDEr that COCOEvalCap would. Run it from the RobustVLM checkout:

  cd RobustVLM && python /path/to/scripts/robustvlm_run.py --eval_coco ...
"""
import contextlib
import io
import os
import runpy
import sys


def cider(result_path, annotations_path):
    """Same steps as COCOEvalCap.evaluate for the CIDEr part; returns {'CIDEr': score in [0, 10]}."""
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocotools.coco import COCO
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(annotations_path)
        result = coco.loadRes(result_path)
        ids = result.getImgIds()
        tokenizer = PTBTokenizer()
        gts = tokenizer.tokenize({i: coco.imgToAnns[i] for i in ids})
        res = tokenizer.tokenize({i: result.imgToAnns[i] for i in ids})
        score, _ = Cider().compute_score(gts, res)
    return {"CIDEr": score}


if __name__ == "__main__":
    sys.path[0] = os.getcwd()   # import RobustVLM from the current folder, not from scripts/
    from open_flamingo.eval import coco_metric
    coco_metric.compute_cider = cider   # run_evaluation imports it by name, so patch before it runs
    runpy.run_module("vlm_eval.run_evaluation", run_name="__main__", alter_sys=True)
