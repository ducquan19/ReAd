"""Check that every image the RobustVLM evaluation can draw exists (standard library only).

  python3 scripts/check_eval_data.py DATA_DIR

Reads the same files in the same way as RobustVLM's CaptionDataset and VQADataset.
"""
import json
import os
import sys


def load(root, *parts):
    with open(os.path.join(root, *parts), encoding="utf-8") as f:
        return json.load(f)


def report(name, wanted, folders):
    missing = [w for w in wanted if w[1] not in folders[w[0]]]
    print(f"{'ok ' if not missing else 'BAD'} {name}: {len(wanted)} samples, {len(missing)} without image"
          + (f", e.g. {'/'.join(missing[0])}" if missing else ""))
    return not missing


def main(root):
    def names(*parts):
        return set(os.listdir(os.path.join(root, *parts)))
    coco = {s: names("coco", s) for s in ("train2014", "val2014")}
    ok = True

    anns = [a for a in load(root, "coco", "annotations", "karpathy_coco.json")["images"]
            if a["split"] in ("train", "test")]
    ok &= report("COCO captions", [("train2014" if a["filepath"] == "train2014" else "val2014", a["filename"])
                                   for a in anns], coco)
    gt = {i["id"] for i in load(root, "coco", "annotations", "captions_val2014.json")["images"]}
    lost = [a["cocoid"] for a in anns if a["split"] == "test" and a["cocoid"] not in gt]
    print(f"{'ok ' if not lost else 'BAD'} COCO test images without reference captions: {len(lost)}")
    ok &= not lost

    anns = [a for a in load(root, "flickr30k", "karpathy_flickr30k.json")["images"] if a["split"] in ("train", "test")]
    ok &= report("Flickr30k captions", [("flickr30k-images", a["filename"]) for a in anns],
                 {"flickr30k-images": names("flickr30k", "flickr30k-images")})

    for split in ("train", "val"):
        q = load(root, "VQAv2", f"v2_OpenEnded_mscoco_{split}2014_questions.json")["questions"]
        a = load(root, "VQAv2", f"v2_mscoco_{split}2014_annotations.json")["annotations"]
        ok &= report(f"VQAv2 {split}", [(f"{split}2014", f"COCO_{split}2014_{x['image_id']:012d}.jpg") for x in q], coco)
        ok &= aligned(f"VQAv2 {split}", q, a)
    text = {"train_images": names("textvqa", "train_images")}
    for split in ("train", "val"):
        q = load(root, "textvqa", f"{split}_questions_vqa_format.json")["questions"]
        a = load(root, "textvqa", f"{split}_annotations_vqa_format.json")["annotations"]
        ok &= report(f"TextVQA {split}", [("train_images", f"{x['image_id']}.jpg") for x in q], text)
        ok &= aligned(f"TextVQA {split}", q, a)
    return ok


def aligned(name, questions, annotations):
    """RobustVLM pairs question i with annotation i, so both files must be in the same order."""
    same = len(questions) == len(annotations) and all(
        q["question_id"] == a["question_id"] for q, a in zip(questions, annotations))
    if not same:
        print(f"BAD {name}: questions and annotations are not in the same order")
    return same


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else "evaluation data is incomplete")
