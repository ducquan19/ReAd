"""Cut the vision encoder out of a full open_clip ViT-L-14 checkpoint.

  python scripts/extract_fare.py open_clip_pytorch_model.bin fare_eps_2.pt

The FARE authors publish the full CLIP model on Hugging Face (chs20/fare2-clip, chs20/fare4-clip);
RobustVLM's --vision_encoder_pretrained wants the state dict of ``model.visual`` only.
"""
import os
import sys

import torch


def visual_state_dict(full):
    return {k[len("visual."):]: v.clone() for k, v in full.items() if k.startswith("visual.")}


def main(src, dst):
    import open_clip
    sd = visual_state_dict(torch.load(src, map_location="cpu"))
    open_clip.create_model("ViT-L-14", pretrained=None).visual.load_state_dict(sd)  # strict
    torch.save(sd, dst + ".part")
    os.replace(dst + ".part", dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
