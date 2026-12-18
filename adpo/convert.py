"""Convert an HF CLIP vision tower (as trained inside TinyLLaVA) into an open_clip
``ViT-L-14`` visual state dict, the format that FARE's RobustVLM evaluation code
loads with ``--vision_encoder_pretrained /path/to/ckpt.pt`` (for both LLaVA-1.5
and OpenFlamingo) and that ``CLIP_eval`` uses for zero-shot classification.

HF ``CLIPVisionModel`` has no projection head; TinyLLaVA uses hidden layer -2,
so the projection never receives gradients from AdPO. We copy it unchanged from
the base CLIP (``visual_projection.weight`` of ``CLIPVisionModelWithProjection``).

Usage:
  python -m adpo.convert --vision_state out/step_20000/vision_tower.pt \
      --base_clip openai/clip-vit-large-patch14 --out out/adpo_openclip.pt
"""
import argparse
import re
from typing import Dict

import torch


def hf_vision_to_openclip(hf_sd: Dict[str, torch.Tensor],
                          projection_weight: torch.Tensor) -> Dict[str, torch.Tensor]:
    """hf_sd: state dict of CLIPVisionModel (keys may start with 'vision_model.').
    projection_weight: [embed_dim, width] (HF visual_projection.weight)."""
    sd = {k[len("vision_model."):] if k.startswith("vision_model.") else k: v
          for k, v in hf_sd.items()}
    out = {
        "class_embedding": sd["embeddings.class_embedding"],
        "positional_embedding": sd["embeddings.position_embedding.weight"],
        "conv1.weight": sd["embeddings.patch_embedding.weight"],
        "ln_pre.weight": sd["pre_layrnorm.weight"],
        "ln_pre.bias": sd["pre_layrnorm.bias"],
        "ln_post.weight": sd["post_layernorm.weight"],
        "ln_post.bias": sd["post_layernorm.bias"],
        "proj": projection_weight.t().contiguous(),
    }
    layer_ids = sorted({int(m.group(1)) for k in sd
                        if (m := re.match(r"encoder\.layers\.(\d+)\.", k))})
    for i in layer_ids:
        h = f"encoder.layers.{i}."
        o = f"transformer.resblocks.{i}."
        out[o + "ln_1.weight"] = sd[h + "layer_norm1.weight"]
        out[o + "ln_1.bias"] = sd[h + "layer_norm1.bias"]
        out[o + "ln_2.weight"] = sd[h + "layer_norm2.weight"]
        out[o + "ln_2.bias"] = sd[h + "layer_norm2.bias"]
        out[o + "attn.in_proj_weight"] = torch.cat(
            [sd[h + f"self_attn.{n}_proj.weight"] for n in ("q", "k", "v")], dim=0)
        out[o + "attn.in_proj_bias"] = torch.cat(
            [sd[h + f"self_attn.{n}_proj.bias"] for n in ("q", "k", "v")], dim=0)
        out[o + "attn.out_proj.weight"] = sd[h + "self_attn.out_proj.weight"]
        out[o + "attn.out_proj.bias"] = sd[h + "self_attn.out_proj.bias"]
        out[o + "mlp.c_fc.weight"] = sd[h + "mlp.fc1.weight"]
        out[o + "mlp.c_fc.bias"] = sd[h + "mlp.fc1.bias"]
        out[o + "mlp.c_proj.weight"] = sd[h + "mlp.fc2.weight"]
        out[o + "mlp.c_proj.bias"] = sd[h + "mlp.fc2.bias"]
    return {k: v.detach().float().cpu().clone() for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vision_state", required=True, help="torch.save'd CLIPVisionModel state_dict")
    ap.add_argument("--base_clip", default="openai/clip-vit-large-patch14")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import CLIPVisionModelWithProjection
    base = CLIPVisionModelWithProjection.from_pretrained(args.base_clip)
    hf_sd = torch.load(args.vision_state, map_location="cpu")
    oc = hf_vision_to_openclip(hf_sd, base.visual_projection.weight)
    torch.save(oc, args.out)
    print(f"saved open_clip visual state dict ({len(oc)} tensors) to {args.out}")


if __name__ == "__main__":
    main()
