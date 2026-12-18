"""Feature functions for the training attack (AdPO Eq. 4).

Eq. 4 maximises || phi(x_adv) - phi_org(x) ||_2^2 over the l_inf ball, where phi
is the encoder being trained and phi_org a frozen copy of the original one. The
paper says "the encoded features" without naming the layer. AdPO follows FARE,
whose attack uses the open_clip ViT output, i.e. the *projected CLS embedding*
(unnormalised). That is our default (``mode="proj_cls"``). Two alternatives are
provided for ablations:

* ``pooled``: post-layernorm CLS token, without the projection.
* ``patch``:  patch tokens of hidden layer ``layer`` (LLaVA/TinyLLaVA read
  layer -2), flattened. This is the token set the LLM actually consumes.

All functions take images in [0, 1]; CLIP normalisation happens inside, so the
attack runs in pixel space exactly as in FARE.
"""
from typing import Optional

import torch
import torch.nn as nn

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class ClipNormalize(nn.Module):
    def __init__(self, mean=CLIP_MEAN, std=CLIP_STD):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x01: torch.Tensor) -> torch.Tensor:
        return (x01 - self.mean.to(x01)) / self.std.to(x01)


class FeatureFn:
    """Callable mapping (hf_clip_vision_model, images01) -> features [B, D]."""

    def __init__(self, mode: str = "proj_cls", projection: Optional[nn.Module] = None,
                 layer: int = -2):
        if mode not in ("proj_cls", "pooled", "patch"):
            raise ValueError(f"unknown feature mode {mode}")
        if mode == "proj_cls" and projection is None:
            raise ValueError("proj_cls needs the CLIP visual projection (visual_projection)")
        self.mode = mode
        self.projection = projection
        self.layer = layer
        self.normalize = ClipNormalize()

    def __call__(self, vision_model: nn.Module, x01: torch.Tensor) -> torch.Tensor:
        pixel = self.normalize(x01)
        param = next(vision_model.parameters())
        pixel = pixel.to(dtype=param.dtype)
        if self.mode == "patch":
            out = vision_model(pixel_values=pixel, output_hidden_states=True)
            feats = out.hidden_states[self.layer][:, 1:]
            return feats.flatten(1).float()
        out = vision_model(pixel_values=pixel)
        pooled = out.pooler_output  # post_layernorm(CLS) == open_clip ln_post(x[:, 0])
        if self.mode == "pooled":
            return pooled.float()
        proj = self.projection.to(device=pooled.device)
        return proj(pooled.to(proj.weight.dtype)).float()
