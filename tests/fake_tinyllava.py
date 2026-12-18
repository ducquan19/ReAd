"""A tiny, randomly initialised stand-in for TinyLlavaForConditionalGeneration.

It mirrors the parts of the TinyLLaVA Factory API that the AdPO adapter uses:
``vision_tower._vision_tower`` (HF CLIPVisionModel), ``connector``,
``language_model`` (HF causal LM), ``config.tokenizer_padding_side``,
``prepare_inputs_labels_for_multimodal`` (same splice-and-repad logic as
TinyLLaVA, simplified to one image per sample) and ``generate``.
"""
from types import SimpleNamespace

import torch
import torch.nn as nn
from transformers import CLIPVisionConfig, CLIPVisionModel, GPT2Config, GPT2LMHeadModel

IMAGE_TOKEN_INDEX = -200
IGNORE_INDEX = -100


class FakeTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i in (0, 1, 2)))


class FakeTinyLlava(nn.Module):
    def __init__(self, vocab=64, d_vis=32, d_lm=48, image_size=32, patch=8):
        super().__init__()
        vcfg = CLIPVisionConfig(hidden_size=d_vis, intermediate_size=4 * d_vis, num_hidden_layers=3,
                                num_attention_heads=4, image_size=image_size, patch_size=patch,
                                hidden_act="quick_gelu", projection_dim=16)
        self.vision_tower = nn.Module()
        self.vision_tower._vision_tower = CLIPVisionModel(vcfg)
        self.connector = nn.Sequential(nn.Linear(d_vis, d_lm), nn.GELU(), nn.Linear(d_lm, d_lm))
        lcfg = GPT2Config(vocab_size=vocab, n_embd=d_lm, n_layer=2, n_head=4, n_positions=256,
                          bos_token_id=1, eos_token_id=2, pad_token_id=0)
        self.language_model = GPT2LMHeadModel(lcfg)
        self.config = SimpleNamespace(tokenizer_padding_side="right")
        self.tokenizer = FakeTokenizer()

    def encode_images(self, images):
        out = self.vision_tower._vision_tower(images, output_hidden_states=True)
        feats = out.hidden_states[-2][:, 1:]
        return self.connector(feats)

    def prepare_inputs_labels_for_multimodal(self, input_ids, position_ids, attention_mask,
                                             past_key_values, labels, images, image_sizes=None):
        img = self.encode_images(images)
        emb = self.language_model.get_input_embeddings()
        attention_mask = attention_mask.bool()
        if labels is None:
            labels_ = torch.full_like(input_ids, IGNORE_INDEX)
        else:
            labels_ = labels
        new_e, new_l = [], []
        for b in range(input_ids.shape[0]):
            ids = input_ids[b][attention_mask[b]]
            lab = labels_[b][attention_mask[b]]
            k = int((ids == IMAGE_TOKEN_INDEX).nonzero()[0])
            e = torch.cat([emb(ids[:k]), img[b], emb(ids[k + 1:])])
            l = torch.cat([lab[:k], torch.full((img.shape[1],), IGNORE_INDEX, dtype=lab.dtype,
                                               device=lab.device), lab[k + 1:]])
            new_e.append(e)
            new_l.append(l)
        L = max(e.shape[0] for e in new_e)
        B, D = len(new_e), new_e[0].shape[1]
        E = torch.zeros(B, L, D, dtype=new_e[0].dtype, device=new_e[0].device)
        Lb = torch.full((B, L), IGNORE_INDEX, dtype=torch.long, device=input_ids.device)
        M = torch.zeros(B, L, dtype=torch.long, device=input_ids.device)
        P = torch.zeros(B, L, dtype=torch.long, device=input_ids.device)
        for b, (e, l) in enumerate(zip(new_e, new_l)):
            n = e.shape[0]
            sl = slice(L - n, L) if self.config.tokenizer_padding_side == "left" else slice(0, n)
            E[b, sl], Lb[b, sl], M[b, sl] = e, l, 1
            P[b, sl] = torch.arange(n, device=input_ids.device)
        return None, P, M, past_key_values, E, (Lb if labels is not None else None)

    @torch.no_grad()
    def generate(self, inputs, images=None, attention_mask=None, **kw):
        _, pos, attn, _, embeds, _ = self.prepare_inputs_labels_for_multimodal(
            inputs, None, attention_mask, None, None, images)
        kw.pop("use_cache", None)
        return self.language_model.generate(inputs_embeds=embeds, attention_mask=attn, **kw)


def prompt_builder(question: str) -> torch.Tensor:
    # [bos] <image> q-tokens "ASSISTANT:"-like token
    q = [3 + (ord(c) % 50) for c in question[:5]]
    return torch.tensor([1, IMAGE_TOKEN_INDEX] + q + [60], dtype=torch.long)
