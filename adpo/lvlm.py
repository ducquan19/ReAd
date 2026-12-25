"""Proxy-LVLM adapter used by AdPO training.

The adapter hides the LVLM behind four operations that the training loop needs:

* ``generate(x01, questions)``: greedy answers, returned as token ids (on-policy).
* ``response_logps(x01, questions, response_ids[, per_token])``: sum of log-probs of the given
  answer tokens, conditioned on image + prompt (teacher forcing).
* ``use_tower("policy" | "ref")``: swap the vision tower between the encoder being
  trained (phi) and a frozen copy of the original one (phi_org == reference model).
  Because only the vision tower is trained, the reference LVLM differs from the
  policy LVLM only in its vision tower, so one copy of the LLM suffices.
* ``decode(ids)``: for logging.

Scoring the *generated token ids* directly (rather than decoding and
re-tokenising) keeps the preference pairs exactly on-policy and avoids
tokenisation boundary mismatches.

``TinyLLaVAAdapter`` targets TinyLLaVA Factory models
(``TinyLlavaForConditionalGeneration``), whose vision tower lives at
``model.vision_tower._vision_tower`` (an HF ``CLIPVisionModel``) and which expose
``prepare_inputs_labels_for_multimodal``.
"""
import copy
from contextlib import contextmanager
from typing import Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .encoders import ClipNormalize

IGNORE_INDEX = -100


def _pad(seqs: Sequence[torch.Tensor], value: int, side: str) -> torch.Tensor:
    max_len = max(s.numel() for s in seqs)
    out = torch.full((len(seqs), max_len), value, dtype=torch.long)
    for i, s in enumerate(seqs):
        if side == "left":
            out[i, max_len - s.numel():] = s
        else:
            out[i, :s.numel()] = s
    return out


class TinyLLaVAAdapter:
    def __init__(
        self,
        model: nn.Module,
        prompt_builder: Optional[Callable[[str], torch.Tensor]] = None,
        conv_version: str = "llama",
        max_new_tokens: int = 64,
        autocast_dtype: Optional[torch.dtype] = torch.bfloat16,
        grad_ckpt: bool = False,
    ):
        self.model = model
        self.tokenizer = model.tokenizer
        self.max_new_tokens = max_new_tokens
        self.autocast_dtype = autocast_dtype
        self.normalize = ClipNormalize()
        self.pad_id = self.tokenizer.pad_token_id
        self.eos_id = self.tokenizer.eos_token_id
        if prompt_builder is None:
            prompt_builder = self._tinyllava_prompt_builder(conv_version)
        self.prompt_builder = prompt_builder

        # freeze everything (eval mode: no dropout in the LLM, so policy and
        # reference log-probs are deterministic), then unfreeze the policy tower only
        model.eval()
        model.requires_grad_(False)
        self.policy_tower: nn.Module = model.vision_tower._vision_tower
        self.ref_tower: nn.Module = copy.deepcopy(self.policy_tower).eval().requires_grad_(False)
        self.policy_tower.requires_grad_(True)

        self._ckpt_modules: List[nn.Module] = []
        if grad_ckpt:
            model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            self._ckpt_modules = [m for m in model.language_model.modules()
                                  if getattr(m, "gradient_checkpointing", False)]
            if not self._ckpt_modules:
                raise ValueError("this LLM does not support gradient checkpointing")

        # OpenELM always calls scaled_dot_product_attention but is loaded with the "eager"
        # mask, where the rows of left-padding tokens are fully masked. Under bf16 that is
        # softmax(-inf, ...) = NaN in torch < 2.5 and the NaN spreads to the whole sample,
        # so generate() silently returns an empty answer. "sdpa" selects OpenELM's own mask
        # branch that unmasks those rows.
        lm_cfg = model.language_model.config
        if getattr(lm_cfg, "model_type", None) == "openelm":
            lm_cfg._attn_implementation = "sdpa"

    # ------------------------------------------------------------------ setup
    def _tinyllava_prompt_builder(self, conv_version: str):
        from tinyllava.data import TextPreprocess  # TinyLLaVA Factory
        from tinyllava.utils.constants import DEFAULT_IMAGE_TOKEN
        tp = TextPreprocess(self.tokenizer, conv_version)

        def build(question: str) -> torch.Tensor:
            msgs = [{"from": "human", "value": DEFAULT_IMAGE_TOKEN + "\n" + question},
                    {"from": "gpt", "value": None}]
            return tp(msgs, mode="eval")["input_ids"].long()  # ends with "ASSISTANT:"
        return build

    @property
    def device(self) -> torch.device:
        return next(self.policy_tower.parameters()).device

    @contextmanager
    def use_tower(self, which: str):
        assert which in ("policy", "ref")
        prev = self.model.vision_tower._vision_tower
        self.model.vision_tower._vision_tower = self.policy_tower if which == "policy" else self.ref_tower
        try:
            yield
        finally:
            self.model.vision_tower._vision_tower = prev

    @contextmanager
    def _padding_side(self, side: str):
        cfg = self.model.config
        prev = getattr(cfg, "tokenizer_padding_side", "right")
        cfg.tokenizer_padding_side = side
        try:
            yield
        finally:
            cfg.tokenizer_padding_side = prev

    @contextmanager
    def _checkpointing(self):
        """HF models checkpoint only when ``module.training`` is True, but the LLM stays in
        eval mode. Set the flag on the checkpointing module alone (not its children), so
        that dropout stays off, and only while scoring with gradients."""
        active = self._ckpt_modules if torch.is_grad_enabled() else []
        for m in active:
            m.training = True
        try:
            yield
        finally:
            for m in active:
                m.training = False

    def _autocast(self):
        if self.autocast_dtype is None or self.device.type != "cuda":
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    def _images(self, x01: torch.Tensor) -> torch.Tensor:
        return self.normalize(x01.to(self.device))

    # -------------------------------------------------------------- generation
    @torch.no_grad()
    def generate(self, x01: torch.Tensor, questions: List[str]) -> List[torch.Tensor]:
        prompts = [self.prompt_builder(q) for q in questions]
        input_ids = _pad(prompts, self.pad_id, "left").to(self.device)
        attn = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, p in enumerate(prompts):
            attn[i, input_ids.shape[1] - p.numel():] = True
        with self._padding_side("left"), self._autocast():
            out = self.model.generate(
                input_ids,
                attention_mask=attn.long(),
                images=self._images(x01),
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.pad_id,
                eos_token_id=self.eos_id,
                use_cache=True,
            )
        # TinyLLaVA's generate passes inputs_embeds only, so `out` holds new tokens only.
        # Guard against backends that also return the (left-padded) prompt.
        if out.shape[1] > self.max_new_tokens:
            out = out[:, input_ids.shape[1]:]
        responses = []
        for row in out:
            row = row.detach().cpu()
            keep = []
            for t in row.tolist():
                if t == self.pad_id and t != self.eos_id:
                    continue
                keep.append(t)
                if t == self.eos_id:
                    break
            if not keep:
                keep = [self.eos_id]
            responses.append(torch.tensor(keep, dtype=torch.long))
        return responses

    # ----------------------------------------------------------------- scoring
    def response_logps(
        self, x01: torch.Tensor, questions: List[str], responses: List[torch.Tensor],
        per_token: bool = False,
    ) -> Tuple[torch.Tensor, ...]:
        """Return (sum log p(response | image, prompt) [B], n_response_tokens [B]).

        With ``per_token=True`` also return the token log-probs [B, T] (0 outside the
        answer) and the answer mask [B, T], needed by the DFT-weighted L_A.
        """
        seqs, labs = [], []
        for q, r in zip(questions, responses):
            p = self.prompt_builder(q)
            seqs.append(torch.cat([p, r]))
            labs.append(torch.cat([torch.full_like(p, IGNORE_INDEX), r]))
        input_ids = _pad(seqs, self.pad_id, "right").to(self.device)
        labels = _pad(labs, IGNORE_INDEX, "right").to(self.device)
        attn = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, s in enumerate(seqs):
            attn[i, : s.numel()] = True

        with self._padding_side("right"), self._autocast(), self._checkpointing():
            (_, position_ids, attention_mask, _, inputs_embeds, new_labels) = \
                self.model.prepare_inputs_labels_for_multimodal(
                    input_ids, None, attn.long(), None, labels, self._images(x01))
            logits = self.model.language_model(
                inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                position_ids=position_ids, use_cache=False,
            ).logits
        logits = logits[:, :-1].float()
        tgt = new_labels[:, 1:]
        mask = tgt.ne(IGNORE_INDEX)
        logp = torch.log_softmax(logits, dim=-1)
        tok_logp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        tok_logp = tok_logp * mask
        if not torch.isfinite(tok_logp).all():
            raise FloatingPointError("non-finite log-probs from the LVLM")
        if per_token:
            return tok_logp.sum(-1), mask.sum(-1), tok_logp, mask
        return tok_logp.sum(-1), mask.sum(-1)

    def decode(self, ids: torch.Tensor) -> str:
        return self.tokenizer.decode(ids.tolist(), skip_special_tokens=True).strip()
