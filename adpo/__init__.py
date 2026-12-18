"""Unofficial re-implementation of AdPO (Liu et al., ICLR 2026).

AdPO: Enhancing the Adversarial Robustness of Large Vision-Language Models
with Preference Optimization. arXiv:2504.01735.

Only the CLIP vision encoder is updated; the proxy LVLM (TinyLLaVA with
CLIP ViT-L/14 + OpenELM-450M-Instruct) is used to build online preference
pairs and to compute the DPO and adversarial-NLL losses.
"""
