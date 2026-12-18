"""Gradient checkpointing must really recompute LLM layers and must not change the result."""
import torch
from transformers.models.gpt2.modeling_gpt2 import GPT2Block

from adpo.lvlm import TinyLLaVAAdapter
from tests.fake_tinyllava import FakeTinyLlava, prompt_builder

QS = ["What is it?", "Describe"]
RESP = [torch.tensor([5, 9, 2]), torch.tensor([7, 2])]


def _run(grad_ckpt):
    torch.manual_seed(0)
    model = FakeTinyLlava()
    adapter = TinyLLaVAAdapter(model, prompt_builder=prompt_builder, max_new_tokens=4,
                               autocast_dtype=None, grad_ckpt=grad_ckpt)
    block = next(m for m in model.language_model.modules() if isinstance(m, GPT2Block))
    calls = []
    block.register_forward_pre_hook(lambda *_: calls.append(1))
    x = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(1))
    logp, _ = adapter.response_logps(x, QS, RESP)
    logp.sum().backward()
    grads = [p.grad for p in adapter.policy_tower.parameters() if p.grad is not None]
    trained = [m for m in model.language_model.modules() if m.training]
    with torch.no_grad():
        adapter.response_logps(x, QS, RESP)
    return logp.detach(), grads, len(calls), trained


def test_checkpointing_recomputes_and_matches():
    lp0, g0, calls0, _ = _run(False)
    lp1, g1, calls1, trained = _run(True)
    assert calls0 == 2  # grad forward + no_grad forward
    assert calls1 == 3  # + one recomputation in backward
    # dropout (GPT2 default 0.1) must stay off: same values, and nothing left in train mode
    assert torch.allclose(lp0, lp1) and trained == []
    assert len(g0) == len(g1) and all(torch.allclose(a, b, atol=1e-6) for a, b in zip(g0, g1))
