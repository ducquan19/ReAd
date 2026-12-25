"""Resume: an interrupted run must end with exactly the same weights as an unbroken one."""
import json
import os

import pytest
import torch
from PIL import Image

import adpo.data
import adpo.train as T
from adpo.encoders import FeatureFn
from adpo.lvlm import TinyLLaVAAdapter
from adpo.resume import ResumableSampler
from tests.fake_tinyllava import FakeTinyLlava, prompt_builder


@pytest.fixture
def run(tmp_path, monkeypatch):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    g = torch.Generator().manual_seed(0)
    for i in range(10):
        arr = torch.randint(0, 255, (32, 32, 3), generator=g, dtype=torch.uint8).numpy()
        Image.fromarray(arr).save(imgs / f"{i}.png")
    real_transform = adpo.data.clip_pixel_transform
    monkeypatch.setattr(adpo.data, "clip_pixel_transform", lambda size=32: real_transform(32))

    def fake_load(args, device):
        torch.manual_seed(0)
        adapter = TinyLLaVAAdapter(FakeTinyLlava(), prompt_builder=prompt_builder,
                                   max_new_tokens=4, autocast_dtype=None)
        proj = torch.nn.Linear(32, 16, bias=False).requires_grad_(False)
        return adapter, FeatureFn("proj_cls", projection=proj), proj.weight.detach()
    monkeypatch.setattr(T, "load_adapter", fake_load)

    def _run(out, *extra):
        # 10 images, batch 4 = 2 micro-batches of 2 -> 2.5 steps/epoch, so epochs change mid-step
        T.main(["--model_path", "fake", "--imagenet_train", str(imgs), "--out_dir", str(out),
                "--batch_size", "4", "--micro_batch", "2", "--epochs", "2.4", "--pgd_steps", "2",
                "--lr", "1e-3", "--num_workers", "0", "--log_every", "1", *extra])
        return out
    return _run


def _final(out):
    return torch.load(os.path.join(out, "final", "vision_tower_hf.pt"))


@pytest.mark.parametrize("stop_at", [1, 2, 4])
def test_interrupted_run_matches_unbroken_run(run, tmp_path, monkeypatch, stop_at):
    full = _final(run(tmp_path / "full"))

    out = tmp_path / "split"
    real_step, n = T.adpo_step, [0]

    def step_then_request_stop(*a, **k):
        n[0] += 1
        if n[0] == 2 * stop_at:  # 2 micro-batches per optimiser step
            (out / "STOP").touch()
        return real_step(*a, **k)
    monkeypatch.setattr(T, "adpo_step", step_then_request_stop)
    run(out)
    assert not (out / "DONE").exists() and not (out / "STOP").exists()
    assert torch.load(out / "resume.pt")["step"] == stop_at
    run(out)
    assert (out / "DONE").exists()
    resumed = _final(out)
    assert all(torch.equal(v, resumed[k]) for k, v in full.items())
    steps = [json.loads(l)["step"] for l in open(out / "log.jsonl")]
    assert steps == [1, 2, 3, 4, 5, 6]


def test_hard_kill_replays_from_last_resume_point(run, tmp_path, monkeypatch):
    full = _final(run(tmp_path / "full"))
    out = tmp_path / "killed"
    real_step, n = T.adpo_step, [0]

    def die(*a, **k):
        n[0] += 1
        if n[0] == 8:  # during step 4; the last resume point is step 2, step 3 is already logged
            raise KeyboardInterrupt
        return real_step(*a, **k)
    monkeypatch.setattr(T, "adpo_step", die)
    with pytest.raises(KeyboardInterrupt):
        run(out, "--resume_every", "2")
    run(out, "--resume_every", "2")
    assert all(torch.equal(v, _final(out)[k]) for k, v in full.items())
    steps = [json.loads(l)["step"] for l in open(out / "log.jsonl")]
    assert steps == [1, 2, 3, 4, 5, 6]  # no duplicate of the replayed step


def test_resume_refuses_changed_settings(run, tmp_path):
    out = run(tmp_path / "r", "--eps", "2")
    with pytest.raises(ValueError, match="eps"):
        run(out, "--eps", "4")


def test_sampler_skips_to_start():
    s = ResumableSampler(range(20), num_replicas=2, rank=1, shuffle=True, seed=3)
    s.set_epoch(1)
    full = list(s)
    s.start = 4
    assert list(s) == full[4:]


def test_diagnostics_do_not_change_training(run, tmp_path):
    plain = _final(run(tmp_path / "plain", "--diag_every", "0", "--log_pairs", "0"))
    out = run(tmp_path / "diag", "--diag_every", "2", "--diag_images", "3")
    assert all(torch.equal(v, _final(out)[k]) for k, v in plain.items())
    probes = [json.loads(l) for l in open(out / "probe.jsonl")]
    assert [p["step"] for p in probes] == [0, 2, 4, 6] and len(probes[0]["rows"]) == 3
    pairs = [json.loads(l) for l in open(out / "pairs.jsonl")]
    assert {p["step"] for p in pairs} == {1, 2, 3, 4, 5, 6} and all("y_l" in p for p in pairs)
    log = [json.loads(l) for l in open(out / "log.jsonl")]
    assert all(k in log[0] for k in ("prefix_frac", "conflict_tok_frac", "sigma_neg_u", "p_min_adv"))
