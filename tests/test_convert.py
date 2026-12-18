import torch
from open_clip.transformer import QuickGELU, VisionTransformer
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

from adpo.convert import hf_vision_to_openclip
from adpo.encoders import FeatureFn


def test_hf_to_openclip_matches_outputs():
    torch.manual_seed(0)
    cfg = CLIPVisionConfig(hidden_size=64, intermediate_size=256, num_hidden_layers=3,
                           num_attention_heads=4, image_size=32, patch_size=8,
                           projection_dim=24, hidden_act="quick_gelu", layer_norm_eps=1e-5)
    hf = CLIPVisionModelWithProjection(cfg).eval()
    # randomise layer norms / biases so the test is not trivially passing
    with torch.no_grad():
        for p in hf.parameters():
            p.add_(0.02 * torch.randn_like(p))
    oc = VisionTransformer(image_size=32, patch_size=8, width=64, layers=3, heads=4, mlp_ratio=4.0,
                           output_dim=24, act_layer=QuickGELU).eval()
    sd = hf_vision_to_openclip(hf.vision_model.state_dict(), hf.visual_projection.weight)
    missing, unexpected = oc.load_state_dict(sd, strict=True), None
    x = torch.rand(2, 3, 32, 32)
    with torch.no_grad():
        ref = hf(pixel_values=x).image_embeds
        out = oc(x)
    assert torch.allclose(ref, out, atol=1e-5), (ref - out).abs().max()

    # the attack feature 'proj_cls' must equal the open_clip output used by FARE
    from transformers import CLIPVisionModel
    vm = CLIPVisionModel(cfg).eval()
    # transformers 4.x prefixes keys with 'vision_model.', 5.x does not; handle both
    src = hf.vision_model.state_dict()
    tgt_keys = list(vm.state_dict())
    prefix = "vision_model." if tgt_keys[0].startswith("vision_model.") else ""
    vm.load_state_dict({prefix + k: v for k, v in src.items()})
    f = FeatureFn("proj_cls", projection=hf.visual_projection)
    f.normalize = lambda t: t  # compare on identical (already normalised) inputs
    with torch.no_grad():
        assert torch.allclose(f(vm, x), out, atol=1e-5)
