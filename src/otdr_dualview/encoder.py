"""Externally pretrained DINOv2-S/14. No target gradient updates."""
from pathlib import Path
import hashlib
import torch
from torch.nn import functional as F

WEIGHTS_SHA256 = "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9"
WEIGHTS_URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_backbone(weights, device="cpu"):
    import timm
    if sha256(weights) != WEIGHTS_SHA256:
        raise ValueError("Checkpoint hash differs from the manuscript's DINOv2-S/14 checkpoint.")
    model = timm.create_model("vit_small_patch14_dinov2", pretrained=False,
                              num_classes=0, dynamic_img_size=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state.pop("mask_token", None)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def encode_images(model, images):
    with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=images.is_cuda):
        layers = model.get_intermediate_layers(images, n=[8, 9, 10, 11])
        tokens = F.normalize(torch.stack(layers).mean(0).float(), dim=-1)
    # Round to the original FP16 cache convention before downstream FP32 fitting.
    return tokens.half().float()
