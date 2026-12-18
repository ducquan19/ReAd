"""Unlabelled ImageNet images in [0, 1] (labels are never used by AdPO).

Preprocessing matches FARE's training pipeline for ViT-L/14 at 224 px:
Resize(224, bicubic) -> CenterCrop(224) -> ToTensor (no normalisation; CLIP
normalisation is applied inside the models so that the attack works in pixel space).
"""
import os
from typing import Optional

import torch
from torch.utils.data import Dataset
from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPEG", ".bmp", ".webp")


def clip_pixel_transform(size: int = 224):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
    ])


class UnlabeledImageFolder(Dataset):
    def __init__(self, root: str, transform=None, max_images: Optional[int] = None,
                 seed: int = 0):
        files = []
        for dirpath, _, names in os.walk(root):
            files += [os.path.join(dirpath, n) for n in names if n.endswith(IMG_EXT)]
        files.sort()
        if max_images is not None and max_images < len(files):
            g = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(files), generator=g)[:max_images].tolist()
            files = [files[i] for i in sorted(idx)]
        if not files:
            raise FileNotFoundError(f"no images under {root}")
        self.files = files
        self.transform = transform or clip_pixel_transform()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.transform(img)
