import math

import torch
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms.v2 import functional as TF

# family -> severity levels, mildest first. Pixel values are on a 0-1 scale where it matters.
CORRUPTIONS = {
    "gaussian_noise": [0.05, 0.1, 0.2],  # sigma of additive noise
    "gaussian_blur": [1.0, 1.5, 2.5],  # sigma in pixels
    "jpeg": [30, 15, 5],  # quality (lower = worse)
    "occlusion": [8, 16, 24],  # side of a black square, in pixels (of 64)
}


def corrupt(x, family, level, seed=0, chunk=2000):
    """Corrupt uint8 images [N, 3, H, W]. The same seed gives the same corruption for every model."""
    x = torch.as_tensor(x)
    g = torch.Generator().manual_seed(seed)
    out = []
    for i in range(0, len(x), chunk):
        c = x[i : i + chunk]
        if family == "gaussian_noise":
            f = c.float() / 255 + level * torch.randn(c.shape, generator=g)
            out.append((f.clamp(0, 1) * 255).round().byte())
        elif family == "gaussian_blur":
            k = 2 * math.ceil(3 * level) + 1
            f = TF.gaussian_blur(c.float() / 255, kernel_size=[k, k], sigma=[level, level])
            out.append((f.clamp(0, 1) * 255).round().byte())
        elif family == "jpeg":
            out.append(torch.stack([decode_jpeg(encode_jpeg(im, quality=level)) for im in c]))
        elif family == "occlusion":
            c = c.clone()
            h, w = c.shape[-2:]
            ys = torch.randint(0, h - level + 1, (len(c),), generator=g)
            xs = torch.randint(0, w - level + 1, (len(c),), generator=g)
            for j in range(len(c)):
                c[j, :, ys[j] : ys[j] + level, xs[j] : xs[j] + level] = 0
            out.append(c)
        else:
            raise ValueError(f"Unknown corruption {family!r}")
    return torch.cat(out)
