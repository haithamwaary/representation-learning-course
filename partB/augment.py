"""Augmentations for the two SimCLR views, applied on the GPU to whole batches.

kornia draws new random parameters for every image in the batch (torchvision v2 on a batched tensor would use one
draw for the whole batch). Colab has 2 CPU cores, so augmenting on the GPU keeps the data loader from being the
bottleneck. Images enter in [0, 1] (not normalised).

A recipe is a list of names from AUGMENTATIONS. The SimCLR default recipe (Chen et al., 2020; lec4
build_simclr_transform) is crop + flip + color + gray + blur. B2 ablates crop, color, gray, blur and cutout.
"""
import kornia.augmentation as K
import torch
import torch.nn as nn

import config

AUGMENTATIONS = {
    # random resized crop: 8-100% of the area, aspect ratio 3/4-4/3, back to 64x64 (SimCLR default)
    "crop": lambda: K.RandomResizedCrop((config.IMG_SIZE, config.IMG_SIZE), scale=(0.08, 1.0), ratio=(3 / 4, 4 / 3), p=1.0),
    "flip": lambda: K.RandomHorizontalFlip(p=0.5),
    # colour distortion of strength 1: brightness, contrast, saturation 0.8, hue 0.2, applied with p = 0.8
    "color": lambda: K.ColorJitter(0.8, 0.8, 0.8, 0.2, p=0.8),
    "gray": lambda: K.RandomGrayscale(p=0.2),
    # Gaussian blur, kernel about 10% of the image (7 px of 64), sigma 0.1-2, p = 0.5
    "blur": lambda: K.RandomGaussianBlur((7, 7), (0.1, 2.0), p=0.5),
    # cutout: one black rectangle of 2-25% of the area, p = 0.5 (ties to the Part A occlusion test)
    "cutout": lambda: K.RandomErasing(scale=(0.02, 0.25), ratio=(0.3, 3.3), value=0.0, p=0.5),
}
DEFAULT_RECIPE = ["crop", "flip", "color", "gray", "blur"]
ABLATION_POOL = ["crop", "color", "gray", "blur", "cutout"]


class Views(nn.Module):
    """Turns a batch of [0, 1] images into one augmented view, normalised for the encoder."""

    def __init__(self, recipe):
        super().__init__()
        unknown = [name for name in recipe if name not in AUGMENTATIONS]
        if unknown:
            raise ValueError(f"Unknown augmentations {unknown}; choose from {list(AUGMENTATIONS)}")
        self.recipe = list(recipe)
        self.pipeline = nn.Sequential(*[AUGMENTATIONS[name]() for name in recipe]) if recipe else nn.Identity()
        self.register_buffer("mean", torch.tensor(config.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(config.STD).view(1, 3, 1, 1))

    def unnormalise(self, x):
        return (x * self.std + self.mean).clamp(0, 1)

    def forward(self, x01):
        return (self.pipeline(x01).clamp(0, 1) - self.mean) / self.std


def save_chain_figure(images01, recipes, path, n_views=3):
    """B2 'visualised example': for each recipe, one row per image with the original and n_views random views."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [(name, recipe, i) for name, recipe in recipes.items() for i in range(len(images01))]
    fig, axes = plt.subplots(len(rows), n_views + 1, figsize=(1.0 * (n_views + 1) + 1.2, 1.0 * len(rows)), squeeze=False,
                             gridspec_kw={"wspace": 0.05, "hspace": 0.08})
    for r, (name, recipe, i) in enumerate(rows):
        views = Views(recipe)
        x = images01[i : i + 1]
        panels = [x[0]] + [views.unnormalise(views(x))[0] for _ in range(n_views)]
        for c, img in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(img.permute(1, 2, 0).cpu().numpy())
            ax.set_xticks([])
            ax.set_yticks([])
        if i == 0:
            axes[r, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
    axes[0, 0].set_title("original", fontsize=8)
    for c in range(1, n_views + 1):
        axes[0, c].set_title(f"view {c}", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)
