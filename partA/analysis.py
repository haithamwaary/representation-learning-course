"""Extra evidence for A5, computed from frozen encoders: t-SNE, retrieval grids, retrieval precision, effective rank.

Called from train.py (mode `analyze`), because it needs the saved encoders and the images.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from knn import _device

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"cae_final": "Contractive AE", "vanilla_ae": "Vanilla AE", "None": "Random frozen"}


def class_names():
    """English names of the 200 Tiny-ImageNet classes (results/tinyimagenet_classes.json), or plain ids."""
    path = os.path.join(HERE, "results", "tinyimagenet_classes.json")
    if os.path.exists(path):
        return [c["name"] for c in json.load(open(path))]
    return [f"class {i}" for i in range(200)]


@torch.no_grad()
def nearest(bank_f, query_f, k, chunk=1000):
    """Indices [Q, k] of the k most cosine-similar bank features for every query."""
    device = _device()
    bank = F.normalize(bank_f.float(), dim=1).to(device)
    out = []
    for i in range(0, len(query_f), chunk):
        q = F.normalize(query_f[i : i + chunk].float(), dim=1).to(device)
        out.append((q @ bank.t()).topk(k, dim=1).indices.cpu())
    return torch.cat(out)


def precision_at_k(bank_y, query_y, idx):
    """Share of the k retrieved training images that have the query's class, averaged over all queries."""
    return (bank_y[idx] == query_y.view(-1, 1)).float().mean().item()


@torch.no_grad()
def effective_rank(feats, max_n=10000):
    """exp(entropy of the normalised squared singular values of the centred features).
    Close to 1: the features use one direction. Close to the width: they use every direction equally."""
    f = feats[:max_n].float()
    f = f - f.mean(0, keepdim=True)
    s = torch.linalg.svdvals(f) ** 2
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))


def tsne_embedding(feats, seed):
    from sklearn.manifold import TSNE

    f = F.normalize(feats.float(), dim=1).numpy()
    perplexity = max(2.0, min(30.0, (len(f) - 1) / 3))
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed).fit_transform(f)


def silhouette(feats, labels):
    from sklearn.metrics import silhouette_score

    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(silhouette_score(F.normalize(feats.float(), dim=1).numpy(), labels, metric="euclidean"))


def plot_tsne(points, labels, class_ids, names, out):
    """One panel per encoder. `points` maps encoder name -> [N, 2] array, `labels` is shared (the same images)."""
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, len(points), figsize=(2.4 * len(points) + 0.4, 2.7), squeeze=False)
    for ax, (enc, xy) in zip(axes[0], points.items()):
        for j, c in enumerate(class_ids):
            m = labels == c
            ax.scatter(xy[m, 0], xy[m, 1], s=7, color=cmap(j % 10), edgecolor="none", alpha=0.85)
        ax.set_title(NAMES.get(enc, enc), fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=cmap(j % 10), markersize=4, label=names[c]) for j, c in enumerate(class_ids)]
    fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)), frameon=False, fontsize=7)
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def plot_retrieval(enc, query_imgs, query_labels, nbr_imgs, nbr_labels, names, out):
    """Rows are queries: the query, then its k nearest training images. Green frame = same class, red = different."""
    n, k = nbr_imgs.shape[:2]
    fig, axes = plt.subplots(n, k + 1, figsize=(0.95 * (k + 1), 0.95 * n + 0.4), squeeze=False,
                             gridspec_kw={"wspace": 0.06, "hspace": 0.06})
    for i in range(n):
        for j in range(k + 1):
            ax = axes[i, j]
            img = query_imgs[i] if j == 0 else nbr_imgs[i, j - 1]
            ax.imshow(np.transpose(img, (1, 2, 0)))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            same = j > 0 and nbr_labels[i, j - 1] == query_labels[i]
            colour = "#222222" if j == 0 else ("#2E9E4F" if same else "#C0392B")
            for s in ax.spines.values():
                s.set_edgecolor(colour)
                s.set_linewidth(2.2 if j else 1.2)
                s.set_visible(True)
        axes[i, 0].set_ylabel(names[query_labels[i]], rotation=0, ha="right", va="center", fontsize=6.5)
    axes[0, 0].set_title("query", fontsize=7)
    axes[0, 1].set_title(f"{k} nearest training images ({NAMES.get(enc, enc)})", fontsize=7, loc="left")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
