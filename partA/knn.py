import torch
import torch.nn.functional as F

import config


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def extract_features(encoder, loader, layer=None, dtype=torch.float32):
    """Run a frozen encoder over a loader. Returns (features [N, d], labels [N]) on the CPU."""
    layer = layer or config.H_LAYER
    device = _device()
    was_training = encoder.training
    encoder.eval()
    encoder.to(device)
    feats, labels = [], []
    for x, y in loader:
        feats.append(encoder.embed(x.to(device), layer).to(dtype).cpu())
        labels.append(y)
    encoder.train(was_training)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_scores(bank, bank_y, query, num_classes, k=None, temperature=None, chunk=1000):
    """Similarity-weighted k-NN vote on l2-normalized features (cosine similarity).

    Each of the k nearest bank images votes for its class with weight exp(cos / T).
    Returns class scores [Q, num_classes]. No training is involved.
    """
    k = k or config.KNN_K
    temperature = temperature or config.KNN_TEMPERATURE
    device = _device()
    bank = F.normalize(bank.float(), dim=1).to(device)
    bank_y = bank_y.to(device)
    out = []
    for i in range(0, len(query), chunk):
        q = F.normalize(query[i : i + chunk].float(), dim=1).to(device)
        sim, idx = (q @ bank.t()).topk(min(k, len(bank)), dim=1)
        votes = torch.zeros(len(q), num_classes, device=device)
        votes.scatter_add_(1, bank_y[idx], (sim / temperature).exp())
        out.append(votes.cpu())
    return torch.cat(out)


def topk_accuracy(scores, y, ks=(1, 5)):
    top = scores.topk(max(ks), dim=1).indices
    hit = top == y.view(-1, 1)
    return {f"top{k}": hit[:, :k].any(dim=1).float().mean().item() for k in ks}


def per_class_top1(scores, y, num_classes):
    pred = scores.argmax(dim=1)
    acc = []
    for c in range(num_classes):
        m = y == c
        acc.append((pred[m] == c).float().mean().item() if m.any() else float("nan"))
    return acc
