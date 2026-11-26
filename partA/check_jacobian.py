"""Sanity check: the random-projection estimate of ||dh/dx||_F^2 must match the exact value on average.

    python check_jacobian.py
"""
import torch

import config
from model import ContractiveAE


def exact_penalty(model, x):
    total = 0.0
    for xi in x:  # full Jacobian [latent_dim, 3, 64, 64] per image
        jac = torch.autograd.functional.jacobian(lambda t: model.encoder(t.unsqueeze(0))[0], xi)
        total += jac.pow(2).sum().item()
    return total / len(x)


if __name__ == "__main__":
    torch.manual_seed(config.SEED)
    model = ContractiveAE(1e-3, 0.0, 32, 1.0, 1)
    x = torch.randn(4, config.IN_CHANNELS, config.IMG_SIZE, config.IMG_SIZE)
    exact = exact_penalty(model, x)
    runs = []
    for n_proj in (1, 4):
        model.hparams.n_proj = n_proj
        estimates = torch.stack([model.jacobian_penalty(x).detach() for _ in range(400)])
        runs.append((n_proj, estimates.mean().item(), estimates.std().item()))
    print(f"exact ||J||_F^2 (batch mean): {exact:.4f}")
    for n_proj, mean, std in runs:
        print(f"n_proj={n_proj}: estimate mean {mean:.4f} (std of one estimate {std:.4f}), relative error of mean {abs(mean - exact) / exact:.2%}")
