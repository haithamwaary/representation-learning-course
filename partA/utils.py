import argparse
import json
import os

import torch
import yaml

import config
from model import ConvEncoder

MODES = ("pretrain", "tune", "knn", "linear_probe", "finetune", "robustness", "analyze", "lambda_sweep")


def parse_args():
    parser = argparse.ArgumentParser(description="Part A: contractive autoencoder on Tiny-ImageNet.")
    parser.add_argument("--config", help="YAML file whose keys override config.py (one file per run).")
    parser.add_argument(
        "--mode", nargs="+", choices=MODES,
        help=(
            "pretrain: train the contractive AE and save its encoder. "
            "tune: Optuna search, selected by k-NN accuracy. "
            "knn / linear_probe / finetune: the evaluation protocol for config.ENCODER_NAME "
            "(None = random init; finetune from None is the supervised baseline). "
            "robustness: corrupted-input test. analyze: t-SNE, retrieval grids and retrieval precision for the report. "
            "lambda_sweep: short runs that change only lambda, judged by k-NN. Default: config.MODES."
        ),
    )
    return parser.parse_args()


def apply_config(path):
    with open(path) as f:
        overrides = yaml.safe_load(f) or {}
    for key, value in overrides.items():
        if not hasattr(config, key):
            raise KeyError(f"{path}: unknown config key {key!r}")
        setattr(config, key, value)


def out_path(*parts):
    path = os.path.join(config.OUTPUT_DIR, *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def out_dir(*parts):
    path = os.path.join(config.OUTPUT_DIR, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def save_results(section, key, value):
    """Merge one result into outputs/results/<RUN_NAME>.json under results[section][key]."""
    path = out_path("results", f"{config.RUN_NAME}.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    data.setdefault(section, {})[key] = value
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def save_encoder(name, encoder, meta):
    torch.save(encoder.state_dict(), out_path("encoders", f"{name}.pt"))
    with open(out_path("encoders", f"{name}.json"), "w") as f:
        json.dump(meta, f, indent=2)


def encoder_info(name):
    """(path, latent_dim) of a saved encoder. None means random init with config.LATENT_DIM."""
    if name is None:
        return None, config.LATENT_DIM
    path = out_path("encoders", f"{name}.pt")
    meta = json.load(open(out_path("encoders", f"{name}.json")))
    return path, meta["latent_dim"]


def build_encoder(name):
    """A ConvEncoder loaded from a saved file, or randomly initialized with the fixed seed."""
    path, latent_dim = encoder_info(name)
    torch.manual_seed(config.SEED)
    encoder = ConvEncoder(latent_dim)
    if path is not None:
        encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return encoder
