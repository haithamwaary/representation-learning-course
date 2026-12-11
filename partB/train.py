import gc
import json
import os

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, TensorDataset

import config
from augment import save_chain_figure
from callbacks import ColabProgressBar, EpochMetricsCallback, KNNEvalCallback
from datamodule import ImageDataModule
from knn import extract_features, knn_scores, per_class_top1, topk_accuracy
from model import LinearProbe, SimCLR
from utils import apply_config, build_encoder, out_dir, out_path, parse_args, save_encoder, save_results

torch.set_float32_matmul_precision("medium")

# config keys a sweep entry may change; everything else stays fixed across the runs of one sweep
RUN_KEYS = ("LOSS", "TEMPERATURE", "LAM", "RECIPE", "BATCH_SIZE")


def make_dm(dataset, **kwargs):
    kwargs.setdefault("batch_size", config.BATCH_SIZE)
    dm = ImageDataModule(dataset, num_workers=config.NUM_WORKERS, **kwargs)
    dm.prepare_data()
    dm.setup()
    return dm


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def current_setting():
    """The hyperparameters of one SimCLR run, read from config (so a sweep entry can override them)."""
    return {
        "loss": config.LOSS, "temperature": config.TEMPERATURE, "lam": config.LAM, "recipe": list(config.RECIPE),
        "batch_size": config.BATCH_SIZE, "latent_dim": config.LATENT_DIM, "projector_dim": config.PROJECTOR_DIM,
        "learning_rate": config.LEARNING_RATE, "epochs": config.NUM_EPOCHS, "per_class": config.PRETRAIN_PER_CLASS,
    }


# ---------------------------------------------------------------- pretraining

def pretrain_once(name, checkpoint):
    """Train one SimCLR model with the current config. Returns (model, last validation metrics)."""
    pl.seed_everything(config.SEED, workers=True)
    dm = make_dm(config.PRETRAIN_DATASET, per_class=config.PRETRAIN_PER_CLASS)
    model = SimCLR(
        config.LEARNING_RATE, config.WEIGHT_DECAY, config.LATENT_DIM, config.PROJECTOR_DIM,
        config.LOSS, config.TEMPERATURE, config.LAM, config.UNIFORM_T, config.RECIPE,
    )
    callbacks = [ColabProgressBar(refresh_rate=20), EpochMetricsCallback(), KNNEvalCallback()]
    ckpt_dir = out_dir("checkpoints", name)
    if checkpoint:
        callbacks.append(ModelCheckpoint(dirpath=ckpt_dir, save_last=True, save_top_k=0))
    trainer = pl.Trainer(
        logger=TensorBoardLogger(out_dir("tb_logs"), name=config.RUN_NAME, version=name, default_hp_metric=False),
        accelerator=config.ACCELERATOR, devices=config.DEVICES, max_epochs=config.NUM_EPOCHS,
        precision=config.PRECISION, callbacks=callbacks, enable_checkpointing=checkpoint, log_every_n_steps=20,
    )
    last = os.path.join(ckpt_dir, "last.ckpt")
    resume = last if checkpoint and config.RESUME and os.path.exists(last) else None
    trainer.fit(model, dm, ckpt_path=resume)
    keys = ("train_loss", "val_loss", "val_align", "val_uniform", "val_zstd", "val_knn_top1", "val_knn_top5")
    metrics = {k: trainer.callback_metrics[k].item() for k in keys if k in trainer.callback_metrics}
    return model, metrics


def saved_results(run_name=None):
    """The results file of a run (config.RUN_NAME by default), or {} if it does not exist yet."""
    path = out_path("results", f"{run_name or config.RUN_NAME}.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def best_b2_recipe():
    """The recipe of the B2 run with the best validation k-NN top-1 (top-5 breaks a tie)."""
    runs = saved_results("b2_ablation").get("sweep", {})
    if not runs:
        raise FileNotFoundError("RECIPE: best_b2 needs results/b2_ablation.json; run configs/b2_ablation.yaml first")
    name = max(runs, key=lambda n: (runs[n]["val_knn_top1"], runs[n]["val_knn_top5"]))
    print(f"Best B2 recipe: {runs[name]['recipe']} from {name} (val k-NN top-1 {100 * runs[name]['val_knn_top1']:.2f}%)")
    return runs[name]["recipe"]


def run_pretrain():
    """One run (the two full runs of B2): encoder saved as RUN_NAME, metrics in results/RUN_NAME.json.

    A finished run is skipped; an unfinished one resumes from its last checkpoint. RECIPE: best_b2 takes the best
    recipe of the B2 ablation, so the whole final step can run from one Colab cell.
    """
    if config.RUN_NAME in saved_results().get("pretrain", {}):
        print(f"{config.RUN_NAME}: already done, skipped")
        return
    if config.RECIPE == "best_b2":
        config.RECIPE = best_b2_recipe()
    model, metrics = pretrain_once(config.RUN_NAME, checkpoint=True)
    setting = current_setting()
    save_encoder(config.RUN_NAME, model.encoder, setting)
    save_results("pretrain", config.RUN_NAME, {**setting, **metrics})
    print("Pretrain done:", metrics)


def run_sweep():
    """The short runs listed in config.RUNS. Each one changes only the keys it names (RUN_KEYS).

    Every result is saved as soon as its run ends, together with its encoder, and runs already in the results file
    are skipped, so a Colab disconnect loses at most one run.
    """
    done = saved_results().get("sweep", {})
    base = {k: getattr(config, k) for k in RUN_KEYS}
    for run in config.RUNS:
        name = run["name"]
        if name in done:
            print(f"{name}: already done, skipped")
            continue
        extra = set(run) - set(RUN_KEYS) - {"name"}
        if extra:
            raise KeyError(f"run {name}: unknown keys {sorted(extra)}; a run may set {RUN_KEYS}")
        for k in RUN_KEYS:
            setattr(config, k, run.get(k, base[k]))
        model, metrics = pretrain_once(name, checkpoint=False)
        setting = current_setting()
        save_encoder(name, model.encoder, setting)
        save_results("sweep", name, {**setting, **metrics})
        print(f"{name}: val k-NN top-1 {100 * metrics.get('val_knn_top1', float('nan')):.2f}%  {metrics}")
        del model
        free_memory()
    for k in RUN_KEYS:
        setattr(config, k, base[k])


# ---------------------------------------------------------------- evaluation (same protocol as Part A)

def split_features(dm, encoder):
    """Frozen-encoder features of the memory bank (all 90k train), val and test."""
    return (extract_features(encoder, dm.bank_dataloader()), extract_features(encoder, dm.val_dataloader()),
            extract_features(encoder, dm.test_dataloader()))


def todo(section):
    """The (dataset, encoder) pairs of EVAL_DATASETS x EVAL_ENCODERS not yet in the results file, so a rerun after a
    disconnect only does what is missing."""
    done = saved_results().get(section, {})
    for dataset in config.EVAL_DATASETS:
        names = [n for n in config.EVAL_ENCODERS if f"{n}|{dataset}" not in done]
        for n in set(config.EVAL_ENCODERS) - set(names):
            print(f"{section} {n} on {dataset}: already done, skipped")
        if names:
            yield dataset, names


def run_knn():
    for dataset, names in todo("knn"):
        dm = make_dm(dataset)
        for name in names:
            encoder = build_encoder(name)
            (bank_f, bank_y), (val_f, val_y), (test_f, test_y) = split_features(dm, encoder)
            test_scores = knn_scores(bank_f, bank_y, test_f, dm.num_classes)
            result = {
                "val": topk_accuracy(knn_scores(bank_f, bank_y, val_f, dm.num_classes), val_y),
                "test": topk_accuracy(test_scores, test_y),
                "test_per_class_top1": per_class_top1(test_scores, test_y, dm.num_classes),
            }
            save_results("knn", f"{name}|{dataset}", result)
            print(f"k-NN {name} on {dataset}: val {result['val']} test {result['test']}")
            free_memory()


def fit_probe(train, val, test, num_classes, wd):
    """Linear probe on standardized cached features (as in Part A)."""
    (tf, ty), (vf, vy), (sf, sy) = train, val, test
    mean, std = tf.mean(0, keepdim=True), tf.std(0, keepdim=True).clamp_min(1e-6)
    loader = lambda f, y, shuffle: DataLoader(TensorDataset((f - mean) / std, y), batch_size=config.PROBE_BATCH_SIZE, shuffle=shuffle)
    pl.seed_everything(config.SEED, workers=True)
    probe = LinearProbe(tf.shape[1], num_classes, config.PROBE_LR, wd)
    trainer = pl.Trainer(
        max_epochs=config.PROBE_EPOCHS, accelerator=config.ACCELERATOR, devices=config.DEVICES, precision="32-true",
        logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
    )
    trainer.fit(probe, loader(tf, ty, True), loader(vf, vy, False))
    val_m = trainer.validate(probe, loader(vf, vy, False), verbose=False)[0]
    test_m = trainer.test(probe, loader(sf, sy, False), verbose=False)[0]
    return {"weight_decay": wd, "val_top1": val_m["val_top1"], "val_top5": val_m["val_top5"],
            "test_top1": test_m["test_top1"], "test_top5": test_m["test_top5"]}


def run_linear_probe():
    for dataset, names in todo("linear_probe"):
        dm = make_dm(dataset)
        for name in names:
            train, val, test = split_features(dm, build_encoder(name))
            fits = [fit_probe(train, val, test, dm.num_classes, wd) for wd in config.PROBE_WDS]
            best = max(fits, key=lambda r: r["val_top1"])  # weight decay chosen on validation
            save_results("linear_probe", f"{name}|{dataset}", best)
            print(f"Linear probe {name} on {dataset}: {best}")
            free_memory()


# ---------------------------------------------------------------- figures

def run_visualize():
    """Example augmentation chains for the report: the default recipe and each ablated augmentation alone."""
    from augment import ABLATION_POOL, DEFAULT_RECIPE

    dm = make_dm(config.PRETRAIN_DATASET)
    idx = np.random.RandomState(config.SEED).choice(len(dm.val_idx), 3, replace=False)
    images = torch.as_tensor(dm.x[dm.val_idx[idx]]).float() / 255
    recipes = {"default": DEFAULT_RECIPE, **{name: [name] for name in ABLATION_POOL}}
    torch.manual_seed(config.SEED)
    save_chain_figure(images, recipes, out_path("figures", "augmentation_chains.png"))


RUNNERS = {"pretrain": run_pretrain, "sweep": run_sweep, "knn": run_knn, "linear_probe": run_linear_probe, "visualize": run_visualize}

if __name__ == "__main__":
    args = parse_args()
    if args.config:
        apply_config(args.config)
    print(f"Run {config.RUN_NAME}: modes {args.mode or config.MODES}, outputs in {config.OUTPUT_DIR}")
    for mode in args.mode or config.MODES:
        RUNNERS[mode]()
