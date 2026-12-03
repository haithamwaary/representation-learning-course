import gc
import json
import os

import numpy as np
import optuna
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, TensorDataset

import config
import analysis
from callbacks import ColabProgressBar, EpochMetricsCallback, KNNEvalCallback
from corruptions import CORRUPTIONS, corrupt
from datamodule import ImageDataModule
from knn import extract_features, knn_scores, per_class_top1, topk_accuracy
from model import ContractiveAE, EncoderClassifier, LinearProbe
from utils import apply_config, build_encoder, encoder_info, out_dir, out_path, parse_args, save_encoder, save_results

torch.set_float32_matmul_precision("medium")


def make_dm(dataset, **kwargs):
    kwargs.setdefault("batch_size", config.BATCH_SIZE)
    dm = ImageDataModule(dataset, num_workers=config.NUM_WORKERS, **kwargs)
    dm.prepare_data()
    dm.setup()
    return dm


def tb_logger(name):
    return TensorBoardLogger(out_dir("tb_logs"), name=config.RUN_NAME, version=name, default_hp_metric=False)


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def default_hparams():
    return {
        "learning_rate": config.LEARNING_RATE,
        "latent_dim": config.LATENT_DIM,
        "lambda_contractive": config.LAMBDA_CONTRACTIVE,
        "n_proj": config.N_PROJ,
    }


# ---------------------------------------------------------------- pretraining

def pretrain_once(hparams, tag, checkpoint):
    """Train one contractive AE. Returns (model, val metrics). Labels are never used for the loss."""
    pl.seed_everything(config.SEED, workers=True)
    dm = make_dm(config.PRETRAIN_DATASET, n_train=config.PRETRAIN_N)
    model = ContractiveAE(
        hparams["learning_rate"], config.WEIGHT_DECAY, hparams["latent_dim"],
        hparams["lambda_contractive"], hparams["n_proj"],
    )
    callbacks = [ColabProgressBar(refresh_rate=20), EpochMetricsCallback(), KNNEvalCallback()]
    ckpt_dir = out_dir("checkpoints", config.RUN_NAME)
    if checkpoint:
        callbacks.append(ModelCheckpoint(dirpath=ckpt_dir, save_last=True, save_top_k=0))
    trainer = pl.Trainer(
        logger=tb_logger(tag), accelerator=config.ACCELERATOR, devices=config.DEVICES,
        max_epochs=config.NUM_EPOCHS, precision=config.PRECISION, callbacks=callbacks,
        enable_checkpointing=checkpoint, log_every_n_steps=20,
    )
    last = os.path.join(ckpt_dir, "last.ckpt")
    resume = last if checkpoint and config.RESUME and os.path.exists(last) else None
    trainer.fit(model, dm, ckpt_path=resume)
    metrics = {k: trainer.callback_metrics[k].item() for k in ("val_recon", "val_knn_top1", "val_knn_top5")}
    for k in ("train_recon", "train_penalty"):  # last-epoch training terms (no penalty is logged when lambda = 0)
        if k in trainer.callback_metrics:
            metrics[k] = trainer.callback_metrics[k].item()
    return model, metrics


def run_pretrain():
    hparams = default_hparams()
    model, metrics = pretrain_once(hparams, config.RUN_NAME, checkpoint=True)
    save_encoder(config.RUN_NAME, model.encoder, hparams)
    save_results("pretrain", config.PRETRAIN_DATASET, {**hparams, **metrics, "epochs": config.NUM_EPOCHS})
    print("Pretrain done:", metrics)


def run_tune():
    optuna.logging.set_verbosity(optuna.logging.INFO)
    db = os.path.abspath(out_path("optuna", f"{config.RUN_NAME}.db")).replace("\\", "/")
    study = optuna.create_study(
        study_name=config.RUN_NAME, storage=f"sqlite:///{db}", load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
    )
    if not study.trials:  # the default setting is always trial 0
        study.enqueue_trial({k: v for k, v in default_hparams().items()})
    space = config.TUNE_SPACE

    def objective(trial):
        hp = {
            "lambda_contractive": trial.suggest_float("lambda_contractive", *space["lambda_contractive"], log=True),
            "learning_rate": trial.suggest_float("learning_rate", *space["learning_rate"], log=True),
            "latent_dim": trial.suggest_categorical("latent_dim", space["latent_dim"]),
            "n_proj": trial.suggest_categorical("n_proj", space["n_proj"]),
        }
        model, metrics = pretrain_once(hp, f"trial_{trial.number:03d}", checkpoint=False)
        trial.set_user_attr("val_recon", metrics["val_recon"])  # logged for every trial, never used to select
        trial.set_user_attr("val_knn_top5", metrics["val_knn_top5"])
        del model
        free_memory()
        return metrics["val_knn_top1"]  # selection criterion: representation quality

    done = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    study.optimize(objective, n_trials=max(config.N_TRIALS - done, 0))
    csv = out_path("results", f"{config.RUN_NAME}_trials.csv")
    study.trials_dataframe().to_csv(csv, index=False)
    print("Best trial:", study.best_trial.params, "val k-NN top-1", study.best_value, "->", csv)


def run_lambda_sweep():
    """One-factor test: every setting fixed, only lambda changes. Short (proxy) runs judged by validation k-NN.

    Each result is saved as soon as its run ends, and values already in the results file are skipped,
    so a Colab disconnect loses at most one run.
    """
    path = out_path("results", f"{config.RUN_NAME}.json")
    done = json.load(open(path)).get("lambda_sweep", {}) if os.path.exists(path) else {}
    for lam in config.LAMBDA_SWEEP:
        key = f"{lam:g}"
        if key in done:
            print(f"lambda {key}: already done, skipped")
            continue
        hp = {**default_hparams(), "lambda_contractive": lam}
        model, metrics = pretrain_once(hp, f"lambda_{key}", checkpoint=False)
        if "train_penalty" in metrics:  # how big the penalty term is next to the reconstruction term
            metrics["weighted_penalty"] = lam * metrics["train_penalty"]
        save_results("lambda_sweep", key, {**hp, **metrics, "epochs": config.NUM_EPOCHS, "n_train": config.PRETRAIN_N})
        print(f"lambda {key}: val k-NN top-1 {100 * metrics['val_knn_top1']:.2f}%, val recon {metrics['val_recon']:.4f}")
        del model
        free_memory()


# ---------------------------------------------------------------- evaluation protocol

def split_features(dm, encoder, layer=None):
    """Frozen-encoder features of the memory bank (all train), val and test."""
    bank = extract_features(encoder, dm.bank_dataloader(), layer)
    val = extract_features(encoder, dm.val_dataloader(), layer)
    test = extract_features(encoder, dm.test_dataloader(), layer)
    return bank, val, test


def run_knn():
    for dataset in config.EVAL_DATASETS:
        pl.seed_everything(config.SEED, workers=True)
        dm = make_dm(dataset)
        encoder = build_encoder(config.ENCODER_NAME)
        (bank_f, bank_y), (val_f, val_y), (test_f, test_y) = split_features(dm, encoder)
        val_scores = knn_scores(bank_f, bank_y, val_f, dm.num_classes)
        test_scores = knn_scores(bank_f, bank_y, test_f, dm.num_classes)
        result = {
            "h_layer": config.H_LAYER,
            "val": topk_accuracy(val_scores, val_y),
            "test": topk_accuracy(test_scores, test_y),
            "test_per_class_top1": per_class_top1(test_scores, test_y, dm.num_classes),
        }
        if dataset == config.PRETRAIN_DATASET:  # which layer should be h? compare on val with a small bank
            by_layer = {}
            for layer in ("bottleneck", "flat"):
                bf, by = extract_features(encoder, dm.bank_dataloader(config.KNN_BANK_N), layer, torch.float16)
                vf, vy = extract_features(encoder, dm.val_dataloader(), layer, torch.float16)
                by_layer[layer] = topk_accuracy(knn_scores(bf, by, vf, dm.num_classes), vy)["top1"]
            result["val_top1_by_layer"] = by_layer
        save_results("knn", dataset, result)
        print(f"k-NN {config.ENCODER_NAME} on {dataset}: val {result['val']} test {result['test']}")


def fit_probe(train, val, test, num_classes, wd):
    """Linear probe on standardized cached features. Returns (result, probe, mean, std)."""
    (tf, ty), (vf, vy), (sf, sy) = train, val, test
    mean, std = tf.mean(0, keepdim=True), tf.std(0, keepdim=True).clamp_min(1e-6)
    norm = lambda f: (f - mean) / std
    loader = lambda f, y, shuffle: DataLoader(TensorDataset(norm(f), y), batch_size=config.PROBE_BATCH_SIZE, shuffle=shuffle)
    pl.seed_everything(config.SEED, workers=True)
    probe = LinearProbe(tf.shape[1], num_classes, config.PROBE_LR, wd)
    trainer = pl.Trainer(
        max_epochs=config.PROBE_EPOCHS, accelerator=config.ACCELERATOR, devices=config.DEVICES, precision="32-true",
        logger=False, enable_checkpointing=False, enable_progress_bar=False, enable_model_summary=False,
    )
    trainer.fit(probe, loader(tf, ty, True), loader(vf, vy, False))
    val_m = trainer.validate(probe, loader(vf, vy, False), verbose=False)[0]
    test_m = trainer.test(probe, loader(sf, sy, False), verbose=False)[0]
    result = {
        "weight_decay": wd, "val_top1": val_m["val_top1"], "val_top5": val_m["val_top5"],
        "test_top1": test_m["test_top1"], "test_top5": test_m["test_top5"],
    }
    return result, probe.cpu().eval(), mean, std


def best_probe(train, val, test, num_classes):
    """Try every weight decay, keep the one with the best validation top-1."""
    fits = [fit_probe(train, val, test, num_classes, wd) for wd in config.PROBE_WDS]
    return max(fits, key=lambda f: f[0]["val_top1"])


def run_linear_probe():
    for dataset in config.EVAL_DATASETS:
        dm = make_dm(dataset)
        encoder = build_encoder(config.ENCODER_NAME)
        train, val, test = split_features(dm, encoder)
        result, *_ = best_probe(train, val, test, dm.num_classes)
        save_results("linear_probe", dataset, {"h_layer": config.H_LAYER, **result})
        print(f"Linear probe {config.ENCODER_NAME} on {dataset}: {result}")


def run_finetune():
    path, latent_dim = encoder_info(config.ENCODER_NAME)
    for dataset in config.EVAL_DATASETS:
        for fraction in config.LABEL_FRACTIONS:
            runs = []
            for lr in config.FINETUNE_LRS:
                pl.seed_everything(config.SEED, workers=True)
                dm = make_dm(dataset, batch_size=config.FINETUNE_BATCH_SIZE, label_fraction=fraction, train_aug=True)
                model = EncoderClassifier(
                    dm.num_classes, latent_dim, path, lr, config.HEAD_LR_MULT if path else 1,
                    config.FINETUNE_WEIGHT_DECAY, config.H_LAYER,
                )
                name = f"{dataset}_f{fraction}_lr{lr}"
                ckpt = ModelCheckpoint(
                    dirpath=out_dir("checkpoints", config.RUN_NAME, name),
                    monitor="val_top1", mode="max", save_top_k=1,
                )
                trainer = pl.Trainer(
                    logger=tb_logger(name), accelerator=config.ACCELERATOR, devices=config.DEVICES,
                    max_epochs=config.FINETUNE_EPOCHS[fraction], precision=config.PRECISION,
                    callbacks=[ColabProgressBar(refresh_rate=20), EpochMetricsCallback(), ckpt],
                    log_every_n_steps=10,
                )
                trainer.fit(model, dm)
                test = trainer.test(model, dm, ckpt_path="best", verbose=False)[0]  # weights of the best val epoch
                runs.append({
                    "encoder_lr": lr, "n_train_images": len(dm.train_idx), "val_top1": ckpt.best_model_score.item(),
                    "test_top1": test["test_top1"], "test_top5": test["test_top5"], "checkpoint": ckpt.best_model_path,
                })
                free_memory()
            best = max(runs, key=lambda r: r["val_top1"])  # learning rate chosen on val, test reported
            save_results("finetune", f"{dataset}_{fraction}", {**best, "all_lrs": runs})
            print(f"Fine-tune {config.ENCODER_NAME} {dataset} {fraction:.0%}: {best}")


def run_robustness():
    dataset = config.PRETRAIN_DATASET
    dm = make_dm(dataset)
    test_x, test_y = dm.tensors("test")
    corrupted = {"clean": test_x}
    for family, levels in CORRUPTIONS.items():
        for level in levels:  # the same corrupted images are fed to every encoder
            corrupted[f"{family}_{level}"] = corrupt(test_x, family, level, seed=config.SEED)
    for name in config.ROBUSTNESS_ENCODERS:
        encoder = build_encoder(name)
        print(f"Robustness encoder {name}: latent dim {encoder_info(name)[1]}")  # a random encoder takes its width from config
        (bank_f, bank_y), val, test = split_features(dm, encoder)
        result, probe, mean, std = best_probe((bank_f, bank_y), val, test, dm.num_classes)
        table = {}
        for key, x in corrupted.items():
            feats, y = extract_features(encoder, dm.loader_from_tensors(x, test_y))
            with torch.no_grad():
                logits = probe((feats - mean) / std)
            table[key] = {
                "knn_top1": topk_accuracy(knn_scores(bank_f, bank_y, feats, dm.num_classes), y)["top1"],
                "probe_top1": topk_accuracy(logits, y)["top1"],
            }
        save_results("robustness", str(name), table)
        print(f"Robustness {name}: clean {table['clean']}")
        free_memory()


def run_analyze():
    """Extra evidence for A5, from the frozen encoders: t-SNE of 10 classes, retrieval grids, precision@5, effective rank."""
    dm = make_dm(config.PRETRAIN_DATASET)
    names = analysis.class_names()
    rng = np.random.RandomState(config.SEED)
    labels = dm.test_y  # numpy, in the same order as the test loader
    present = np.unique(labels)
    class_ids = np.sort(rng.choice(present, min(config.ANALYZE_TSNE_CLASSES, len(present)), replace=False))
    query_idx = np.sort(rng.choice(len(labels), config.ANALYZE_QUERIES, replace=False))  # the same queries for every encoder
    bank_images = dm.x[dm.full_train_idx]
    test_images = dm.test_x
    sub = np.where(np.isin(labels, class_ids))[0]
    points, summary = {}, {}
    for name in config.ANALYZE_ENCODERS:
        encoder = build_encoder(name)
        (bank_f, bank_y), _, (test_f, test_y) = split_features(dm, encoder)
        idx = analysis.nearest(bank_f, test_f, config.ANALYZE_K)
        points[str(name)] = analysis.tsne_embedding(test_f[sub], config.SEED)
        summary[str(name)] = {
            f"precision_at_{config.ANALYZE_K}": analysis.precision_at_k(bank_y, test_y, idx),
            "effective_rank": analysis.effective_rank(test_f),
            "feature_width": test_f.shape[1],
            "silhouette_tsne_classes": analysis.silhouette(test_f[sub], test_y[sub].numpy()),
        }
        q = query_idx
        analysis.plot_retrieval(
            str(name), test_images[q], test_y[q].numpy(), bank_images[idx[q].numpy()], bank_y[idx[q]].numpy(), names,
            out_path("figures", f"retrieval_{name}.png"),
        )
        print(f"Analyze {name}: {summary[str(name)]}")
        free_memory()
    analysis.plot_tsne(points, labels[sub], class_ids, names, out_path("figures", "tsne.png"))
    save_results("analyze", "summary", {**summary, "tsne_classes": [names[c] for c in class_ids], "query_indices": query_idx.tolist()})


RUNNERS = {
    "pretrain": run_pretrain, "tune": run_tune, "knn": run_knn,
    "linear_probe": run_linear_probe, "finetune": run_finetune, "robustness": run_robustness, "analyze": run_analyze,
    "lambda_sweep": run_lambda_sweep,
}

if __name__ == "__main__":
    args = parse_args()
    if args.config:
        apply_config(args.config)
    print(f"Run {config.RUN_NAME}: modes {args.mode or config.MODES}, outputs in {config.OUTPUT_DIR}")
    for mode in args.mode or config.MODES:
        RUNNERS[mode]()
