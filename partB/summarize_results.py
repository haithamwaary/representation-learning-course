"""Tables of the Part B results, read from the small result files in results/ (written by the Colab runs).

    python summarize_results.py            # every table
    python summarize_results.py b1 b2      # only some of them

Each function returns a pandas DataFrame (numbers in %), so the analysis notebook can display it, and make_plots.py
can plot it. Part A numbers for comparison are read from ../partA/results/.
"""
import glob
import json
import math
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PARTA_RES = os.path.join(HERE, "..", "partA", "results")
DATASETS = ["tinyimagenet", "cifar100"]
DATASET_NAMES = {"tinyimagenet": "Tiny-ImageNet", "cifar100": "CIFAR-100"}
LOSS_NAMES = {"nt_xent": "NT-Xent", "dcl": "DCL", "align_uniform": "Align + unif"}
POOL = ["crop", "color", "gray", "blur", "cutout"]
DEFAULT_RECIPE = ["crop", "flip", "color", "gray", "blur"]
DEFAULT_REF = "ntxent_t0.05"  # the B1 run that is NT-Xent at the B2 setting with the default recipe
N_VAL = N_TEST = 10_000

# which encoder is which (short runs: the best setting of each loss; full runs: the two final models)
B1_BEST = {"nt_xent": "ntxent_t0.05", "dcl": "dcl_t0.05", "align_uniform": "au_l1"}
FINAL = {"final_default": "SimCLR, default recipe", "final_best": "SimCLR, best recipe"}
PARTA = {"eval_random": "Random encoder (Part A)", "eval_cae_final": "Contractive AE (Part A)"}


def load():
    """{file name without .json: contents} for every result file of Part B."""
    return {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(os.path.join(RES, "*.json"))
            if not p.endswith("tinyimagenet_classes.json")}


def load_parta():
    return {name: json.load(open(os.path.join(PARTA_RES, f"{name}.json")))
            for name in ("eval_random", "eval_cae_final", "eval_vanilla_ae", "eval_supervised")}


def se(p, n=N_TEST):
    """Standard error (in points) of an accuracy p in [0, 1] measured on n images."""
    return 100 * math.sqrt(p * (1 - p) / n)


def recipe_name(recipe):
    return "default" if list(recipe) == DEFAULT_RECIPE else " + ".join(recipe)


# ---------------------------------------------------------------- B1
def _run_row(name, r):
    return {
        "run": name, "loss": LOSS_NAMES[r["loss"]],
        "tau": r["temperature"] if r["loss"] != "align_uniform" else None,
        "lambda": r["lam"] if r["loss"] == "align_uniform" else None,
        "batch": r["batch_size"], "recipe": recipe_name(r["recipe"]),
        "knn_top1": 100 * r["val_knn_top1"], "knn_top5": 100 * r["val_knn_top5"],
        "align": r["val_align"], "uniform": r["val_uniform"], "z_std": r["val_zstd"], "train_loss": r["train_loss"],
    }


def b1(res=None):
    """B1 tuning: every short run, validation k-NN (20k bank) and the representation checks."""
    res = res or load()
    df = pd.DataFrame([_run_row(n, r) for n, r in res["b1_tune"]["sweep"].items()])
    df["best_of_loss"] = df["knn_top1"] == df.groupby("loss")["knn_top1"].transform("max")
    return df.sort_values(["loss", "tau", "lambda"]).reset_index(drop=True)


def batch(res=None):
    """B1 batch size: the best setting of each loss at batch 256 (from tuning) and at batch 64."""
    res = res or load()
    t, b64 = res["b1_tune"]["sweep"], res["b1_batch64"]["sweep"]
    rows = []
    for loss, name in B1_BEST.items():
        a, b = t[name], b64[f"{name}_b64"]
        rows.append({"loss": LOSS_NAMES[loss], "setting": name.split("_")[1],
                     "knn_256": 100 * a["val_knn_top1"], "knn_64": 100 * b["val_knn_top1"],
                     "change": 100 * (b["val_knn_top1"] - a["val_knn_top1"]),
                     "z_std_256": a["val_zstd"], "z_std_64": b["val_zstd"]})
    return pd.DataFrame(rows)


def _eval_rows(ev, names, key="{name}|{ds}"):
    rows = []
    for name, label in names.items():
        for ds in DATASETS:
            k, p = ev["knn"].get(key.format(name=name, ds=ds)), ev["linear_probe"].get(key.format(name=name, ds=ds))
            if k is None or p is None:
                continue
            rows.append({"encoder": label, "dataset": DATASET_NAMES[ds],
                         "knn_top1": 100 * k["test"]["top1"], "knn_top5": 100 * k["test"]["top5"],
                         "probe_top1": 100 * p["test_top1"], "probe_top5": 100 * p["test_top5"],
                         "probe_wd": p["weight_decay"]})
    return rows


def _parta_rows(parta):
    """Part A result files are one per encoder, keyed by dataset only."""
    rows = []
    for name, label in PARTA.items():
        rows += _eval_rows(parta[name], {name: label}, key="{ds}")
    return rows


def evaluation(res=None, which="b1_eval", with_parta=True):
    """Test-set k-NN (90k bank) and linear probe, top-1 / top-5, on both datasets.

    which = "b1_eval" (best short run of each loss) or "eval_final" (the two full runs)."""
    res = res or load()
    names = ({B1_BEST[l]: f"{LOSS_NAMES[l]} (short run)" for l in B1_BEST} if which == "b1_eval" else FINAL)
    rows = _eval_rows(res[which], names)
    if with_parta:
        rows = _parta_rows(load_parta()) + rows
    return pd.DataFrame(rows)


def supervised_reference():
    """Part A supervised encoder trained from scratch with 100% of the labels (fine-tuned): test top-1 / top-5."""
    ft = load_parta()["eval_supervised"]["finetune"]
    return {ds: (100 * ft[f"{ds}_1.0"]["test_top1"], 100 * ft[f"{ds}_1.0"]["test_top5"]) for ds in DATASETS}


def collapse(res=None):
    """Alignment, uniformity and per-dimension std of the normalised z on the validation split, for every model
    that was evaluated (best short run of each loss, its batch-64 run, and the two full runs)."""
    res = res or load()
    rows = []
    for loss, name in B1_BEST.items():
        rows.append({"model": f"{LOSS_NAMES[loss]}, short, batch 256", **_checks(res["b1_tune"]["sweep"][name])})
        rows.append({"model": f"{LOSS_NAMES[loss]}, short, batch 64", **_checks(res["b1_batch64"]["sweep"][f"{name}_b64"])})
    for name, label in FINAL.items():
        rows.append({"model": label + " (full)", **_checks(res[name]["pretrain"][name])})
    return pd.DataFrame(rows)


def _checks(r):
    return {"val_knn_top1": 100 * r["val_knn_top1"], "align": r["val_align"], "uniform": r["val_uniform"],
            "z_std": r["val_zstd"]}


# ---------------------------------------------------------------- B2
def b2(res=None):
    """B2: every ablation run plus the default recipe at the same setting (the B1 run ntxent_t0.05)."""
    res = res or load()
    runs = dict(res["b2_ablation"]["sweep"])
    runs["default (B1 " + DEFAULT_REF + ")"] = res["b1_tune"]["sweep"][DEFAULT_REF]
    df = pd.DataFrame([{**_run_row(n, r), "has_crop": "crop" in r["recipe"], "n_aug": len(r["recipe"])} for n, r in runs.items()])
    return df.sort_values("knn_top1", ascending=False).reset_index(drop=True)


def b2_matrix(res=None, metric="knn_top1"):
    """5x5 matrix for the heatmap: diagonal = one augmentation alone, off-diagonal = the pair (symmetric)."""
    res = res or load()
    runs = res["b2_ablation"]["sweep"]
    m = pd.DataFrame(index=POOL, columns=POOL, dtype=float)
    for r in runs.values():
        rec = r["recipe"]
        if len(rec) == 1 and rec[0] in POOL:
            m.loc[rec[0], rec[0]] = 100 * r[f"val_{metric}"]
        elif len(rec) == 2 and set(rec) <= set(POOL):
            m.loc[rec[0], rec[1]] = m.loc[rec[1], rec[0]] = 100 * r[f"val_{metric}"]
    return m


def final(res=None):
    """The two full runs: setting and last validation metrics."""
    res = res or load()
    rows = []
    for name, label in FINAL.items():
        r = res[name]["pretrain"][name]
        rows.append({"model": label, "recipe": recipe_name(r["recipe"]), "epochs": r["epochs"],
                     "images": "90k" if r["per_class"] is None else f"{200 * r['per_class'] // 1000}k",
                     **_checks(r), "val_knn_top5": 100 * r["val_knn_top5"], "train_loss": r["train_loss"]})
    return pd.DataFrame(rows)


SECTIONS = {
    "b1": b1, "batch": batch, "b1_eval": lambda res: evaluation(res, "b1_eval"), "collapse": collapse,
    "b2": b2, "b2_matrix": b2_matrix, "final": final, "final_eval": lambda res: evaluation(res, "eval_final"),
}

if __name__ == "__main__":
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    res = load()
    for name in sys.argv[1:] or SECTIONS:
        print(f"\n=== {name} ===")
        print(SECTIONS[name](res).round(3).to_string(index=name == "b2_matrix"))
