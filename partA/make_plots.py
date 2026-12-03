"""Figures and tables for the report. Reads the small result files in results/, writes PNGs to results/figures/
and markdown/CSV tables to results/tables/.

    python make_plots.py            # everything
    python make_plots.py tuning     # A2: validation reconstruction error vs k-NN accuracy across trials
    python make_plots.py labeleff   # A4: accuracy vs label fraction (top-1 and top-5)
    python make_plots.py robustness # A4 bonus: accuracy under corruptions, relative to clean
    python make_plots.py perclass   # A5: per-class k-NN accuracy, best and worst classes
    python make_plots.py tables     # A3: the full protocol table, one per dataset
    python make_plots.py lambda     # optional lambda sweep: k-NN, reconstruction and penalty size against lambda
    python make_plots.py names      # one-off: write results/tinyimagenet_classes.json (needs nltk + the dataset)

Every plotting function is importable, so the analysis notebook can call it and change the arguments.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from summarize_results import DATASETS, FILES, FRACTIONS, get, load, se

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FIG = os.path.join(RES, "figures")
TAB = os.path.join(RES, "tables")

# One colour and one marker per entity, the same in every figure (Okabe-Ito, colour-blind safe).
COLORS = {"cae_final": "#0072B2", "vanilla_ae": "#E69F00", "supervised": "#009E73", "random": "#7F7F7F"}
MARKERS = {"cae_final": "o", "vanilla_ae": "s", "supervised": "^", "random": "D"}
NAMES = {"cae_final": "Contractive AE", "vanilla_ae": "Vanilla AE", "supervised": "Supervised (scratch)", "random": "Random frozen"}
DATASET_NAMES = {"tinyimagenet": "Tiny-ImageNet", "cifar100": "CIFAR-100"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E5E8", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5,
})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))
    return path


# ---------------------------------------------------------------- A2: tuning
def plot_tuning(csv=None, out="a2_recon_vs_knn.png"):
    df = pd.read_csv(csv or os.path.join(RES, "tune_trials.csv"))
    df = df[df["state"] == "COMPLETE"].reset_index(drop=True)
    recon, knn = df["user_attrs_val_recon"], df["value"] * 100
    r, rp = pearsonr(recon, knn)
    rho, sp = spearmanr(recon, knn)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    sc = ax.scatter(recon, knn, c=df["params_latent_dim"], cmap="viridis", s=36, edgecolor="k", linewidth=0.4)
    best = df["value"].idxmax()
    ax.scatter(recon[best], knn[best], s=140, facecolor="none", edgecolor="red", linewidth=1.5, label="selected (best k-NN)")
    ax.set_xlabel("validation reconstruction MSE")
    ax.set_ylabel("validation k-NN top-1 (%)")
    ax.legend(loc="lower left", fontsize=7)
    fig.colorbar(sc, ax=ax, label="latent dim")
    fig.tight_layout()
    _save(fig, out)
    print(f"{len(df)} trials | Pearson r = {r:.2f} (p={rp:.2f}) | Spearman rho = {rho:.2f} (p={sp:.2f})")
    print(f"k-NN range {knn.min():.2f}-{knn.max():.2f}%, recon range {recon.min():.3f}-{recon.max():.3f}")
    print(f"best by k-NN: trial {df.loc[best, 'number']} ({knn[best]:.2f}%, recon {recon[best]:.3f})")
    print(f"best by recon: trial {df.loc[recon.idxmin(), 'number']} (recon {recon.min():.3f}, k-NN {knn[recon.idxmin()]:.2f}%)")
    cols = ["number", "value", "user_attrs_val_recon", "params_lambda_contractive", "params_latent_dim", "params_learning_rate", "params_n_proj", "duration"]
    print("\nTop 6 by k-NN:\n", df.sort_values("value", ascending=False)[cols].head(6).to_string(index=False))
    print("\nMean k-NN (%) by latent_dim:\n", (df.groupby("params_latent_dim")["value"].mean() * 100).round(2).to_string())
    df["lam_bin"] = pd.cut(df["params_lambda_contractive"], [0, 1e-4, 1e-3, 1e-2, 1.0])
    print("\nMean k-NN (%) by lambda bin:\n", (df.groupby("lam_bin", observed=True)["value"].mean() * 100).round(2).to_string())


# ---------------------------------------------------------------- A4: label efficiency
def plot_labeleff(res=None, metric="top1", encoders=("cae_final", "vanilla_ae", "supervised"), out=None):
    """Top row: accuracy against the fraction of labels used for fine-tuning (95% binomial bars on the 10k test set).
    Bottom row: the same, as a gap to the supervised baseline in points. A bar that crosses zero is a tie."""
    res = res or load()
    out = out or f"a4_label_efficiency_{metric}.png"
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.8), sharex=True, gridspec_kw={"height_ratios": [1.5, 1]})
    x = np.array([1, 10, 100])
    for col, ds in enumerate(DATASETS):
        acc = {e: np.array([get(res, e, "finetune", f"{ds}_{fr}", metric) for fr in FRACTIONS], dtype=float) for e in encoders}
        for j, enc in enumerate(encoders):
            err = 1.96 * np.array([se(v) for v in acc[enc]])
            axes[0, col].errorbar(x * (1 + 0.07 * (j - 1)), 100 * acc[enc], yerr=err, color=COLORS[enc], marker=MARKERS[enc], capsize=2,
                                  label=NAMES[enc], linewidth=1.4)
            if enc != "supervised":
                gap = 100 * (acc[enc] - acc["supervised"])
                gerr = 1.96 * np.hypot([se(v) for v in acc[enc]], [se(v) for v in acc["supervised"]])
                axes[1, col].errorbar(x * (1 + 0.07 * (j - 0.5)), gap, yerr=gerr, color=COLORS[enc], marker=MARKERS[enc], capsize=2, linewidth=1.4)
        axes[1, col].axhline(0, color="#555", linewidth=0.8)
        axes[0, col].set_title(DATASET_NAMES[ds])
        axes[1, col].set_xlabel("labelled training images used (% of 90k)")
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.set_xticks(x, [f"{v}%" for v in x])
        ax.set_xlim(0.7, 150)
        ax.minorticks_off()
    axes[0, 0].set_ylabel(f"test {metric.replace('top', 'top-')} accuracy (%)")
    axes[1, 0].set_ylabel("gap to supervised (points)")
    axes[0, 0].legend(loc="upper left", frameon=False)
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------- A4 bonus: robustness
def plot_robustness(res=None, relative=True, out=None):
    """Accuracy under test-time corruptions, as a share of the clean accuracy of the same encoder."""
    res = res or load()
    r = res["robustness"]["robustness"]
    encs = [("cae_final", "cae_final"), ("vanilla_ae", "vanilla_ae"), ("random", "None")]
    families = [("gaussian_noise", "Gaussian noise (sigma)", [0.05, 0.1, 0.2]), ("gaussian_blur", "Gaussian blur (sigma, px)", [1.0, 1.5, 2.5]),
                ("jpeg", "JPEG (quality)", [30, 15, 5]), ("occlusion", "Occlusion (square side, px)", [8, 16, 24])]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.7), sharey="row")
    for row, (metric, mname) in enumerate([("knn_top1", "k-NN"), ("probe_top1", "linear probe")]):
        for col, (fam, title, levels) in enumerate(families):
            ax = axes[row, col]
            for name, key in encs:
                clean = r[key]["clean"][metric]
                ys = [r[key][f"{fam}_{lv}"][metric] / (clean if relative else 0.01) * (100 if relative else 1) for lv in levels]
                ax.plot([0, 1, 2], ys, color=COLORS[name], marker=MARKERS[name], linestyle="--" if name == "random" else "-", label=NAMES[name])
            ax.set_xticks([0, 1, 2], [str(lv) for lv in levels])
            if relative:
                ax.axhline(100, color="#999", linewidth=0.8, linestyle=":")
            if row == 0:
                ax.set_title(title, fontsize=7.5)
            if col == 0:
                ax.set_ylabel(f"{mname} (% of clean)" if relative else f"{mname} top-1 (%)")
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=6.5)
    fig.supxlabel("corruption strength (mild to severe)", fontsize=8)
    fig.tight_layout()
    return _save(fig, out or ("a4_robustness_relative.png" if relative else "a4_robustness_absolute.png"))


# ---------------------------------------------------------------- A5: per-class
def class_names():
    path = os.path.join(RES, "tinyimagenet_classes.json")
    if os.path.exists(path):
        return [c["name"] for c in json.load(open(path))]
    return [f"class {i}" for i in range(200)]


def make_class_names():
    """One-off helper: wnid -> English name through WordNet. Needs `pip install nltk` and the cached dataset."""
    import nltk
    from datasets import load_dataset
    from nltk.corpus import wordnet as wn

    import config

    nltk.download("wordnet", quiet=True)
    ds = load_dataset("zh-plus/tiny-imagenet", split="valid", cache_dir=os.path.join(HERE, config.DATA_DIR, "hf"))
    out = []
    for i, wnid in enumerate(ds.features["label"].names):
        name = wn.synset_from_pos_and_offset("n", int(wnid[1:])).lemma_names()[0].replace("_", " ")
        out.append({"id": i, "wnid": wnid, "name": name})
    with open(os.path.join(RES, "tinyimagenet_classes.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("wrote results/tinyimagenet_classes.json", len(out))


def per_class(res=None):
    res = res or load()
    return {e: np.array(res[FILES[e]]["knn"]["tinyimagenet"]["test_per_class_top1"]) for e in ("cae_final", "vanilla_ae", "random")}


def plot_perclass(res=None, out="a5_per_class.png"):
    """Left: every class sorted by accuracy. Right: CAE against vanilla AE, class by class (50 test images per class)."""
    pc = per_class(res)
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for enc, acc in pc.items():
        axes[0].plot(np.arange(200), 100 * np.sort(acc)[::-1], color=COLORS[enc], label=NAMES[enc], linestyle="--" if enc == "random" else "-")
    axes[0].set_xlabel("classes, ranked by accuracy")
    axes[0].set_ylabel("k-NN test top-1 per class (%)")
    axes[0].legend(frameon=False)
    a, b = 100 * pc["cae_final"], 100 * pc["vanilla_ae"]
    axes[1].scatter(b, a, s=14, color=COLORS["cae_final"], alpha=0.6, edgecolor="none")
    lim = max(a.max(), b.max()) + 3
    axes[1].plot([0, lim], [0, lim], color="#999", linewidth=0.8, linestyle=":")
    axes[1].set_xlabel("vanilla AE, class accuracy (%)")
    axes[1].set_ylabel("contractive AE, class accuracy (%)")
    axes[1].set_title(f"Pearson r = {np.corrcoef(a, b)[0, 1]:.2f}", fontsize=8)
    fig.tight_layout()
    return _save(fig, out)


def table_perclass(res=None, n=10):
    """Markdown with the best classes, and a count of classes that no encoder gets right. Written to results/tables/."""
    pc = per_class(res)
    names = class_names()
    os.makedirs(TAB, exist_ok=True)
    lines = ["# Per-class k-NN accuracy on Tiny-ImageNet test (50 images per class, so one class has a standard error of about 3-7 points)\n"]
    for enc, acc in pc.items():
        order = np.argsort(-acc)
        lines.append(f"**{NAMES[enc]}**: mean {100 * acc.mean():.2f}%, {int((acc == 0).sum())} of 200 classes at 0%.  ")
        lines.append("Best: " + ", ".join(f"{names[i]} ({100 * acc[i]:.0f}%)" for i in order[:n]) + ".  ")
        lines.append("")
    zero_all = [names[i] for i in range(200) if all(pc[e][i] == 0 for e in pc)]
    lines.append(f"Classes at 0% for all three encoders: {len(zero_all)} of 200. Examples: " + ", ".join(zero_all[:15]) + ".  ")
    diff = pc["cae_final"] - pc["vanilla_ae"]
    top = np.argsort(-np.abs(diff))[:8]
    lines.append("Largest CAE minus vanilla gaps (in points; compare with the per-class noise above): "
                 + ", ".join(f"{names[i]} {100 * diff[i]:+.0f}" for i in top) + ".")
    text = "\n".join(lines)
    with open(os.path.join(TAB, "perclass.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return text


# ---------------------------------------------------------------- A3: protocol table
def table_a3(res=None):
    """One row per encoder, one column per evaluation, cells 'top1 / top5' in %. Saved as markdown and CSV."""
    res = res or load()
    cols = [("k-NN", "knn", lambda ds: ds), ("linear probe", "linear_probe", lambda ds: ds)] + [
        (f"fine-tune {int(float(fr) * 100)}%", "finetune", lambda ds, fr=fr: f"{ds}_{fr}") for fr in FRACTIONS]
    os.makedirs(TAB, exist_ok=True)
    out, long = {}, []
    for ds in DATASETS:
        rows = {}
        for enc in ("cae_final", "vanilla_ae", "random", "supervised"):
            row = {}
            for cname, section, keyf in cols:
                t1, t5 = (get(res, enc, section, keyf(ds), m) for m in ("top1", "top5"))
                row[cname] = "-" if t1 is None else f"{100 * t1:.2f} / {100 * t5:.2f}"
                long.append({"dataset": ds, "encoder": enc, "evaluation": cname, "top1": t1, "top5": t5})
            rows[NAMES[enc]] = row
        df = pd.DataFrame(rows).T
        out[ds] = df
        with open(os.path.join(TAB, f"a3_{ds}.md"), "w", encoding="utf-8") as f:
            f.write(f"Test accuracy on {DATASET_NAMES[ds]}, top-1 / top-5 (%). Standard error about 0.2 points near 5%, 0.5 near 40%.\n\n")
            try:
                f.write(df.to_markdown())
            except ImportError:  # to_markdown needs the optional `tabulate` package
                f.write(df.to_string())
    pd.DataFrame(long).to_csv(os.path.join(TAB, "a3_long.csv"), index=False)
    print("wrote results/tables/a3_*.md and a3_long.csv")
    return out


# ---------------------------------------------------------------- optional: one-factor lambda sweep
def sweep_table(res=None):
    """One row per lambda (results/lambda_sweep.json), sorted. Differences are against lambda = 0, with a 95% interval."""
    res = res or load()
    d = res.get("lambda_sweep", {}).get("lambda_sweep", {})
    rows = []
    for key, v in d.items():
        rows.append({
            "lambda": float(key), "val_knn_top1": 100 * v["val_knn_top1"], "val_knn_top5": 100 * v["val_knn_top5"],
            "val_recon": v["val_recon"], "jacobian_sq": v.get("train_penalty", float("nan")),
            "penalty_vs_recon": v["weighted_penalty"] / v["train_recon"] if "weighted_penalty" in v else float("nan"),
        })
    df = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)
    if (df["lambda"] == 0).any():
        base = df.loc[df["lambda"] == 0].iloc[0]
        for m in ("top1", "top5"):
            col = f"val_knn_{m}"
            df[f"d_{m}_vs_0"] = df[col] - base[col]
            ci = 1.96 * np.hypot([se(v / 100) for v in df[col]], se(base[col] / 100))
            df[f"{m}_verdict"] = np.where(df["lambda"] == 0, "reference", np.where(np.abs(df[f"d_{m}_vs_0"]) < ci, "tie", np.where(df[f"d_{m}_vs_0"] > 0, "better", "worse")))
    return df


def _lambda_axis(ax, zero_x, decades, label_zero=True):
    ax.set_xscale("log")
    ax.set_xlabel("λ")
    ax.set_xticks(([zero_x] if label_zero else []) + decades,
                  (["0"] if label_zero else []) + [f"1e{int(round(np.log10(t)))}" if t != 1 else "1" for t in decades])
    ax.minorticks_off()


def plot_lambda_sweep(res=None, out="a2_lambda_sweep.png", selected=2.48e-4):
    """Six panels against lambda, everything else fixed (proxy runs, validation split):
    k-NN top-1, k-NN top-5, reconstruction; the encoder's sensitivity ||dh/dx||^2_F, the share of the penalty in the
    loss, and the accuracy-sensitivity trade-off. lambda = 0 (vanilla reference) is the orange square at the left."""
    df = sweep_table(res)
    if df.empty:
        print("no lambda_sweep results yet")
        return None
    pos = df["lambda"][df["lambda"] > 0]
    zero_x = 10 ** (np.floor(np.log10(pos.min())) - 1)
    x = np.where(df["lambda"] > 0, df["lambda"], zero_x).astype(float)
    m = (df["lambda"] > 0).to_numpy()
    lo = int(np.log10(zero_x)) + 1
    decades = [10.0 ** k for k in range(lo, 1, 2)]
    if decades[-1] != 1.0:
        decades.append(1.0)
    sel = np.isclose(df["lambda"].to_numpy(), selected)
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.8))
    panels = [("val_knn_top1", "val k-NN top-1 (%)", True), ("val_knn_top5", "val k-NN top-5 (%)", True), ("val_recon", "val reconstruction MSE", False)]
    for ax, (col, lab, bars) in zip(axes[0], panels):
        y = df[col].to_numpy()
        err = 1.96 * np.array([se(v / 100) for v in y]) if bars else None
        ax.errorbar(x[m], y[m], yerr=None if err is None else err[m], color=COLORS["cae_final"], marker="o", capsize=2, label="λ > 0")
        ax.errorbar(x[~m], y[~m], yerr=None if err is None else err[~m], color=COLORS["vanilla_ae"], marker="s", linestyle="none", capsize=2, label="λ = 0")
        if bars:  # the lambda = 0 interval as a band, so ties with the vanilla reference are easy to see
            ax.axhspan(y[~m][0] - err[~m][0], y[~m][0] + err[~m][0], color=COLORS["vanilla_ae"], alpha=0.12, linewidth=0)
        if sel.any():
            ax.scatter(x[sel], y[sel], s=110, facecolor="none", edgecolor="red", linewidth=1.3, zorder=5)
        ax.set_ylabel(lab)
        _lambda_axis(ax, zero_x, decades)
    axes[0, 0].legend(frameon=False, fontsize=6.5, loc="lower left")
    axes[1, 0].plot(x[m], df["jacobian_sq"][m], color=COLORS["cae_final"], marker="o")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylabel(r"$\|\partial h/\partial x\|_F^2$ (train, last epoch)")
    _lambda_axis(axes[1, 0], zero_x, decades, label_zero=False)
    axes[1, 1].plot(x[m], df["penalty_vs_recon"][m], color=COLORS["cae_final"], marker="o")
    axes[1, 1].set_ylabel("λ·penalty / reconstruction")
    _lambda_axis(axes[1, 1], zero_x, decades, label_zero=False)
    ax = axes[1, 2]
    sc = ax.scatter(df["jacobian_sq"][m], df["val_knn_top1"][m], c=np.log10(df["lambda"][m]), cmap="viridis", s=34, edgecolor="k", linewidth=0.4)
    ax.set_xscale("log")
    ax.set_xlabel(r"$\|\partial h/\partial x\|_F^2$ (sensitivity)")
    ax.set_ylabel("val k-NN top-1 (%)")
    fig.colorbar(sc, ax=ax, label="log10 λ")
    axes[0, 0].set_title("red ring: selected λ; band: λ = 0 ± 95%", fontsize=7)
    fig.tight_layout()
    return _save(fig, out)


def plot_lambda_vs_tuning(res=None, csv=None, out="a2_lambda_sweep_vs_tuning.png"):
    """The clean sweep (one factor) next to the 24 Optuna trials (all factors moving), k-NN against lambda."""
    df = sweep_table(res)
    t = pd.read_csv(csv or os.path.join(RES, "tune_trials.csv"))
    t = t[t["state"] == "COMPLETE"]
    if df.empty:
        print("no lambda_sweep results yet")
        return None
    fig, ax = plt.subplots(figsize=(6.6, 3.0))
    m = df["lambda"] > 0
    ax.plot(df["lambda"][m], df["val_knn_top1"][m], color=COLORS["cae_final"], marker="o", label="sweep: only λ changes (d = 512, n_proj = 4)")
    for d, mk in ((64, "v"), (128, "<"), (256, "s"), (512, "D")):
        q = t[t["params_latent_dim"] == d]
        ax.scatter(q["params_lambda_contractive"], 100 * q["value"], marker=mk, s=26, color="#9AA0A6", edgecolor="#555", linewidth=0.4, label=f"Optuna trial, d = {d}")
    if (~m).any():
        ax.axhline(df["val_knn_top1"][~m].iloc[0], color=COLORS["vanilla_ae"], linestyle="--", linewidth=1, label="sweep: λ = 0")
    ax.set_xscale("log")
    ax.set_xlabel("λ")
    ax.set_ylabel("val k-NN top-1 (%)")
    ax.legend(frameon=False, fontsize=6.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    return _save(fig, out)


def plot_all():
    res = load()
    plot_tuning()
    plot_labeleff(res, "top1")
    plot_labeleff(res, "top5")
    plot_robustness(res, relative=True)
    plot_robustness(res, relative=False)
    plot_perclass(res)
    table_a3(res)
    table_perclass(res)
    plot_lambda_sweep(res)
    plot_lambda_vs_tuning(res)


COMMANDS = {
    "all": plot_all, "tuning": plot_tuning, "labeleff": lambda: [plot_labeleff(metric=m) for m in ("top1", "top5")],
    "robustness": lambda: [plot_robustness(relative=r) for r in (True, False)], "perclass": lambda: (plot_perclass(), table_perclass()),
    "tables": table_a3, "names": make_class_names, "lambda": lambda: (print(sweep_table().round(4).to_string(index=False)), plot_lambda_sweep(), plot_lambda_vs_tuning()),
}

if __name__ == "__main__":
    COMMANDS[sys.argv[1] if len(sys.argv) > 1 else "all"]()
