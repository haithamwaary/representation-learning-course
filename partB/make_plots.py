"""Figures and tables for the Part B report. Reads the result files in results/ (through summarize_results.py),
writes PNGs to results/figures/ and CSV tables to results/tables/.

    python make_plots.py            # everything
    python make_plots.py tuning     # B1: k-NN against tau and lambda, std of z, alignment-uniformity plane
    python make_plots.py batch      # B1: batch 256 vs 64 for each loss
    python make_plots.py heatmap    # B2: single augmentations and pairs, as in SimCLR Fig. 5
    python make_plots.py recipes    # B2: every recipe ranked, and training loss against k-NN
    python make_plots.py final      # B2: the two full runs next to the Part A encoders, both datasets
    python make_plots.py tables     # every table as CSV

Every plotting function is importable, so the analysis notebook can call it and change the arguments.
"""
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import summarize_results as sr

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(sr.RES, "figures")
TAB = os.path.join(sr.RES, "tables")

# One colour and one marker per entity, the same in every figure (Okabe-Ito, colour-blind safe).
LOSS_COLORS = {"NT-Xent": "#0072B2", "DCL": "#E69F00", "Align + unif": "#009E73"}
LOSS_MARKERS = {"NT-Xent": "o", "DCL": "s", "Align + unif": "^"}
ENC_COLORS = {"Random encoder (Part A)": "#8C8C8C", "Contractive AE (Part A)": "#D55E00",
              "SimCLR, default recipe": "#0072B2", "SimCLR, best recipe": "#CC79A7"}
CROP_COLORS = {True: "#0072B2", False: "#8C8C8C"}
INK, MUTED = "#1F2430", "#6B7280"
EVEN_STD = 1 / math.sqrt(128)  # per-dimension std of 128-d unit vectors spread evenly over the sphere

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E3E5E8", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "lines.linewidth": 1.6, "lines.markersize": 5, "text.color": INK, "axes.labelcolor": INK,
})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.relpath(path, HERE))
    return path


def _se_note(ax, p=0.08, y=0.98):
    """Small note with the standard error of a validation accuracy near p (10k images)."""
    ax.text(0.99, y, f"±1 SE ≈ {sr.se(p):.2f} pt", transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=MUTED)


# ---------------------------------------------------------------- B1: tuning
def plot_b1_tuning(res=None, out="b1_tuning.png"):
    df = sr.b1(res)
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 2.9), gridspec_kw={"width_ratios": [1.25, 0.8, 1.25, 1.2]})
    taus = [0.03, 0.05, 0.1, 0.2, 0.5]

    ax = axes[0]  # k-NN against tau
    for loss in ("NT-Xent", "DCL"):
        d = df[df["loss"] == loss].sort_values("tau")
        ax.plot(d["tau"], d["knn_top1"], marker=LOSS_MARKERS[loss], color=LOSS_COLORS[loss], label=loss)
        b = d.loc[d["knn_top1"].idxmax()]
        ax.annotate(f"{b['knn_top1']:.2f}", (b["tau"], b["knn_top1"]), textcoords="offset points",
                    xytext=(0, 6 if loss == "NT-Xent" else -12), ha="center", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_xticks(taus, [str(t) for t in taus])
    ax.minorticks_off()
    ax.set_xlabel("temperature τ")
    ax.set_ylabel("validation k-NN top-1 (%)")
    ax.set_title("(a) NT-Xent and DCL against τ")
    ax.legend(loc="lower left", frameon=False)
    _se_note(ax)

    ax = axes[1]  # k-NN against lambda
    d = df[df["loss"] == "Align + unif"].sort_values("lambda")
    ax.plot(d["lambda"], d["knn_top1"], marker=LOSS_MARKERS["Align + unif"], color=LOSS_COLORS["Align + unif"], label="Align + unif")
    for _, r in d.iterrows():
        ax.annotate(f"{r['knn_top1']:.2f}", (r["lambda"], r["knn_top1"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2], ["0.5", "1", "2"])
    ax.set_xlim(0.4, 2.5)
    ax.minorticks_off()
    ax.set_ylim(axes[0].get_ylim())
    ax.set_xlabel("uniformity weight λ")
    ax.set_title("(b) Align + unif against λ")
    ax.legend(loc="lower left", frameon=False)

    ax = axes[2]  # std of z against tau
    for loss in ("NT-Xent", "DCL"):
        d = df[df["loss"] == loss].sort_values("tau")
        ax.plot(d["tau"], d["z_std"], marker=LOSS_MARKERS[loss], color=LOSS_COLORS[loss], label=loss)
    ax.axhline(EVEN_STD, color=MUTED, ls="--", lw=1)
    ax.text(0.031, EVEN_STD + 0.001, "evenly spread, 1/√128", fontsize=6.5, color=MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(taus, [str(t) for t in taus])
    ax.minorticks_off()
    ax.set_ylim(0, 0.1)
    ax.set_xlabel("temperature τ")
    ax.set_ylabel("per-dimension std of ẑ")
    ax.set_title("(c) Collapse check against τ")
    ax.legend(loc="lower right", frameon=False)

    ax = axes[3]  # alignment-uniformity plane (Wang & Isola, 2020)
    sc = None
    for loss, g in df.groupby("loss"):
        sc = ax.scatter(g["align"], g["uniform"], c=g["knn_top1"], cmap="Blues", vmin=5, vmax=8.6, s=44,
                        marker=LOSS_MARKERS[loss], edgecolor=INK, linewidth=0.5, label=loss)
    # NT-Xent and DCL at the same tau sit on top of each other, so label a few NT-Xent points and the lambdas only
    for _, r in df.iterrows():
        if r["loss"] == "NT-Xent" and r["tau"] in (0.03, 0.05, 0.5):
            lab, off = f"τ = {r['tau']:g}", (7, -3)
        elif r["loss"] == "NT-Xent" and r["tau"] == 0.1:
            lab, off = "τ = 0.1, 0.2", (-48, 6)
        elif r["loss"] == "Align + unif":
            lab, off = f"λ = {r['lambda']:g}", ((-36, -13) if r["lambda"] == 0.5 else (7, -3))
        else:
            continue
        ax.annotate(lab, (r["align"], r["uniform"]), textcoords="offset points", xytext=off, fontsize=6.5, color=MUTED)
    ax.set_xlim(0.15, 1.6)
    ax.set_ylim(-4.0, -0.8)
    ax.set_xlabel("alignment (lower = views closer)")
    ax.set_ylabel("uniformity (lower = more spread)")
    ax.set_title("(d) Alignment and uniformity")
    leg = ax.legend(loc="center right", frameon=False, fontsize=6.5)
    for h in leg.legend_handles:
        h.set_facecolor("white")
    fig.colorbar(sc, ax=ax, label="val k-NN top-1 (%)", fraction=0.05, pad=0.02)
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------- B1: batch size
def plot_batch(res=None, out="b1_batch_size.png"):
    df = sr.batch(res)
    fig, ax = plt.subplots(figsize=(3.8, 3.0))
    for _, r in df.iterrows():
        c, m = LOSS_COLORS[r["loss"]], LOSS_MARKERS[r["loss"]]
        ax.plot([0, 1], [r["knn_256"], r["knn_64"]], color=c, marker=m)
        ax.text(1.06, r["knn_64"], f"{r['loss']}  {r['change']:+.2f}", color=INK, va="center", fontsize=7.5)
        ax.text(-0.06, r["knn_256"], f"{r['knn_256']:.2f}", color=INK, va="center", ha="right", fontsize=7)
    ax.set_xticks([0, 1], ["batch 256\n(510 negatives)", "batch 64\n(126 negatives)"])
    ax.set_xlim(-0.35, 1.75)
    ax.set_ylabel("validation k-NN top-1 (%)")
    ax.set_title("Batch-size sensitivity (best setting of each loss)")
    _se_note(ax)
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------- B2: heatmap
def plot_b2_heatmap(res=None, out="b2_heatmap.png", metric="knn_top1"):
    m = sr.b2_matrix(res, metric)
    default = sr.b2(res).set_index("run").loc[f"default (B1 {sr.DEFAULT_REF})", metric]
    vals = m.values.astype(float)
    mask = np.triu(np.ones_like(vals, dtype=bool), k=1)  # the matrix is symmetric: show the lower triangle
    shown = np.where(mask, np.nan, vals)
    fig, ax = plt.subplots(figsize=(4.4, 3.7))
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=np.nanmax(vals) * 1.05)
    for i in range(len(m)):
        for j in range(len(m)):
            if not mask[i, j]:
                v = vals[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.6 * np.nanmax(vals) else INK, fontweight="bold" if v >= default else None)
    ax.set_xticks(range(len(m)), m.columns)
    ax.set_yticks(range(len(m)), m.index)
    ax.grid(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("second augmentation")
    ax.set_ylabel("first augmentation")
    ax.set_title(f"Validation k-NN top-1 (%), diagonal = alone\nbold = above the default recipe ({default:.2f})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------- B2: recipes ranked, and the "too easy" runs
def plot_b2_recipes(res=None, out="b2_recipes.png"):
    df = sr.b2(res)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})

    ax = axes[0]
    d = df.iloc[::-1]
    colors = [CROP_COLORS[c] for c in d["has_crop"]]
    bars = ax.barh(range(len(d)), d["knn_top1"], color=colors, height=0.7)
    for b, (_, r) in zip(bars, d.iterrows()):
        ax.text(b.get_width() + 0.1, b.get_y() + b.get_height() / 2, f"{r['knn_top1']:.2f}", va="center", fontsize=6.5)
        if r["recipe"] == "default":
            b.set_hatch("///")
            b.set_edgecolor("white")
    ax.set_yticks(range(len(d)), [("default recipe" if r == "default" else r) for r in d["recipe"]], fontsize=7)
    ax.set_xlabel("validation k-NN top-1 (%)")
    ax.set_title("(a) Every recipe, NT-Xent τ = 0.05 (hatched = SimCLR default)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, df["knn_top1"].max() * 1.12)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=CROP_COLORS[True]), plt.Rectangle((0, 0), 1, 1, color=CROP_COLORS[False])],
              labels=["with crop", "without crop"], loc="lower right", frameon=False)

    ax = axes[1]
    for crop, g in df.groupby("has_crop"):
        ax.scatter(g["train_loss"], g["knn_top1"], color=CROP_COLORS[crop], s=32, edgecolor="white", linewidth=0.6,
                   label="with crop" if crop else "without crop", zorder=3)
    offsets = {"crop + gray": (5, 2), "crop + color": (-8, 7), "crop + flip + color + gray": (-20, -11),
               "crop + color + gray": (5, 3), "default": (-12, -11), "crop": (5, 3), "crop + blur": (5, 0),
               "crop + cutout": (5, -7)}
    for _, r in df.iterrows():
        if r["recipe"] in offsets:
            ax.annotate(r["recipe"].replace(" + ", "+"), (r["train_loss"], r["knn_top1"]), textcoords="offset points",
                        xytext=offsets[r["recipe"]], fontsize=6, color=MUTED)
    ax.set_xlim(-0.2, 4.6)
    ax.annotate("no crop: views nearly identical,\nloss → 0, nothing useful learned", xy=(0.05, 4.0), xytext=(1.1, 3.0),
                fontsize=7, color=INK, arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.8})
    ax.set_xlabel("final training loss (NT-Xent)")
    ax.set_ylabel("validation k-NN top-1 (%)")
    ax.set_title("(b) A task that is too easy teaches nothing")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    return _save(fig, out)


# ---------------------------------------------------------------- final runs
def plot_final(res=None, out="final_comparison.png"):
    df = sr.evaluation(res, "eval_final")
    sup = sr.supervised_reference()
    encoders = list(ENC_COLORS)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=False)
    for ax, ds in zip(axes, sr.DATASETS):
        d = df[df["dataset"] == sr.DATASET_NAMES[ds]].set_index("encoder")
        w = 0.19
        for i, enc in enumerate(encoders):
            vals = [d.loc[enc, "knn_top1"], d.loc[enc, "probe_top1"]]
            x = np.arange(2) + (i - 1.5) * w
            bars = ax.bar(x, vals, width=w * 0.92, color=ENC_COLORS[enc], label=enc)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
        ax.axhline(sup[ds][0], color=INK, ls="--", lw=0.9)
        ax.text(1.5, sup[ds][0] + 0.5, f"supervised, 100% labels, fine-tuned: {sup[ds][0]:.1f}", ha="right", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks([0, 1], ["k-NN (k = 20)", "linear probe"])
        ax.set_ylim(0, max(sup[ds][0], d[["knn_top1", "probe_top1"]].values.max()) * 1.15)
        ax.set_title(f"{sr.DATASET_NAMES[ds]}: test top-1 (%)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("test top-1 accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, out)


# ---------------------------------------------------------------- tables
def write_tables(res=None):
    res = res or sr.load()
    os.makedirs(TAB, exist_ok=True)
    tables = {"b1_tuning": sr.b1(res), "b1_batch_size": sr.batch(res), "b1_eval": sr.evaluation(res, "b1_eval"),
              "collapse_checks": sr.collapse(res), "b2_recipes": sr.b2(res), "b2_matrix": sr.b2_matrix(res),
              "final_runs": sr.final(res), "final_eval": sr.evaluation(res, "eval_final")}
    for name, df in tables.items():
        path = os.path.join(TAB, f"{name}.csv")
        df.round(4).to_csv(path, index=name == "b2_matrix")
        print("wrote", os.path.relpath(path, HERE))
    return tables


def plot_all():
    res = sr.load()
    plot_b1_tuning(res)
    plot_batch(res)
    plot_b2_heatmap(res)
    plot_b2_recipes(res)
    plot_final(res)
    write_tables(res)


COMMANDS = {"tuning": plot_b1_tuning, "batch": plot_batch, "heatmap": plot_b2_heatmap, "recipes": plot_b2_recipes,
            "final": plot_final, "tables": write_tables, "all": plot_all}

if __name__ == "__main__":
    for cmd in sys.argv[1:] or ["all"]:
        COMMANDS[cmd]()
