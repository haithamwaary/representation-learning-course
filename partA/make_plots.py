"""Figures and summary statistics for the report. Reads small result files from results/.

    python make_plots.py tuning     # A2: validation reconstruction error vs k-NN accuracy across trials
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def plot_tuning(csv="results/tune_trials.csv", out="results/figures/a2_recon_vs_knn.png"):
    df = pd.read_csv(csv)
    df = df[df["state"] == "COMPLETE"]
    recon, knn = df["user_attrs_val_recon"], df["value"] * 100
    r, rp = pearsonr(recon, knn)
    rho, sp = spearmanr(recon, knn)
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    sc = ax.scatter(recon, knn, c=df["params_latent_dim"], cmap="viridis", s=36, edgecolor="k", linewidth=0.4)
    best = df["value"].idxmax()
    ax.scatter(recon[best], knn[best], s=140, facecolor="none", edgecolor="red", linewidth=1.5, label="selected (best k-NN)")
    ax.set_xlabel("validation reconstruction MSE (lower = better reconstruction)")
    ax.set_ylabel("validation k-NN top-1 (%)")
    ax.legend(loc="lower left", fontsize=7)
    fig.colorbar(sc, ax=ax, label="latent dim")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"{len(df)} trials | Pearson r = {r:.2f} (p={rp:.2f}) | Spearman rho = {rho:.2f} (p={sp:.2f})")
    print(f"k-NN range {knn.min():.2f}-{knn.max():.2f}%, recon range {recon.min():.3f}-{recon.max():.3f}")
    print(f"best by k-NN: trial {df.loc[best, 'number']} ({knn[best]:.2f}%, recon {recon[best]:.3f})")
    print(f"best by recon: trial {df.loc[recon.idxmin(), 'number']} (recon {recon.min():.3f}, k-NN {knn[recon.idxmin()]:.2f}%)")
    print("\nTop 6 by k-NN:")
    cols = ["number", "value", "user_attrs_val_recon", "params_lambda_contractive", "params_latent_dim", "params_learning_rate", "params_n_proj", "duration"]
    print(df.sort_values("value", ascending=False)[cols].head(6).to_string(index=False))
    print("\nMean k-NN (%) by latent_dim:\n", (df.groupby("params_latent_dim")["value"].mean() * 100).round(2).to_string())
    df["lam_bin"] = pd.cut(df["params_lambda_contractive"], [0, 1e-4, 1e-3, 1e-2, 1.0])
    print("\nMean k-NN (%) by lambda bin:\n", (df.groupby("lam_bin", observed=True)["value"].mean() * 100).round(2).to_string())


if __name__ == "__main__":
    {"tuning": plot_tuning}[sys.argv[1] if len(sys.argv) > 1 else "tuning"]()
