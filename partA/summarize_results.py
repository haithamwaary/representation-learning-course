"""Compact text digest of everything in results/*.json, so the whole picture fits on one screen.

    python summarize_results.py              # all sections
    python summarize_results.py a3 labeleff  # only some: pretrain a3 rank labeleff robust perclass lambda
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ENCODERS = ["cae_final", "vanilla_ae", "random", "supervised"]  # row order in every table
FILES = {"cae_final": "eval_cae_final", "vanilla_ae": "eval_vanilla_ae", "random": "eval_random", "supervised": "eval_supervised"}
FRACTIONS = ["0.01", "0.1", "1.0"]
DATASETS = ["tinyimagenet", "cifar100"]
N_TEST = 10_000  # images in the test set, for the standard error


def load():
    out = {}
    for f in glob.glob(os.path.join(RES, "*.json")):
        name = os.path.splitext(os.path.basename(f))[0]
        if name != "tinyimagenet_classes":  # the class-name list is not a result
            out[name] = json.load(open(f))
    return out


def se(p, n=N_TEST):
    """Standard error of an accuracy p measured on n images, in percentage points."""
    return 100 * math.sqrt(max(p * (1 - p), 1e-9) / n)


def pct(x):
    return "  -  " if x is None else f"{100 * x:5.2f}"


def get(res, enc, section, key, field):
    d = res.get(FILES[enc], {}).get(section, {}).get(key)
    if d is None:
        return None
    if section == "knn":
        return d["test"].get(field)
    return d.get("test_" + field)


def table(title, header, rows):
    print(f"\n== {title}")
    w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    for r in [header] + rows:
        print("  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r)))


def pretrain(res):
    rows = []
    for enc in ("cae_final", "vanilla_ae"):
        p = res.get(enc, {}).get("pretrain", {}).get("tinyimagenet")
        if p:
            rows.append([enc, p["lambda_contractive"], p["latent_dim"], p["n_proj"], p["epochs"], f"{p['val_recon']:.4f}", pct(p["val_knn_top1"]), pct(p["val_knn_top5"])])
    table("Pretraining (end of 30 epochs; k-NN uses a 20k-image bank, so it is not comparable to the A3 numbers)",
          ["run", "lambda", "latent", "n_proj", "epochs", "val recon MSE", "val kNN top1 %", "top5 %"], rows)
    for enc in ("cae_final", "vanilla_ae", "random"):
        d = res.get(FILES[enc], {}).get("knn", {}).get("tinyimagenet", {}).get("val_top1_by_layer")
        if d:
            print(f"  layer check (val k-NN top1, 20k bank) {enc}: bottleneck {100 * d['bottleneck']:.2f}% vs flat conv features {100 * d['flat']:.2f}%")


def a3(res):
    for ds in DATASETS:
        rows = []
        for enc in ENCODERS:
            row = [enc]
            row += [f"{pct(get(res, enc, 'knn', ds, 'top1'))} / {pct(get(res, enc, 'knn', ds, 'top5'))}"]
            row += [f"{pct(get(res, enc, 'linear_probe', ds, 'top1'))} / {pct(get(res, enc, 'linear_probe', ds, 'top5'))}"]
            for fr in FRACTIONS:
                row.append(f"{pct(get(res, enc, 'finetune', f'{ds}_{fr}', 'top1'))} / {pct(get(res, enc, 'finetune', f'{ds}_{fr}', 'top5'))}")
            rows.append(row)
        table(f"A3 test accuracy on {ds} (top1 / top5, %)",
              ["encoder", "k-NN", "linear probe", "finetune 1%", "finetune 10%", "finetune 100%"], rows)
    print("  Standard error on 10k test images: about 0.2 points near 5%, 0.4 near 25%, 0.5 near 50%. Gaps below ~2x that are ties.")
    chosen = []
    for enc in ("cae_final", "vanilla_ae", "supervised"):
        for ds in DATASETS:
            for fr in FRACTIONS:
                d = res.get(FILES[enc], {}).get("finetune", {}).get(f"{ds}_{fr}")
                if d:
                    chosen.append(f"{enc}/{ds}/{fr}: lr {d['encoder_lr']}")
    probe_wd = {(enc, ds): res.get(FILES[enc], {}).get("linear_probe", {}).get(ds, {}).get("weight_decay") for enc in ENCODERS for ds in DATASETS}
    print("  fine-tune lr chosen on val:", "; ".join(chosen))
    print("  probe weight decay chosen on val:", {f"{k[0]}/{k[1]}": v for k, v in probe_wd.items() if v is not None})


def rank(res):
    print("\n== A5 Q2: ranking of the encoders by metric (best first; '~' joins gaps under 2 standard errors)")
    for ds in DATASETS:
        for name, section, key in [("k-NN", "knn", ds), ("linear probe", "linear_probe", ds)] + [(f"finetune {int(float(fr) * 100)}%", "finetune", f"{ds}_{fr}") for fr in FRACTIONS]:
            vals = [(enc, get(res, enc, section, key, "top1")) for enc in ENCODERS]
            vals = sorted([(e, v) for e, v in vals if v is not None], key=lambda t: -t[1])
            text = vals[0][0]
            for (e0, v0), (e1, v1) in zip(vals, vals[1:]):
                tie = 100 * (v0 - v1) < 2 * math.hypot(se(v0), se(v1))
                text += (" ~ " if tie else " > ") + e1
            print(f"  {ds:12s} {name:13s} {text}")


def labeleff(res):
    for ds in DATASETS:
        rows = []
        for fr in FRACTIONS:
            c, v, s = (get(res, e, "finetune", f"{ds}_{fr}", "top1") for e in ("cae_final", "vanilla_ae", "supervised"))
            d_cs = None if c is None or s is None else 100 * (c - s)
            d_cv = None if c is None or v is None else 100 * (c - v)
            rows.append([f"{int(float(fr) * 100)}%", pct(c), pct(v), pct(s), f"{d_cs:+.2f}" if d_cs is not None else "-", f"{d_cv:+.2f}" if d_cv is not None else "-"])
        table(f"A4 label efficiency on {ds} (test top1, %, difference in points)",
              ["labels", "CAE", "vanilla AE", "supervised", "CAE - supervised", "CAE - vanilla"], rows)


def robust(res):
    r = res.get("robustness", {}).get("robustness")
    if not r:
        print("\n(no robustness.json)")
        return
    encs = [e for e in ("cae_final", "vanilla_ae", "None") if e in r]
    for metric in ("knn_top1", "probe_top1"):
        rows = []
        for key in r[encs[0]]:
            row = [key]
            for e in encs:
                v = r[e][key][metric]
                clean = r[e]["clean"][metric]
                row.append(f"{100 * v:5.2f}" + ("" if key == "clean" else f" ({100 * (v - clean) / max(clean, 1e-9):+4.0f}%)"))
            rows.append(row)
        table(f"A4 bonus: robustness, {metric} % (relative change vs clean)", ["corruption"] + ["random" if e == "None" else e for e in encs], rows)


def perclass(res):
    for enc in ("cae_final", "vanilla_ae", "random"):
        pc = res.get(FILES[enc], {}).get("knn", {}).get("tinyimagenet", {}).get("test_per_class_top1")
        if not pc:
            continue
        order = sorted(range(len(pc)), key=lambda i: pc[i])
        zero = sum(1 for x in pc if x == 0)
        print(f"\n== per-class k-NN top1 on tinyimagenet, {enc}: mean {100 * sum(pc) / len(pc):.2f}%, {zero} of {len(pc)} classes at 0%")
        print("  best 5 class ids: ", [(i, round(100 * pc[i])) for i in order[::-1][:5]])
        print("  worst 5 class ids:", [(i, round(100 * pc[i])) for i in order[:5]])
    a, b = (res.get(FILES[e], {}).get("knn", {}).get("tinyimagenet", {}).get("test_per_class_top1") for e in ("cae_final", "vanilla_ae"))
    if a and b:
        agree = len(set(sorted(range(200), key=lambda i: -a[i])[:20]) & set(sorted(range(200), key=lambda i: -b[i])[:20]))
        print(f"\n  CAE and vanilla AE share {agree} of their 20 best classes")


def lam(res):
    d = res.get("lambda_sweep", {}).get("lambda_sweep")
    if not d:
        print("\n(no lambda_sweep.json yet)")
        return
    rows = []
    for key in sorted(d, key=float):
        v = d[key]
        share = f"{v['weighted_penalty'] / v['train_recon']:.3g}" if "weighted_penalty" in v else "-"
        rows.append([key, pct(v["val_knn_top1"]), pct(v["val_knn_top5"]), f"{v['val_recon']:.4f}", share])
    table("Optional lambda sweep (proxy runs, everything else fixed; val k-NN, 2 standard errors ~0.45 points)",
          ["lambda", "kNN top1 %", "top5 %", "val recon", "lambda*penalty / recon"], rows)


SECTIONS = {"pretrain": pretrain, "a3": a3, "rank": rank, "labeleff": labeleff, "robust": robust, "perclass": perclass, "lambda": lam}

if __name__ == "__main__":
    res = load()
    print("files:", sorted(res))
    for name in (sys.argv[1:] or SECTIONS):
        SECTIONS[name](res)
