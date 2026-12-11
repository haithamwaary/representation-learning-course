# Part B: contrastive losses and augmentations in SimCLR on Tiny-ImageNet

Self-contained folder (built from `partA/` and the lec4 SimCLR pipeline). Run everything from inside `partB/`.

**Model.** SimCLR (Chen et al., 2020) with the same small conv encoder as Part A (*h* = 512-d bottleneck) and a
projection head 512 → 512 → 128. Two random views per image are made on the GPU with kornia (`augment.py`).
**Losses** (`losses.py`): NT-Xent (baseline), DCL (Yeh et al., 2022) and alignment + uniformity (Wang & Isola, 2020).
Every run also logs the alignment, the uniformity and the per-dimension std of the normalised *z* on the validation split.

## Setup

```bash
pip install -r requirements.txt
```

Data and splits are the same as Part A (Tiny-ImageNet from Hugging Face, 50 images per class held out as validation,
the official validation split as test, CIFAR-100 at 64×64 as the transfer set). Outputs go to `OUTPUT_DIR`
(default `outputs/`; on Colab a Drive folder, see `colab_partB.ipynb`). Seed 42 everywhere.

## Every run is `train.py` plus one config file

| Step | Command | What it does |
|---|---|---|
| smoke test | `python train.py --config configs/smoke.yaml` | every mode on a tiny subset, CPU |
| augmentation figure | `python train.py --config configs/visualize.yaml` | example views for the default recipe and each ablated augmentation |
| B1 tuning | `python train.py --config configs/b1_tune.yaml` | 13 short runs: NT-Xent and DCL over τ, alignment + uniformity over λ |
| B2 ablation | `python train.py --config configs/b2_ablation.yaml` | 17 short runs: crop, color, gray, blur, cutout alone and in pairs (NT-Xent, τ = 0.05), plus two combinations built from the best pairs |
| B1 batch size | `python train.py --config configs/b1_batch64.yaml` | the best setting of each loss at batch 64 |
| B1 evaluation | `python train.py --config configs/b1_eval.yaml` | k-NN and linear probe of the best encoder of each loss, both datasets |
| full run, default recipe | `python train.py --config configs/final_default.yaml` | NT-Xent τ = 0.05, SimCLR default recipe, 90k images × 30 epochs |
| full run, best recipe | `python train.py --config configs/final_best.yaml` | the same with the best B2 recipe (`RECIPE: best_b2` picks it from `b2_ablation.json`) |
| final evaluation | `python train.py --config configs/eval_final.yaml` | k-NN and linear probe of both full runs, both datasets |

Full runs resume from their last checkpoint and are skipped once finished; the evaluation skips results already saved.

Short runs (the proxy setting): 100 images per class (20k) × 20 epochs, batch 256, judged by validation k-NN (20k bank).
A sweep saves each run as soon as it ends and skips finished runs when started again.

## Analysis

`analysis_partB.ipynb` is the record of the experiments: every table and figure, read from the small result files in
`results/` (copied from the Colab outputs), with what each one showed. It runs locally:

```bash
python summarize_results.py   # every table as text
python make_plots.py          # every figure to results/figures/, every table to results/tables/
```

## Files

`config.py` defaults · `losses.py` losses and metrics · `augment.py` GPU augmentations and the chain figure ·
`model.py` encoder, `SimCLR`, `LinearProbe` · `datamodule.py` data and splits · `knn.py` k-NN · `callbacks.py`
k-NN during training · `utils.py` config and results helpers · `train.py` all modes.
