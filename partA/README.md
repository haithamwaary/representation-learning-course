# Part A: Contractive autoencoder representations on Tiny-ImageNet

Self-contained folder (copied from `lec4/`, like every lecture folder). Run everything from inside `partA/`.

**Model.** Contractive autoencoder (Rifai et al., 2011): `L = MSE(x, g(f(x))) + lambda * ||dh/dx||_F^2`, with the Jacobian
term estimated by random projections. `h` is the output of the bottleneck linear layer. `lambda = 0` is the plain autoencoder.
The encoder is the course's small conv encoder (2 stride-2 convs + linear), the same for every model.

## Setup

```bash
pip install -r requirements.txt
```

Tiny-ImageNet (`zh-plus/tiny-imagenet`) and CIFAR-100 download on first use into `dataset/` (not committed).
Outputs (results JSON, encoders, checkpoints, TensorBoard logs, Optuna database) go to `OUTPUT_DIR` (default `outputs/`;
on Colab a Drive folder, see `colab_partA.ipynb`). Seeds are fixed (`SEED = 42`).

## Every run is `train.py` plus one config file

| Step | Command | What it does |
|---|---|---|
| smoke test | `python train.py --config configs/smoke.yaml` | whole pipeline on a tiny subset, CPU, minutes |
| A2 tuning | `python train.py --config configs/tune.yaml` | Optuna, proxy setting, selected by val k-NN; logs val reconstruction too |
| final CAE | `python train.py --config configs/pretrain_cae.yaml` | full setting; saves `encoders/cae_final.pt` |
| plain AE | `python train.py --config configs/pretrain_vanilla_ae.yaml` | same, `lambda = 0` |
| A3 protocol | `python train.py --config configs/eval_cae_final.yaml` (also `eval_vanilla_ae`, `eval_random`, `eval_supervised`) | k-NN, linear probe, 1/10/100% fine-tuning on Tiny-ImageNet and CIFAR-100 |
| A4 bonus | `python train.py --config configs/robustness.yaml` | k-NN and linear probe under noise, blur, JPEG, occlusion |
| optional λ test | `python train.py --config configs/lambda_sweep.yaml` | only λ changes (0 to 1), everything else fixed; short runs judged by val k-NN |
| A5 evidence | `python train.py --config configs/analyze.yaml` | t-SNE, nearest-neighbour retrieval grids, retrieval precision, effective rank (needs the saved encoders) |

Results are merged into `OUTPUT_DIR/results/<RUN_NAME>.json`. Copy the small result files into `partA/results/`.

## Analysis (no GPU needed)

```bash
python summarize_results.py     # text digest of every result file
python make_plots.py            # all figures (results/figures/) and tables (results/tables/)
```

`analysis_partA.ipynb` runs the same code cell by cell for exploration. `make_plots.py names` rebuilds
`results/tinyimagenet_classes.json` (class names from WordNet; needs `pip install nltk`, only for that one step).
Never commit datasets, checkpoints or encoders (`.gitignore` covers them).

## Protocol details

- Splits: 50 images per class (10k) held out of the train split as validation, used for all tuning. The official labeled
  val set (10k) is the test set and is used only for reported numbers.
- k-NN: k = 20, cosine similarity on l2-normalized `h`, vote weight `exp(cos / 0.07)`, bank = all 90k train images.
- Linear probe: frozen encoder, linear layer on cached standardized `h`, weight decay chosen on val.
- Fine-tuning and the supervised baseline: all weights trained on class-balanced subsets with `ceil(f * 450)` images per
  class (5, 45, 450). The subsets are nested and identical for every model. Encoder learning rate chosen on val.
- Top-1 and top-5 are reported everywhere except k-NN diagnostics.

## Files

`config.py` all defaults · `datamodule.py` data, splits, balanced subsets · `model.py` encoder, `ContractiveAE`,
`LinearProbe`, `EncoderClassifier` · `knn.py` k-NN · `callbacks.py` k-NN during training · `corruptions.py` robustness
corruptions · `utils.py` config/results helpers · `train.py` all modes.
