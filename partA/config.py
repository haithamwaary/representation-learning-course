import os

# Every value here is a default. A YAML file passed with `--config` overrides any of them.

SEED = 42
RUN_NAME = "run"  # names the results file, TensorBoard folder and saved encoder
MODES = ["pretrain"]  # default when train.py gets no --mode
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")  # on Colab: a folder on Drive

# Data
DATA_DIR = "dataset/"
NUM_WORKERS = 2
IMG_SIZE = 64
IN_CHANNELS = 3
# Tiny-ImageNet channel statistics. CIFAR-100 images are normalized with the same
# numbers, so one encoder sees one input scale.
MEAN = (0.4802, 0.4481, 0.3975)
STD = (0.2302, 0.2265, 0.2262)
VAL_PER_CLASS = 50  # held out of the train split for all tuning (50 x 200 = 10k)
PRETRAIN_DATASET = "tinyimagenet"
EVAL_DATASETS = ["tinyimagenet", "cifar100"]  # evaluation modes loop over these
DEBUG_N = None  # smoke test: cap every split to this many random images

# Contractive autoencoder (model.ContractiveAE)
LATENT_DIM = 256  # width of h
LAMBDA_CONTRACTIVE = 1e-2  # 0 gives the plain (vanilla) autoencoder
N_PROJ = 1  # random projections for the Jacobian estimate
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
BATCH_SIZE = 256
NUM_EPOCHS = 50
PRETRAIN_N = None  # None = all 90k training images; a number = random subset (proxy runs)

# Which layer is h: "bottleneck" (Linear output, LATENT_DIM wide) or "flat" (conv features, 16384 wide)
H_LAYER = "bottleneck"

# Compute
ACCELERATOR = "auto"
DEVICES = 1
PRECISION = "16-mixed"
RESUME = True  # continue pretraining from the last checkpoint if one exists

# k-NN evaluation (the assignment fixes k=20, cosine, similarity-weighted vote)
KNN_K = 20
KNN_TEMPERATURE = 0.07  # vote weight = exp(cosine / T)
KNN_EVERY = 5  # epochs between k-NN checks during pretraining (the last epoch always runs one)
KNN_BANK_N = 20000  # size of the labeled memory bank for those checks; the final evaluation uses all 90k

# Linear probe (on cached, standardized features)
PROBE_EPOCHS = 50
PROBE_LR = 1e-3
PROBE_WDS = [0.0, 1e-4, 1e-3]  # chosen on the validation split
PROBE_BATCH_SIZE = 1024

# Fine-tuning / supervised baseline (EncoderClassifier)
ENCODER_NAME = None  # name of a saved encoder in OUTPUT_DIR/encoders; None = random init (random-init baseline, or supervised-from-scratch)
LABEL_FRACTIONS = [0.01, 0.1, 1.0]
FINETUNE_EPOCHS = {0.01: 100, 0.1: 50, 1.0: 20}
FINETUNE_LRS = [1e-4, 1e-3]  # encoder learning rate, chosen on the validation split
FINETUNE_WEIGHT_DECAY = 1e-4
HEAD_LR_MULT = 10  # the new head learns this much faster than a pretrained encoder
FINETUNE_BATCH_SIZE = 128

# Hyperparameter search (mode "tune")
N_TRIALS = 24
TUNE_SPACE = {
    "lambda_contractive": (1e-5, 1.0),  # log-uniform
    "learning_rate": (1e-4, 3e-3),  # log-uniform
    "latent_dim": [64, 128, 256, 512],
    "n_proj": [1, 4],
}

# Robustness test (mode "robustness"): encoders to compare, None = random init
ROBUSTNESS_ENCODERS = ["cae_final", "vanilla_ae", None]

# Extra evidence for A5 (mode "analyze"): t-SNE, retrieval grids, retrieval precision, effective rank.
ANALYZE_ENCODERS = ["cae_final", "vanilla_ae", None]
ANALYZE_TSNE_CLASSES = 10  # classes drawn at random (seeded) for the t-SNE plot
ANALYZE_QUERIES = 6  # test images shown in the retrieval grids
ANALYZE_K = 5  # neighbours per query

# Optional one-factor test (mode "lambda_sweep"): everything fixed, only lambda changes. 0 = vanilla reference;
# 2.48e-4 repeats the selected tuning trial as a reproducibility check.
LAMBDA_SWEEP = [0.0, 1e-5, 1e-4, 2.48e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
