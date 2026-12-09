import os

# Every value here is a default. A YAML file passed with `--config` overrides any of them.

SEED = 42
RUN_NAME = "run"  # names the results file, TensorBoard folder and saved encoder
MODES = ["pretrain"]  # default when train.py gets no --mode
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "outputs")  # on Colab: a folder on Drive

# Data (same data, splits and transfer set as Part A, so the two parts compare directly)
DATA_DIR = "dataset/"
NUM_WORKERS = 2
IMG_SIZE = 64
IN_CHANNELS = 3
MEAN = (0.4802, 0.4481, 0.3975)  # Tiny-ImageNet channel statistics, also used for CIFAR-100
STD = (0.2302, 0.2265, 0.2262)
VAL_PER_CLASS = 50  # held out of the train split for all tuning (50 x 200 = 10k)
PRETRAIN_DATASET = "tinyimagenet"
EVAL_DATASETS = ["tinyimagenet", "cifar100"]
DEBUG_N = None  # smoke test: cap every split to this many random images

# SimCLR model (model.SimCLR)
LATENT_DIM = 512  # width of h, the encoder output (same as the Part A autoencoders)
PROJECTOR_DIM = 128  # width of z = g(h); the head's hidden layer is 4 times this, as in lec4
LOSS = "nt_xent"  # "nt_xent", "dcl" or "align_uniform" (losses.py)
TEMPERATURE = 0.1  # tau, for nt_xent and dcl
LAM = 1.0  # weight of the uniformity term in align_uniform
UNIFORM_T = 2.0  # t in the uniformity term (Wang & Isola use 2)
RECIPE = ["crop", "flip", "color", "gray", "blur"]  # augmentations for both views (augment.py); this is the SimCLR default
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
BATCH_SIZE = 256
NUM_EPOCHS = 30
PRETRAIN_PER_CLASS = None  # None = all 450 training images per class (90k); 100 = the 20k proxy setting

# Which layer is h for evaluation: the bottleneck (LATENT_DIM wide), as in Part A
H_LAYER = "bottleneck"

# Compute
ACCELERATOR = "auto"
DEVICES = 1
PRECISION = "16-mixed"
RESUME = True  # continue a full pretraining run from its last checkpoint if one exists

# k-NN evaluation (the assignment fixes k=20, cosine, similarity-weighted vote)
KNN_K = 20
KNN_TEMPERATURE = 0.07  # vote weight = exp(cosine / T)
KNN_EVERY = 5  # epochs between k-NN checks during pretraining (the last epoch always runs one)
KNN_BANK_N = 20000  # memory bank for those checks; the final evaluation uses all 90k

# Linear probe (on cached, standardized features)
PROBE_EPOCHS = 50
PROBE_LR = 1e-3
PROBE_WDS = [0.0, 1e-4, 1e-3]  # chosen on the validation split
PROBE_BATCH_SIZE = 1024

# Mode "sweep": a list of short runs. Each entry is {"name": ..., plus any of LOSS, TEMPERATURE, LAM, RECIPE, BATCH_SIZE}.
RUNS = []

# Modes "knn" and "linear_probe": the saved encoders to evaluate
EVAL_ENCODERS = []
