import math
import os

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

import config

NUM_CLASSES = {"tinyimagenet": 200, "cifar100": 100}


def _load_tinyimagenet(data_dir, split):
    from datasets import load_dataset

    hf_split = "train" if split == "train" else "valid"  # "valid" is the official labeled val set = our test set
    ds = load_dataset("zh-plus/tiny-imagenet", split=hf_split, cache_dir=os.path.join(data_dir, "hf"))
    chunks = []
    for i in range(0, len(ds), 5000):
        images = ds[i : i + 5000]["image"]
        chunks.append(np.stack([np.asarray(im.convert("RGB")) for im in images]))  # a few images are grayscale
    x = np.concatenate(chunks).transpose(0, 3, 1, 2)  # [N, 3, 64, 64] uint8
    return np.ascontiguousarray(x), np.asarray(ds["label"], dtype=np.int64)


def _load_cifar100(data_dir, split):
    d = torchvision.datasets.CIFAR100(data_dir, train=(split == "train"), download=True)
    x = torch.from_numpy(d.data).permute(0, 3, 1, 2)  # [N, 3, 32, 32] uint8
    out = []
    for i in range(0, len(x), 5000):
        up = F.interpolate(x[i : i + 5000].float(), size=config.IMG_SIZE, mode="bilinear", align_corners=False)
        out.append(up.round().clamp(0, 255).byte())  # resized to 64x64 once, kept as uint8
    return torch.cat(out).numpy(), np.asarray(d.targets, dtype=np.int64)


def load_arrays(name, split, data_dir):
    """uint8 images [N, 3, 64, 64] and int labels, cached as .npy so the slow decode runs once."""
    os.makedirs(data_dir, exist_ok=True)
    xp = os.path.join(data_dir, f"{name}_{split}_x.npy")
    yp = os.path.join(data_dir, f"{name}_{split}_y.npy")
    if not (os.path.exists(xp) and os.path.exists(yp)):
        loader = _load_tinyimagenet if name == "tinyimagenet" else _load_cifar100
        x, y = loader(data_dir, split)
        np.save(xp, x)
        np.save(yp, y)
    return np.load(xp), np.load(yp)


def class_balanced_val_split(y, per_class, seed):
    """Hold out `per_class` images of every class. Returns (train_idx, val_idx)."""
    rng = np.random.RandomState(seed)
    val = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        val.extend(idx[:per_class])
    val = np.sort(np.array(val))
    return np.setdiff1d(np.arange(len(y)), val), val


def class_balanced_subset(y, idx, fraction, seed):
    """ceil(fraction * class size) images per class. Subsets are nested (1% inside 10% inside 100%)
    and identical for every model, because the per-class order depends only on `seed`."""
    rng = np.random.RandomState(seed)
    chosen = []
    for c in np.unique(y[idx]):
        members = idx[y[idx] == c].copy()
        rng.shuffle(members)
        chosen.extend(members[: math.ceil(fraction * len(members))])
    return np.sort(np.array(chosen))


class TensorImageDataset(Dataset):
    """Holds uint8 images in memory. Returns a normalized float image and its label."""

    def __init__(self, x, y, augment=False, pad=4):
        self.x = torch.as_tensor(x)
        self.y = torch.as_tensor(y)
        self.augment = augment
        self.pad = pad
        self.mean = torch.tensor(config.MEAN).view(3, 1, 1)
        self.std = torch.tensor(config.STD).view(3, 1, 1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        img = self.x[i].float().div_(255)
        if self.augment:  # random horizontal flip + random crop from a reflect-padded image
            if torch.rand(1).item() < 0.5:
                img = img.flip(-1)
            h, w = img.shape[-2:]
            padded = F.pad(img.unsqueeze(0), (self.pad,) * 4, mode="reflect")[0]
            dy, dx = torch.randint(0, 2 * self.pad + 1, (2,)).tolist()
            img = padded[:, dy : dy + h, dx : dx + w]
        return (img - self.mean) / self.std, int(self.y[i])


class ImageDataModule(pl.LightningDataModule):
    """Tiny-ImageNet or CIFAR-100 at 64x64.

    train = the class-balanced 450/class part, val = the 50/class hold-out, test = the official split.
    n_train        random subset of train (proxy pretraining runs; labels are never used there)
    label_fraction class-balanced labeled subset of train (1%, 10%, 100% runs)
    """

    def __init__(self, dataset, batch_size, num_workers, n_train=None, label_fraction=None, train_aug=False):
        super().__init__()
        self.dataset = dataset
        self.num_classes = NUM_CLASSES[dataset]
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.n_train = n_train
        self.label_fraction = label_fraction
        self.train_aug = train_aug

    def prepare_data(self):
        for split in ("train", "test"):
            load_arrays(self.dataset, split, config.DATA_DIR)

    def setup(self, stage=None):
        x, y = load_arrays(self.dataset, "train", config.DATA_DIR)
        self.test_x, self.test_y = load_arrays(self.dataset, "test", config.DATA_DIR)
        rng = np.random.RandomState(config.SEED)
        if config.DEBUG_N:  # smoke test only
            keep = np.sort(rng.permutation(len(x))[: config.DEBUG_N])
            x, y = x[keep], y[keep]
            tkeep = np.sort(rng.permutation(len(self.test_x))[: config.DEBUG_N])
            self.test_x, self.test_y = self.test_x[tkeep], self.test_y[tkeep]
        train_idx, val_idx = class_balanced_val_split(y, config.VAL_PER_CLASS, config.SEED)
        self.x, self.y = x, y
        self.val_idx = val_idx
        self.full_train_idx = train_idx  # the k-NN memory bank and the 100% labeled set

        if self.label_fraction is not None:
            used = class_balanced_subset(y, train_idx, self.label_fraction, config.SEED)
        elif self.n_train is not None:
            used = np.sort(rng.permutation(train_idx)[: self.n_train])
        else:
            used = train_idx
        self.train_idx = used

    def _loader(self, x, y, shuffle, augment=False, drop_last=False, batch_size=None):
        return DataLoader(
            TensorImageDataset(x, y, augment=augment),
            batch_size=batch_size or self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            drop_last=drop_last,
        )

    def train_dataloader(self):
        i = self.train_idx
        return self._loader(self.x[i], self.y[i], shuffle=True, augment=self.train_aug, drop_last=True)

    def val_dataloader(self):
        i = self.val_idx
        return self._loader(self.x[i], self.y[i], shuffle=False)

    def test_dataloader(self):
        return self._loader(self.test_x, self.test_y, shuffle=False)

    def bank_dataloader(self, n=None):
        """Clean, unaugmented labeled training images: the k-NN memory bank."""
        i = self.full_train_idx
        if n is not None and n < len(i):
            i = np.sort(np.random.RandomState(config.SEED).permutation(i)[:n])
        return self._loader(self.x[i], self.y[i], shuffle=False)

    def tensors(self, split):
        """Raw uint8 images and labels of 'val' or 'test' (robustness tests corrupt these)."""
        if split == "val":
            return self.x[self.val_idx], self.y[self.val_idx]
        return self.test_x, self.test_y

    def loader_from_tensors(self, x, y):
        return self._loader(x, y, shuffle=False)
