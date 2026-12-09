import pytorch_lightning as pl
import torch
import torch.nn as nn
from torch import optim

import config
from augment import Views
from losses import alignment, contrastive_loss, per_dim_std, uniformity


def topk_acc(logits, y, k):
    return (logits.topk(k, dim=1).indices == y.view(-1, 1)).any(dim=1).float().mean()


class ConvEncoder(nn.Module):
    """The course's small conv encoder (lec4) at 64x64 RGB, identical to Part A.

    Two stride-2 convolutions take 64x64 to 16x16, and a linear layer squeezes the 64*16*16 = 16384 numbers into
    latent_dim. Part A's autoencoders used exactly this encoder, so Part A and Part B differ only in how it was trained.
    """

    def __init__(self, latent_dim):
        super().__init__()
        side = config.IMG_SIZE // 4
        self.flat_dim = 64 * side * side
        self.latent_dim = latent_dim
        self.conv = nn.Sequential(
            nn.Conv2d(config.IN_CHANNELS, 32, kernel_size=3, stride=2, padding=1),  # [B, 3, 64, 64] -> [B, 32, 32, 32]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 32, 32] -> [B, 64, 16, 16]
            nn.ReLU(),
            nn.Flatten(),  # [B, 64, 16, 16] -> [B, 16384]
        )
        self.fc = nn.Linear(self.flat_dim, latent_dim)  # [B, 16384] -> [B, latent_dim]

    def forward(self, x):
        return self.fc(self.conv(x))

    def embed(self, x, layer):
        flat = self.conv(x)
        return self.fc(flat) if layer == "bottleneck" else flat

    def feat_dim(self, layer):
        return self.latent_dim if layer == "bottleneck" else self.flat_dim


class SimCLR(pl.LightningModule):
    """SimCLR (Chen et al., 2020) with a choice of contrastive loss.

    Each image gets two random views (made on the GPU, augment.py). The encoder f gives h, the projection head g
    gives z = g(h), and the loss compares the views of the batch (losses.py). After training only the encoder is kept:
    the evaluation uses h, as in Part A.

    Validation uses the same augmentations with a fixed seed per batch, so every model is measured on the same views.
    It logs the loss and the representation checks the assignment asks for: alignment, uniformity and the
    per-dimension std of the normalised z.
    """

    def __init__(self, learning_rate, weight_decay, latent_dim, projector_dim, loss, temperature, lam, uniform_t, recipe):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = ConvEncoder(latent_dim)
        self.projector = nn.Sequential(  # g(h): Linear -> ReLU -> Linear, with a 4x wider hidden layer (lec4)
            nn.Linear(latent_dim, 4 * projector_dim),
            nn.ReLU(inplace=True),
            nn.Linear(4 * projector_dim, projector_dim),
        )
        self.views = Views(recipe)

    def _two_views(self, x):
        """x arrives normalised from the data loader; augment in [0, 1], then normalise again."""
        x01 = self.views.unnormalise(x)
        with torch.no_grad():
            return self.views(x01), self.views(x01)

    def _project(self, v1, v2):
        return self.projector(self.encoder(v1)), self.projector(self.encoder(v2))

    def _loss(self, z1, z2):
        hp = self.hparams
        return contrastive_loss(hp.loss, z1, z2, hp.temperature, hp.lam, hp.uniform_t)

    def training_step(self, batch, batch_idx):
        x, _ = batch  # the label is never used
        z1, z2 = self._project(*self._two_views(x))
        loss = self._loss(z1, z2)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        devices = [x.device] if x.is_cuda else []
        with torch.random.fork_rng(devices=devices):  # the same views for every model and every epoch
            torch.manual_seed(config.SEED + batch_idx)
            v1, v2 = self._two_views(x)
        z1, z2 = self._project(v1, v2)
        z = torch.cat([z1, z2])
        self.log_dict({
            "val_loss": self._loss(z1, z2),
            "val_align": alignment(z1, z2),
            "val_uniform": (uniformity(z1, self.hparams.uniform_t) + uniformity(z2, self.hparams.uniform_t)) / 2,
            "val_zstd": per_dim_std(z),
        }, on_step=False, on_epoch=True, batch_size=len(x))

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)


class LinearProbe(pl.LightningModule):
    """A single linear layer on frozen, cached features: min_{W,b} CE(W h + b, y). Same as Part A."""

    def __init__(self, feat_dim, num_classes, learning_rate, weight_decay):
        super().__init__()
        self.save_hyperparameters()
        self.linear = nn.Linear(feat_dim, num_classes)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, h):
        return self.linear(h)

    def _step(self, batch, name):
        h, y = batch
        logits = self(h)
        loss = self.loss_fn(logits, y)
        self.log_dict(
            {f"{name}_loss": loss, f"{name}_top1": topk_acc(logits, y, 1), f"{name}_top5": topk_acc(logits, y, 5)},
            on_step=False, on_epoch=True, batch_size=len(y),
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)
