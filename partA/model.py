import torch
import torch.nn as nn
import pytorch_lightning as pl
import torchvision
from torch import optim

import config


def topk_acc(logits, y, k):
    return (logits.topk(k, dim=1).indices == y.view(-1, 1)).any(dim=1).float().mean()


class ConvEncoder(nn.Module):
    """The course's small conv encoder (lec4), widened to 64x64 RGB input.

    Two stride-2 convolutions take 64x64 to 16x16, and a linear layer squeezes the
    64*16*16 = 16384 numbers into latent_dim. Every model in Part A uses this same
    encoder, so the comparison between models is only about how it was trained.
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
        """h for the evaluation protocol: the bottleneck output, or the conv features before it."""
        flat = self.conv(x)
        return self.fc(flat) if layer == "bottleneck" else flat

    def feat_dim(self, layer):
        return self.latent_dim if layer == "bottleneck" else self.flat_dim


class ContractiveAE(pl.LightningModule):
    """Contractive autoencoder (Rifai et al., 2011).

    loss = MSE(x, g(f(x))) + lambda * ||dh/dx||_F^2

    The Jacobian norm is estimated with random projections: for v ~ N(0, I) in latent
    space, E ||v^T J||^2 = ||J||_F^2, and v^T J is one backward pass. lambda = 0 gives
    the plain autoencoder, which is the baseline in A3. The MSE is the mean over pixels
    of the normalized image, so lambda is on the same scale in every run.
    """

    def __init__(self, learning_rate, weight_decay, latent_dim, lambda_contractive, n_proj):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = ConvEncoder(latent_dim)
        side = config.IMG_SIZE // 4
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64 * side * side),  # [B, latent_dim] -> [B, 16384]
            nn.ReLU(),
            nn.Unflatten(1, (64, side, side)),  # [B, 16384] -> [B, 64, 16, 16]
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 32, 32, 32]
            nn.ReLU(),
            # No Sigmoid: the input is mean/std normalized, so its range is not (0, 1).
            nn.ConvTranspose2d(32, config.IN_CHANNELS, kernel_size=3, stride=2, padding=1, output_padding=1),  # -> [B, 3, 64, 64]
        )
        self.mse = nn.MSELoss()

    def forward(self, x):
        return self.decoder(self.encoder(x))

    def jacobian_penalty(self, x):
        """Estimate of ||dh/dx||_F^2, averaged over the batch. Runs in fp32 even under 16-mixed,
        because it needs a second backward pass through the encoder."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.detach().float().requires_grad_(True)
            h = self.encoder(x)
            penalty = 0.0
            for _ in range(self.hparams.n_proj):
                v = torch.randn_like(h)
                (grad,) = torch.autograd.grad((h * v).sum(), x, create_graph=True)
                penalty = penalty + grad.pow(2).sum() / x.shape[0]
            return penalty / self.hparams.n_proj

    def training_step(self, batch, batch_idx):
        x, _ = batch  # the label is never used
        recon = self(x)
        recon_loss = self.mse(recon, x)
        loss = recon_loss
        if self.hparams.lambda_contractive > 0:
            penalty = self.jacobian_penalty(x)
            loss = recon_loss + self.hparams.lambda_contractive * penalty
            self.log("train_penalty", penalty, on_step=False, on_epoch=True)
        self.log("train_recon", recon_loss, on_step=False, on_epoch=True)
        self.log("train_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, _ = batch
        recon = self(x)
        self.log("val_recon", self.mse(recon, x), on_step=False, on_epoch=True, prog_bar=True, batch_size=len(x))
        if batch_idx == 0 and not self.trainer.sanity_checking:
            self._log_reconstructions(x, recon, "val_reconstructions")

    def _log_reconstructions(self, x, recon, tag):
        """Top row: inputs. Bottom row: reconstructions."""
        if self.logger is None or not hasattr(self.logger, "experiment"):
            return
        mean = torch.tensor(config.MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(config.STD, device=x.device).view(1, 3, 1, 1)
        n = min(8, x.size(0))
        images = torch.cat([x[:n], recon[:n].float()]) * std + mean
        grid = torchvision.utils.make_grid(images.clamp(0, 1).detach().cpu(), nrow=n)
        self.logger.experiment.add_image(tag, grid, self.global_step)

    def configure_optimizers(self):
        return optim.Adam(self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)


class LinearProbe(pl.LightningModule):
    """A single linear layer on frozen, cached features: min_{W,b} CE(W h + b, y).

    The encoder is frozen and the images are not augmented, so caching h once gives exactly
    the same result as running the frozen encoder every step, and it is far faster.
    """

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


class EncoderClassifier(pl.LightningModule):
    """Encoder + linear head, all weights trained. Used for fine-tuning and the supervised baseline.

    encoder_path set  -> start from a pretrained encoder (fine-tuning); the head is new and learns
                         head_lr_mult times faster than the encoder.
    encoder_path None -> random init (supervised from scratch). Same architecture, same subsets.
    """

    def __init__(self, num_classes, latent_dim, encoder_path, encoder_lr, head_lr_mult, weight_decay, h_layer):
        super().__init__()
        self.save_hyperparameters()
        self.encoder = ConvEncoder(latent_dim)
        if encoder_path is not None:
            state = torch.load(encoder_path, map_location="cpu", weights_only=True)
            self.encoder.load_state_dict(state)
        self.head = nn.Linear(self.encoder.feat_dim(h_layer), num_classes)
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(self, x):
        return self.head(self.encoder.embed(x, self.hparams.h_layer))

    def _step(self, batch, name):
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.log_dict(
            {f"{name}_loss": loss, f"{name}_top1": topk_acc(logits, y, 1), f"{name}_top5": topk_acc(logits, y, 5)},
            on_step=False, on_epoch=True, prog_bar=(name != "test"), batch_size=len(y),
        )
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def test_step(self, batch, batch_idx):
        self._step(batch, "test")

    def configure_optimizers(self):
        lr = self.hparams.encoder_lr
        groups = [
            {"params": self.encoder.parameters(), "lr": lr},
            {"params": self.head.parameters(), "lr": lr * self.hparams.head_lr_mult},
        ]
        return optim.Adam(groups, weight_decay=self.hparams.weight_decay)
