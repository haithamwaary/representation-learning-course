from pytorch_lightning.callbacks import Callback, TQDMProgressBar

import config
from knn import extract_features, knn_scores, topk_accuracy


class ColabProgressBar(TQDMProgressBar):
    """tqdm bar without the separate validation bar (Colab cannot redraw a second line)."""

    def init_validation_tqdm(self):
        bar = super().init_validation_tqdm()
        bar.disable = True
        return bar


class KNNEvalCallback(Callback):
    """Selects models by representation quality, not by reconstruction error.

    After validation, every KNN_EVERY epochs and always on the last one, embed a labeled memory
    bank and the validation split with the current encoder and log the k-NN accuracy.
    Labels are used here for evaluation only, never for the autoencoder's loss.
    """

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        epoch = trainer.current_epoch
        if not (epoch + 1 >= trainer.max_epochs or (epoch + 1) % config.KNN_EVERY == 0):
            return
        dm = trainer.datamodule
        bank_f, bank_y = extract_features(pl_module.encoder, dm.bank_dataloader(config.KNN_BANK_N))
        val_f, val_y = extract_features(pl_module.encoder, dm.val_dataloader())
        acc = topk_accuracy(knn_scores(bank_f, bank_y, val_f, dm.num_classes), val_y)
        pl_module.log("val_knn_top1", acc["top1"], prog_bar=True)
        pl_module.log("val_knn_top5", acc["top5"])


class EpochMetricsCallback(Callback):
    """One point per epoch under "epoch/...", so runs with different dataset sizes share an x-axis."""

    NAMES = [
        "train_loss", "train_recon", "train_penalty", "train_top1", "train_top5",
        "val_loss", "val_recon", "val_top1", "val_top5", "val_knn_top1", "val_knn_top5",
    ]

    def _log(self, trainer):
        metrics = {}
        for name in self.NAMES:
            value = trainer.callback_metrics.get(f"{name}_epoch", trainer.callback_metrics.get(name))
            if value is not None:
                metrics[f"epoch/{name}"] = value.item()
        if metrics and trainer.logger is not None:
            trainer.logger.log_metrics(metrics, step=trainer.current_epoch)

    def on_train_epoch_end(self, trainer, pl_module):
        self._log(trainer)
