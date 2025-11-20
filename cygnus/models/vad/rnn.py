from __future__ import annotations

import random
import math
from typing import Optional, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

import optuna
from cygnus.dataloaders.vad import DatasetConfig, AugmentConfig, AVAVADDataModule


# ---------------------------
# Activations + Scheduler
# ---------------------------


def make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


class WarmupCosineScheduler(torch.optim.lr_scheduler.LambdaLR):
    """Linear warmup -> cosine decay to 0."""

    def __init__(self, optimizer, warmup_steps: int, total_steps: int):
        self.warmup_steps = max(0, int(warmup_steps))
        self.total_steps = max(1, int(total_steps))
        super().__init__(optimizer, lr_lambda=self.lr_lambda)

    def lr_lambda(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)
        progress = (step - self.warmup_steps) / float(
            max(1, self.total_steps - self.warmup_steps)
        )
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------
# LightningModule with threshold tuning
# ---------------------------


class RNNVAD(pl.LightningModule):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        rnn_type: str = "gru",  # "gru" or "lstm"
        bidirectional: bool = True,
        dropout: float = 0.1,
        head_layers: int = 1,  # 1 or 2
        head_dim: int = 128,  # if head_layers=2
        head_act: str = "gelu",
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        pos_weight: float = 1.0,
        scheduler_type: str = "warmup_cosine",  # "warmup_cosine" | "onecycle" | "none"
        warmup_ratio: float = 0.05,
        total_steps: int = 20000,
        # threshold tuning
        thr_min: float = 0.05,
        thr_max: float = 0.95,
        thr_steps: int = 19,
    ):
        super().__init__()
        self.save_hyperparameters()

        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[rnn_type.lower()]
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        out_dim = hidden_dim * (2 if bidirectional else 1)
        act = make_activation(head_act)

        if head_layers == 1:
            self.head = nn.Sequential(
                nn.LayerNorm(out_dim),
                nn.Dropout(dropout),
                nn.Linear(out_dim, 1),
            )
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(out_dim),
                nn.Dropout(dropout),
                nn.Linear(out_dim, head_dim),
                act,
                nn.Dropout(dropout),
                nn.Linear(head_dim, 1),
            )

        self.register_buffer(
            "pos_weight_tensor", torch.tensor([pos_weight], dtype=torch.float32)
        )

        # for threshold tuning on validation epoch end
        self._val_probs: List[torch.Tensor] = []
        self._val_targets: List[torch.Tensor] = []

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        logits = self.head(out).squeeze(-1)
        return logits

    @staticmethod
    def masked_bce_with_logits(logits, targets, mask, pos_weight):
        targets = targets.float()
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight, reduction="none"
        )
        loss = loss * mask.float()
        return loss.sum() / mask.float().sum().clamp_min(1.0)

    @staticmethod
    def masked_metrics_at_threshold(probs, targets, mask, thr: float):
        preds = (probs >= thr).long()
        targets = targets.long()
        m = mask

        tp = ((preds == 1) & (targets == 1) & m).sum()
        tn = ((preds == 0) & (targets == 0) & m).sum()
        fp = ((preds == 1) & (targets == 0) & m).sum()
        fn = ((preds == 0) & (targets == 1) & m).sum()

        acc = (tp + tn).float() / (tp + tn + fp + fn).float().clamp_min(1.0)
        precision = tp.float() / (tp + fp).float().clamp_min(1.0)
        recall = tp.float() / (tp + fn).float().clamp_min(1.0)
        f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)
        return acc, precision, recall, f1

    def training_step(self, batch, batch_idx):
        x, y, lengths, mask, = batch
        logits = self(x, lengths)
        loss = self.masked_bce_with_logits(
            logits, y, mask, pos_weight=self.pos_weight_tensor.to(logits.device)
        )

        probs = torch.sigmoid(logits).detach()
        _, _, _, f1 = self.masked_metrics_at_threshold(probs, y, mask, thr=0.5)

        self.log_dict(
            {"train_loss": loss, "train_f1@0.5": f1},
            prog_bar=True,
            on_step=True,
            on_epoch=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        x, y, lengths, mask, = batch
        logits = self(x, lengths)
        loss = self.masked_bce_with_logits(
            logits, y, mask, pos_weight=self.pos_weight_tensor.to(logits.device)
        )

        probs = torch.sigmoid(logits)
        _, _, _, f1_05 = self.masked_metrics_at_threshold(probs, y, mask, thr=0.5)

        self.log_dict(
            {"val_loss": loss, "val_f1@0.5": f1_05},
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

        # accumulate masked probs/targets for threshold sweep
        m = mask
        self._val_probs.append(probs[m].detach().float().cpu())
        self._val_targets.append(y[m].detach().long().cpu())

    def on_validation_epoch_end(self):
        if not self._val_probs:
            return

        probs = torch.cat(self._val_probs, dim=0)
        targets = torch.cat(self._val_targets, dim=0)
        self._val_probs.clear()
        self._val_targets.clear()

        thr_grid = torch.linspace(
            self.hparams.thr_min, self.hparams.thr_max, int(self.hparams.thr_steps)
        )
        best_f1 = -1.0
        best_thr = 0.5
        best_prec = 0.0
        best_rec = 0.0

        # Vectorized-ish sweep (loop over thresholds is fine; grid is small)
        for thr in thr_grid.tolist():
            preds = (probs >= thr).long()
            tp = ((preds == 1) & (targets == 1)).sum().item()
            fp = ((preds == 1) & (targets == 0)).sum().item()
            fn = ((preds == 0) & (targets == 1)).sum().item()

            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = (2 * prec * rec) / max(1e-8, (prec + rec))

            if f1 > best_f1:
                best_f1 = f1
                best_thr = thr
                best_prec = prec
                best_rec = rec

        self.log("val_f1_best", float(best_f1), prog_bar=True, on_epoch=True)
        self.log("val_thr_best", float(best_thr), prog_bar=True, on_epoch=True)
        self.log("val_prec_best", float(best_prec), prog_bar=False, on_epoch=True)
        self.log("val_rec_best", float(best_rec), prog_bar=False, on_epoch=True)
        # self._log_random_val_plot()

    def configure_optimizers(self):
        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )

        stype = self.hparams.scheduler_type.lower()
        if stype == "none":
            return opt

        if stype == "onecycle":
            sch = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=self.hparams.lr,
                total_steps=int(self.hparams.total_steps),
                pct_start=0.1,
                anneal_strategy="cos",
                cycle_momentum=False,
            )
            return {
                "optimizer": opt,
                "lr_scheduler": {"scheduler": sch, "interval": "step"},
            }

        warmup_steps = int(self.hparams.total_steps * float(self.hparams.warmup_ratio))
        sch = WarmupCosineScheduler(
            opt, warmup_steps=warmup_steps, total_steps=int(self.hparams.total_steps)
        )
        return {
            "optimizer": opt,
            "lr_scheduler": {"scheduler": sch, "interval": "step"},
        }

# ---------------------------
# Optuna tuning
# ---------------------------


def optuna_objective(
    trial,
    csv_path: str,
    audio_root: str,
    noise_dir: Optional[str],
    num_workers: int = 6,
    val_frac: float = 0.05,
    seed: int = 1234,
):
    from optuna.integration import PyTorchLightningPruningCallback
    from pytorch_lightning.callbacks import EarlyStopping

    # ----- data params -----
    feature_type = trial.suggest_categorical("feature_type", ["logmel", "raw"])
    window_sec = trial.suggest_categorical("window_sec", [2.0, 4.0, 6.0, 8.0])
    hop_ms = trial.suggest_categorical("hop_ms", [30.0, 10.0])
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 24, 32])

    p_speech_window = trial.suggest_float("p_speech_window", 0.3, 0.8)

    n_mels = (
        trial.suggest_categorical("n_mels", [40, 64, 80])
        if feature_type == "logmel"
        else 0
    )

    ds_cfg = DatasetConfig(
        target_sr=16000,
        frame_ms=30.0,
        hop_ms=hop_ms,
        window_sec=window_sec,
        feature_type=feature_type,
        n_mels=n_mels if feature_type == "logmel" else 64,
        train=True,
        audio_ext="wav",
        effective_length=200000,
        p_speech_window=p_speech_window,
    )

    # ----- model params -----
    hidden_dim = trial.suggest_categorical("hidden_dim", [64, 96, 128, 192, 256])
    num_layers = trial.suggest_int("num_layers", 1, 4)
    bidirectional = trial.suggest_categorical("bidirectional", [True, False])
    dropout = trial.suggest_float("dropout", 0.0, 0.4)
    rnn_type = trial.suggest_categorical("rnn_type", ["gru", "lstm"])

    head_layers = trial.suggest_categorical("head_layers", [1, 2])
    head_dim = (
        trial.suggest_categorical("head_dim", [64, 128, 256])
        if head_layers == 2
        else 128
    )
    head_act = trial.suggest_categorical("head_act", ["relu", "gelu", "silu", "tanh"])

    # ----- training params -----
    lr = trial.suggest_float("lr", 1e-5, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 3e-2, log=True)
    grad_clip = trial.suggest_float("grad_clip", 0.1, 2.0)
    pos_weight = trial.suggest_float("pos_weight", 1.0, 6.0)

    scheduler_type = trial.suggest_categorical(
        "scheduler", ["warmup_cosine", "onecycle", "none"]
    )
    warmup_ratio = trial.suggest_float("warmup_ratio", 0.0, 0.15)

    max_steps = trial.suggest_categorical("max_steps", [3000, 6000, 10000])

    input_dim = (
        ds_cfg.n_mels
        if feature_type == "logmel"
        else int(ds_cfg.target_sr * (ds_cfg.frame_ms / 1000.0))
    )

    dm = AVAVADDataModule(
        csv_path=csv_path,
        audio_root=audio_root,
        noise_dir=noise_dir,
        cfg=ds_cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        val_frac=val_frac,
        seed=seed,
        aug_cfg=AugmentConfig(),
    )

    model = RNNVAD(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        rnn_type=rnn_type,
        bidirectional=bidirectional,
        dropout=dropout,
        head_layers=head_layers,
        head_dim=head_dim,
        head_act=head_act,
        lr=lr,
        weight_decay=weight_decay,
        pos_weight=pos_weight,
        scheduler_type=scheduler_type,
        warmup_ratio=warmup_ratio,
        total_steps=max_steps,
        # threshold sweep config (fixed)
        thr_steps=21,
    )

    callbacks = [
        PyTorchLightningPruningCallback(trial, monitor="val_f1_best"),
        EarlyStopping(monitor="val_f1_best", mode="max", patience=5),
    ]

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else 32,
        max_steps=max_steps,
        log_every_n_steps=50,
        enable_checkpointing=True,
        enable_progress_bar=True,
        callbacks=callbacks,
        gradient_clip_val=grad_clip,
    )

    trainer.fit(model, datamodule=dm)

    val_f1 = trainer.callback_metrics.get("val_f1_best")
    if val_f1 is None:
        return 0.0
    return float(val_f1.detach().cpu().item())


def run_optuna_search(
    csv_path: str,
    audio_root: str,
    noise_dir: Optional[str],
    n_trials: int = 50,
    study_name: str = "vad_rnn_search",
    storage: Optional[str] = None,  # e.g. "sqlite:///optuna_vad.db"
    num_workers: int = 6,
    val_frac: float = 0.05,
    seed: int = 1234,
) -> "optuna.Study":
    import optuna

    sampler = optuna.samplers.TPESampler(seed=seed, multivariate=True)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        sampler=sampler,
        pruner=pruner,
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: optuna_objective(
            trial,
            csv_path=csv_path,
            audio_root=audio_root,
            noise_dir=noise_dir,
            num_workers=num_workers,
            val_frac=val_frac,
            seed=seed,
        ),
        n_trials=n_trials,
    )

    return study


def build_from_best_params(
    best: Dict[str, Any],
    csv_path: str,
    audio_root: str,
    noise_dir: Optional[str],
    num_workers: int = 6,
    val_frac: float = 0.05,
    seed: int = 1234,
    max_steps: int = 50000,
):
    feature_type = best["feature_type"]
    ds_cfg = DatasetConfig(
        target_sr=16000,
        frame_ms=30.0,
        hop_ms=best["hop_ms"],
        window_sec=best["window_sec"],
        feature_type=feature_type,
        n_mels=(best.get("n_mels", 64) if feature_type == "logmel" else 64),
        train=True,
        audio_ext="wav",
        effective_length=200000,
        p_speech_window=best.get("p_speech_window", 0.6),
    )

    input_dim = (
        ds_cfg.n_mels
        if feature_type == "logmel"
        else int(ds_cfg.target_sr * (ds_cfg.frame_ms / 1000.0))
    )

    dm = AVAVADDataModule(
        csv_path=csv_path,
        audio_root=audio_root,
        noise_dir=noise_dir,
        cfg=ds_cfg,
        batch_size=int(best["batch_size"]),
        num_workers=num_workers,
        val_frac=val_frac,
        seed=seed,
        aug_cfg=AugmentConfig(),
    )

    model = RNNVAD(
        input_dim=input_dim,
        hidden_dim=int(best["hidden_dim"]),
        num_layers=int(best["num_layers"]),
        rnn_type=str(best["rnn_type"]),
        bidirectional=bool(best["bidirectional"]),
        dropout=float(best["dropout"]),
        head_layers=int(best["head_layers"]),
        head_dim=int(best.get("head_dim", 128)),
        head_act=str(best["head_act"]),
        lr=float(best["lr"]),
        weight_decay=float(best["weight_decay"]),
        pos_weight=float(best["pos_weight"]),
        scheduler_type=str(best["scheduler"]),
        warmup_ratio=float(best["warmup_ratio"]),
        total_steps=int(max_steps),
        thr_steps=31,
    )

    return model, dm
