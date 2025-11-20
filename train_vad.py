from __future__ import annotations

import argparse
import json
from typing import Optional, Dict, Any

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from cygnus.dataloaders.vad import DatasetConfig, AugmentConfig, AVAVADDataModule
from cygnus.models.vad.rnn import RNNVAD, build_from_best_params


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--audio_root", type=str, required=True)
    p.add_argument("--noise_dir", type=str, default=None)

    # Either provide best params JSON or optuna storage+study
    p.add_argument(
        "--best_params_json",
        type=str,
        default=None,
        help="Path to JSON with best hyperparams.",
    )
    p.add_argument(
        "--optuna_storage",
        type=str,
        default=None,
        help='e.g. "sqlite:///optuna_vad.db"',
    )
    p.add_argument("--optuna_study", type=str, default=None)

    # Training
    p.add_argument("--max_steps", type=int, default=50000)
    p.add_argument("--val_frac", type=float, default=0.05)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--precision", type=str, default="16-mixed")

    # Fallback fixed config if no best params supplied
    p.add_argument(
        "--feature_type", type=str, default="logmel", choices=["logmel", "raw"]
    )
    p.add_argument("--batch_size", type=int, default=5)
    p.add_argument("--window_sec", type=float, default=6.0)
    p.add_argument("--hop_ms", type=float, default=30.0)
    p.add_argument("--n_mels", type=int, default=64)
    p.add_argument("--p_speech_window", type=float, default=0.6)

    # Model fallback
    p.add_argument("--hidden_dim", type=int, default=192)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--bidirectional", action="store_true")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--rnn_type", type=str, default="gru", choices=["gru", "lstm"])
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--pos_weight", type=float, default=2.0)
    p.add_argument(
        "--scheduler",
        type=str,
        default="warmup_cosine",
        choices=["warmup_cosine", "onecycle", "none"],
    )
    p.add_argument("--warmup_ratio", type=float, default=0.05)

    # misc
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--save_dir", type=str, default="checkpoints/vad_rnn")

    return p.parse_args()


def load_best_params(args) -> Optional[Dict[str, Any]]:
    if args.best_params_json:
        with open(args.best_params_json, "r", encoding="utf-8") as f:
            return json.load(f)

    if args.optuna_storage and args.optuna_study:
        import optuna

        study = optuna.load_study(
            study_name=args.optuna_study, storage=args.optuna_storage
        )
        return dict(study.best_trial.params)

    return None


def main():
    args = parse_args()
    pl.seed_everything(args.seed)

    best = load_best_params(args)

    if best is not None:
        model, dm = build_from_best_params(
            best=best,
            csv_path=args.csv,
            audio_root=args.audio_root,
            noise_dir=args.noise_dir,
            num_workers=args.num_workers,
            val_frac=args.val_frac,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        grad_clip = float(best.get("grad_clip", args.grad_clip))
    else:
        # fixed config fallback
        ds_cfg = DatasetConfig(
            target_sr=16000,
            frame_ms=30.0,
            hop_ms=args.hop_ms,
            window_sec=args.window_sec,
            feature_type=args.feature_type,
            n_mels=args.n_mels,
            train=True,
            audio_ext="wav",
            effective_length=200000,
            p_speech_window=args.p_speech_window,
        )

        input_dim = (
            ds_cfg.n_mels
            if ds_cfg.feature_type == "logmel"
            else int(ds_cfg.target_sr * (ds_cfg.frame_ms / 1000.0))
        )

        dm = AVAVADDataModule(
            csv_path=args.csv,
            audio_root=args.audio_root,
            noise_dir=args.noise_dir,
            cfg=ds_cfg,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            val_frac=args.val_frac,
            seed=args.seed,
            aug_cfg=AugmentConfig(),
        )

        model = RNNVAD(
            input_dim=input_dim,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            rnn_type=args.rnn_type,
            bidirectional=args.bidirectional,
            dropout=args.dropout,
            head_layers=2,
            head_dim=128,
            head_act="gelu",
            lr=args.lr,
            weight_decay=args.weight_decay,
            pos_weight=args.pos_weight,
            scheduler_type=args.scheduler,
            warmup_ratio=args.warmup_ratio,
            total_steps=args.max_steps,
            thr_steps=31,
        )
        grad_clip = args.grad_clip

    callbacks = [
        ModelCheckpoint(
            monitor="val_f1_best",
            mode="max",
            save_top_k=3,
            filename="vad-{epoch:02d}-{val_f1_best:.4f}-{val_thr_best:.2f}",
            dirpath=args.save_dir,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    logger = TensorBoardLogger(save_dir=args.save_dir, name="tb")

    trainer = pl.Trainer(
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        logger=logger,
        precision=args.precision if torch.cuda.is_available() else 32,
        max_steps=args.max_steps,
        log_every_n_steps=args.log_every,
        callbacks=callbacks,
        gradient_clip_val=grad_clip,
        default_root_dir=args.save_dir,
    )

    trainer.fit(model, datamodule=dm)


if __name__ == "__main__":
    main()
