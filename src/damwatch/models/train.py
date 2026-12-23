"""Entraînement d'un U-Net (encodeur ResNet18 pré-entraîné ImageNet) pour segmenter l'eau, sur CPU.

Usage :
    python -m damwatch.models.train --epochs 30
Sortie : models/unet_water.pt (poids + statistiques de normalisation + historique), suivi MLflow si installé.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from damwatch.config import ROOT
from damwatch.models.features import CHANNELS, standardize
from damwatch.models.sen1floods11 import chip_ids, load_chip

MODEL_PATH = ROOT / "models" / "unet_water.pt"


class ChipDataset(Dataset):
    """Tuiles gardées en mémoire en float16 (train ≈ 1 Go) : la machine n'a que 8 Go de RAM."""

    def __init__(self, split: str, mean=None, std=None, crop: int | None = 256, augment: bool = False):
        self.items = []
        for c in chip_ids(split):
            x, y = load_chip(c)
            if (y >= 0).mean() > 0.2:  # écarte les tuiles presque entièrement sans annotation
                self.items.append((x.astype("float16"), y))
        self.mean, self.std, self.crop, self.augment = mean, std, crop, augment

    def __len__(self):
        return len(self.items) * (4 if self.crop else 1)  # plusieurs découpes aléatoires par tuile et par époque

    def __getitem__(self, i):
        x, y = self.items[i % len(self.items)]
        if self.crop:
            r, c = np.random.randint(0, x.shape[1] - self.crop + 1, 2)
            x, y = x[:, r:r + self.crop, c:c + self.crop], y[r:r + self.crop, c:c + self.crop]
        if self.augment:
            k = np.random.randint(4)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k)
            if np.random.rand() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        x = standardize(np.ascontiguousarray(x, dtype="float32"), self.mean, self.std)
        return torch.from_numpy(x), torch.from_numpy(np.ascontiguousarray(y).astype("int64"))


def channel_stats(ds: ChipDataset) -> tuple[np.ndarray, np.ndarray]:
    # sous-échantillonnage (1 pixel sur 16) pour tenir en mémoire
    stack = np.concatenate([x[:, ::4, ::4][:, y[::4, ::4] >= 0].astype("float32") for x, y in ds.items], axis=1)
    return stack.mean(axis=1).astype("float32"), (stack.std(axis=1) + 1e-6).astype("float32")


def build_model(encoder_weights: str | None = "imagenet") -> torch.nn.Module:
    return smp.Unet("resnet18", encoder_weights=encoder_weights, in_channels=len(CHANNELS), classes=1)


def masked_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BCE + Dice, en ignorant les pixels sans annotation (-1)."""
    valid = target >= 0
    logits, t = logits[:, 0][valid], target[valid].float()
    bce = F.binary_cross_entropy_with_logits(logits, t)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice


@torch.no_grad()
def iou_on(model, loader) -> float:
    model.eval()
    inter = union = 0
    for x, y in loader:
        pred = model(x)[:, 0] > 0
        valid = y >= 0
        inter += ((pred & (y == 1)) & valid).sum().item()
        union += ((pred | (y == 1)) & valid).sum().item()
    return inter / max(union, 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    torch.manual_seed(0)
    np.random.seed(0)

    train = ChipDataset("train", augment=True)
    mean, std = channel_stats(train)
    train.mean, train.std = mean, std
    valid = ChipDataset("valid", mean, std, crop=None)
    print(f"train : {len(train.items)} tuiles | valid : {len(valid.items)} tuiles | {torch.get_num_threads()} threads")
    tl = DataLoader(train, batch_size=args.batch, shuffle=True, num_workers=0)
    vl = DataLoader(valid, batch_size=2, num_workers=0)

    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    try:
        import mlflow

        # MLflow ≥ 3 n'accepte plus le stockage en dossier ./mlruns : métadonnées en SQLite, artefacts en local
        mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
        if mlflow.get_experiment_by_name("damwatch-unet") is None:
            mlflow.create_experiment("damwatch-unet", artifact_location=(ROOT / "mlartifacts").as_uri())
        mlflow.set_experiment("damwatch-unet")
        run = mlflow.start_run()
        mlflow.log_params(vars(args) | {"encoder": "resnet18", "channels": ",".join(CHANNELS)})
    except Exception as exc:  # le suivi d'expériences ne doit jamais bloquer l'entraînement
        print(f"MLflow désactivé : {exc.__class__.__name__}: {str(exc)[:200]}")
        mlflow, run = None, None

    best, history, stale = -1.0, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, losses = time.time(), []
        for x, y in tl:
            opt.zero_grad()
            loss = masked_loss(model(x), y)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        v_iou = iou_on(model, vl)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "valid_iou": v_iou})
        print(f"époque {epoch:2d}  perte {np.mean(losses):.4f}  IoU valid {v_iou:.4f}  ({time.time() - t0:.0f} s)",
              flush=True)
        if mlflow:
            mlflow.log_metrics({"loss": float(np.mean(losses)), "valid_iou": v_iou}, step=epoch)
        if v_iou > best:
            best, stale = v_iou, 0
            MODEL_PATH.parent.mkdir(exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "mean": mean, "std": std, "channels": CHANNELS,
                        "epoch": epoch, "valid_iou": v_iou}, MODEL_PATH)
        else:
            stale += 1
            if stale >= args.patience:
                print("arrêt anticipé")
                break

    (ROOT / "models" / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    if mlflow:
        mlflow.log_metric("best_valid_iou", best)
        mlflow.log_artifact(str(MODEL_PATH))
        mlflow.end_run()
    print(f"meilleure IoU valid : {best:.4f} -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
