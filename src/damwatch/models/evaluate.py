"""Évaluation sur les tuiles annotées à la main de Sen1Floods11 : seuil fixe vs Otsu vs U-Net.

Usage :
    python -m damwatch.models.evaluate
Sorties : docs/unet_evaluation.md, docs/figures/unet_examples.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from damwatch.config import ROOT
from damwatch.models.features import CHANNELS, standardize
from damwatch.models.sen1floods11 import chip_ids, load_chip
from damwatch.models.train import MODEL_PATH, build_model
from damwatch.pipeline.monthly import otsu_bounded
from damwatch.viz import FIGURES

MNDWI = CHANNELS.index("MNDWI")


def load_model(path=MODEL_PATH):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(encoder_weights=None)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model, ckpt, feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """feats (8, H, W) -> (masque booléen, probabilité). H et W sont complétés au multiple de 32."""
    h, w = feats.shape[1:]
    ph, pw = (-h) % 32, (-w) % 32
    x = standardize(feats, ckpt["mean"], ckpt["std"])
    x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    prob = torch.sigmoid(model(torch.from_numpy(x)[None]))[0, 0, :h, :w].numpy()
    return prob > 0.5, prob


def confusion(pred: np.ndarray, label: np.ndarray) -> np.ndarray:
    v = label >= 0
    p, t = pred[v], label[v] == 1
    return np.array([(p & t).sum(), (p & ~t).sum(), (~p & t).sum(), (~p & ~t).sum()], dtype="int64")


def scores(c: np.ndarray) -> dict:
    tp, fp, fn, _ = c
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"IoU": tp / max(tp + fp + fn, 1), "F1": 2 * prec * rec / max(prec + rec, 1e-9),
            "précision": prec, "rappel": rec}


def evaluate_split(split: str, model, ckpt) -> tuple[dict, list]:
    methods = {"MNDWI > 0": np.zeros(4, "int64"), "MNDWI + Otsu (baseline)": np.zeros(4, "int64"),
               "U-Net ResNet18": np.zeros(4, "int64")}
    per_chip = []
    for cid in chip_ids(split):
        feats, label = load_chip(cid)
        if (label >= 0).mean() < 0.2:
            continue
        m = feats[MNDWI]
        valid = label >= 0
        thr = otsu_bounded(m[valid])
        preds = {"MNDWI > 0": m > 0, "MNDWI + Otsu (baseline)": m > thr, "U-Net ResNet18": predict(model, ckpt, feats)[0]}
        ious = {}
        for k, pr in preds.items():
            c = confusion(pr, label)
            methods[k] += c
            ious[k] = scores(c)["IoU"] if (label == 1).any() or pr[valid].any() else np.nan
        per_chip.append({"chip": cid, **ious})
    return {k: scores(c) for k, c in methods.items()}, per_chip


def examples_figure(per_chip: list, model, ckpt, out, n: int = 4) -> None:
    """Tuiles où le U-Net gagne le plus sur Otsu (et où l'eau est présente)."""
    rows = [r for r in per_chip if np.isfinite(r["U-Net ResNet18"]) and np.isfinite(r["MNDWI + Otsu (baseline)"])]
    rows = sorted(rows, key=lambda r: r["U-Net ResNet18"] - r["MNDWI + Otsu (baseline)"], reverse=True)[:n]
    fig, axes = plt.subplots(len(rows), 4, figsize=(14, 3.6 * len(rows)), constrained_layout=True)
    for ax_row, r in zip(np.atleast_2d(axes), rows):
        feats, label = load_chip(r["chip"])
        rgb = np.clip(np.dstack([feats[2], feats[1], feats[0]]) / 0.3, 0, 1)
        m = feats[MNDWI]
        otsu = m > otsu_bounded(m[label >= 0])
        unet = predict(model, ckpt, feats)[0]
        lab = np.where(label < 0, np.nan, label)
        for ax, img, title in zip(ax_row, [rgb, lab, otsu, unet],
                                  [r["chip"], "Annotation manuelle",
                                   f"Otsu (IoU {r['MNDWI + Otsu (baseline)']:.2f})",
                                   f"U-Net (IoU {r['U-Net ResNet18']:.2f})"]):
            ax.imshow(img, cmap=None if img.ndim == 3 else "Blues", interpolation="nearest")
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
    fig.savefig(out, dpi=90)
    plt.close(fig)


def main() -> None:
    model, ckpt = load_model()
    lines = ["# Évaluation de la segmentation de l'eau — Sen1Floods11 (annotations manuelles)\n",
             f"Modèle : U-Net ResNet18, 8 canaux ({', '.join(CHANNELS)}), meilleure époque {ckpt['epoch']} "
             f"(IoU validation {ckpt['valid_iou']:.3f}). Métriques calculées pixel à pixel sur la classe « eau ».\n"]
    results, all_chips = {}, []
    for split, label in [("test", "Test (mêmes pays que l'entraînement, tuiles jamais vues)"),
                         ("bolivia", "Bolivie (pays jamais vu : généralisation)")]:
        res, per_chip = evaluate_split(split, model, ckpt)
        results[split] = res
        all_chips += per_chip
        lines += [f"\n## {label} — {len(per_chip)} tuiles\n", "| Méthode | IoU | F1 | Précision | Rappel |",
                  "|---|---|---|---|---|"]
        lines += [f"| {k} | {v['IoU']:.3f} | {v['F1']:.3f} | {v['précision']:.3f} | {v['rappel']:.3f} |"
                  for k, v in res.items()]
        print(split, json.dumps({k: round(v["IoU"], 3) for k, v in res.items()}, ensure_ascii=False))
    FIGURES.mkdir(parents=True, exist_ok=True)
    examples_figure(all_chips, model, ckpt, FIGURES / "unet_examples.png")
    lines += ["\n![Exemples](figures/unet_examples.png)\n",
              "\n*Limite : Sen1Floods11 fournit des réflectances L1C (sommet de l'atmosphère) alors que DamWatch "
              "utilise des L2A (surface). Les indices MNDWI/NDWI en entrée atténuent cet écart ; l'application aux "
              "retenues marocaines est contrôlée séparément (`damwatch.models.morocco`).*\n"]
    (ROOT / "docs" / "unet_evaluation.md").write_text("\n".join(lines), encoding="utf-8")
    (ROOT / "models" / "evaluation.json").write_text(json.dumps(results, indent=2, ensure_ascii=False, default=float),
                                                     encoding="utf-8")
    print("-> docs/unet_evaluation.md")


if __name__ == "__main__":
    main()
