# Évaluation de la segmentation de l'eau — Sen1Floods11 (annotations manuelles)

Modèle : U-Net ResNet18, 8 canaux (B02, B03, B04, B08, B11, B12, MNDWI, NDWI), meilleure époque 11 (IoU validation 0.816). Métriques calculées pixel à pixel sur la classe « eau ».


## Test (mêmes pays que l'entraînement, tuiles jamais vues) — 87 tuiles

| Méthode | IoU | F1 | Précision | Rappel |
|---|---|---|---|---|
| MNDWI > 0 | 0.659 | 0.795 | 0.675 | 0.965 |
| MNDWI + Otsu (baseline) | 0.571 | 0.727 | 0.597 | 0.929 |
| U-Net ResNet18 | 0.835 | 0.910 | 0.929 | 0.892 |

## Bolivie (pays jamais vu : généralisation) — 15 tuiles

| Méthode | IoU | F1 | Précision | Rappel |
|---|---|---|---|---|
| MNDWI > 0 | 0.551 | 0.711 | 0.561 | 0.970 |
| MNDWI + Otsu (baseline) | 0.499 | 0.666 | 0.516 | 0.939 |
| U-Net ResNet18 | 0.814 | 0.898 | 0.914 | 0.882 |

![Exemples](figures/unet_examples.png)


*Limite : Sen1Floods11 fournit des réflectances L1C (sommet de l'atmosphère) alors que DamWatch utilise des L2A (surface). Les indices MNDWI/NDWI en entrée atténuent cet écart ; l'application aux retenues marocaines est contrôlée séparément (`damwatch.models.morocco`).*
