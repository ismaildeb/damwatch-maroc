# Plan de travail — DamWatch Maroc (~5 semaines)

Objectif : un projet démontrable **avant février 2027** (candidatures PFE).
Chaque semaine se termine par un livrable visible (commit + capture pour le README).

## Semaine 1 — Données et emprises ✅ (2026-12-11)
- [x] Récupérer les contours des retenues depuis OpenStreetMap (relations multipolygones, îles déduites)
- [x] Sélectionner 10 barrages (`configs/settings.yaml`), vérifier les emprises (carte `docs/figures/dams_map.html`)
- [x] Requête STAC Sentinel-2 L2A, mosaïque des tuiles d'une même date, choix de la date la plus dégagée via SCL
- [x] Correction du décalage +1000 des réflectances (baseline ≥ 04.00, depuis 2022)
- [x] Notebook d'exploration : RGB, SCL, NDWI, MNDWI, histogramme et seuil d'Otsu sur Al Massira
- [x] Baseline MNDWI + Otsu et série printanière 2017–2026 d'Al Massira (avance sur la semaine 2)
- [x] Tests unitaires (indices, seuillage, reconstruction des contours OSM)
- **Livrable** : `docs/figures/al_massira_2018_vs_2024.png`, `al_massira_2024_vs_2026.png`, `al_massira_spring_water.png`

Constats à reprendre :
- L'emprise OSM + 1 km coupe les bras amont quand la retenue est pleine (2026) → élargir l'AOI
  ou la dériver de l'étendue maximale JRC Global Surface Water.
- Une seule scène par printemps : la série mensuelle (semaine 2) lissera les variations de date (avril vs juin).

## Semaine 2 — Prétraitement et baseline
- [ ] Masque nuages/ombres via SCL, composites mensuels (médiane)
- [ ] Baseline : MNDWI + seuil Otsu → masque d'eau → surface en km²
- [ ] Série temporelle 2017 → aujourd'hui pour 1 barrage, puis les 10 (Dask)
- [ ] Stockage Parquet partitionné (`barrage / année`)
- **Livrable** : courbe de surface en eau des 10 barrages

## Semaine 3 — Deep learning
- [ ] Construire le jeu d'entraînement : tuiles 256×256, labels JRC GSW + corrections
- [ ] U-Net (encodeur ResNet34 pré-entraîné), augmentations, split par barrage (pas de fuite)
- [ ] Suivi MLflow, comparaison U-Net vs Otsu (IoU, F1, robustesse aux nuages fins / turbidité)
- **Livrable** : tableau de métriques + exemples d'erreurs commentés

## Semaine 4 — Validation et pipeline
- [ ] Récupérer les taux de remplissage officiels, corrélation surface ↔ remplissage
- [ ] DAG Airflow mensuel (ingestion → prétraitement → inférence → chargement PostGIS)
- [ ] Docker Compose (Airflow, PostGIS, API)
- **Livrable** : pipeline qui tourne de bout en bout sur un nouveau mois

## Semaine 5 — Exposition et finition
- [ ] API FastAPI : `/dams`, `/dams/{id}/timeseries`, `/dams/{id}/mask?date=`
- [ ] Dashboard Streamlit : carte, courbes, curseur avant/après, classement des barrages
- [ ] Tests, README avec GIF de démo, ligne de CV, post LinkedIn
- **Livrable** : démo publique + dépôt GitHub propre

## Bonus (si le temps le permet)
- Sentinel-1 radar (voit à travers les nuages) pour combler les mois nuageux
- Prévision de la surface à 3 mois (séries temporelles + précipitations ERA5)
- Estimation du volume via la relation surface–volume d'un barrage
