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

## Semaine 2 — Prétraitement et baseline (terminée)
- [x] Emprises élargies : étendue maximale JRC Global Surface Water connectée à la retenue OSM, + 300 m
      (`damwatch.ingestion.aoi`) — corrige la coupure des bras amont
- [x] Masque nuages/ombres via SCL, composites mensuels (médiane du MNDWI), chargement adaptatif des dates
      jusqu'à 97 % de l'AOI observée
- [x] Baseline : MNDWI + seuil d'Otsu borné [-0,15 ; 0,15] → masque d'eau (GeoTIFF) → surface en km²
- [x] Grille fixe par barrage dans sa zone UTM native (29N ou 30N) : lecture 4× plus rapide côté zone 30
- [x] Reprise sur incident : cache JSON par tâche, attente pendant les coupures réseau, 2ᵉ passe sur les échecs
- [x] Contrôle de cohérence temporelle (mois isolé à ×2 / ÷2 de ses voisins → `outlier`)
- [x] Série 2017 → 2026 des 10 barrages : 1 190 / 1 190 mois, 0 échec (2026-12-23)
- [x] Stockage Parquet partitionné (`barrage / année`) + CSV
- **Livrable** : courbe de surface en eau des 10 barrages

Choix d'implémentation : le travail est limité par le réseau (lectures COG à distance), pas par le CPU.
Un pool de 2 threads est mesuré comme optimal ; Dask n'apporterait rien sur une seule machine.

## Semaine 3 — Deep learning (en cours)
- [x] Jeu d'entraînement : Sen1Floods11 (annotations manuelles eau / non-eau, 446 tuiles 512×512 dans
      le monde entier) plutôt que des labels JRC (30 m, trop grossiers pour servir de vérité terrain à 20 m)
- [x] U-Net (encodeur ResNet18 ImageNet, 8 canaux : 6 bandes + MNDWI + NDWI), BCE + Dice masqué,
      recadrages 256×256 + rotations/symétries ; splits officiels (test + Bolivie hors entraînement)
- [x] Suivi MLflow (SQLite)
- [x] Entraînement CPU (~8 min / époque), arrêt manuel à l'époque 17, meilleure époque 11 (IoU valid 0,816)
- [x] Évaluation : IoU test 0,835 (Otsu 0,571), Bolivie 0,814 (Otsu 0,499) — `docs/unet_evaluation.md`
- [x] Application aux barrages marocains : accord avec Otsu sur 8 scènes / 9 ; échec documenté sur l'eau
      eutrophe de Mansour Eddahbi 2024 → Otsu reste la méthode de la série, U-Net en contrôle croisé
- [ ] (option) Affiner le U-Net sur quelques tuiles marocaines annotées
- **Livrable** : tableau de métriques + exemples d'erreurs commentés

## Semaine 4 — Validation et pipeline (en cours)
- [x] Réserves officielles journalières ABH Tensift (data.gov.ma) : téléchargement + lecture robuste
      (`damwatch.validation.tensift`)
- [x] Corrélation surface ↔ réserve par date : Lalla Takerkoust r = 0,80 avec le SWIR (MNDWI : −0,09) ;
      Yacoub El Mansour non concluant (gorge, 4 dates) — `docs/VALIDATION.md`
- [x] Surface SWIR ajoutée au pipeline mensuel (méthode principale, v2) + correction des tuiles en double
      (retraitement ESA 03.00 / 04.00) ; série complète recalculée
- [x] Correction de l'eau éclaircie par le soleil ou la brume (v3) : 75 mois corrigés, 14 → 2 valeurs aberrantes
- [x] DAG Airflow mensuel (`damwatch_monthly`, 15 tâches) : testé de bout en bout dans Docker sur 2026-11
- [x] Docker Compose (Airflow, PostGIS, API, dashboard) : les 4 services tournent, chargement PostGIS vérifié
- **Livrable** : pipeline qui tourne de bout en bout sur un nouveau mois

## Semaine 5 — Exposition et finition (en avance)
- [x] API FastAPI : `/dams`, `/dams/{id}`, `/timeseries`, `/mask` (PNG / GeoTIFF), `/change`, `/national` + tests
- [x] Dashboard Streamlit : chiffres clés, courbe, avant/après, carte, classement, tableau
- [x] Tests, README avec GIF de démo, ligne de CV
- [ ] Publication GitHub, post LinkedIn
- **Livrable** : démo publique + dépôt GitHub propre

## Bonus (si le temps le permet)
- Sentinel-1 radar (voit à travers les nuages) pour combler les mois nuageux
- Prévision de la surface à 3 mois (séries temporelles + précipitations ERA5)
- Estimation du volume via la relation surface–volume d'un barrage
