# DamWatch Maroc — Suivi satellite des barrages marocains

> Mesurer chaque mois, depuis 2017, la surface en eau des principaux barrages du Maroc
> à partir d'images Sentinel-2, et suivre l'impact de la sécheresse — avec un pipeline
> Big Data de bout en bout et un modèle de segmentation deep learning.

## Problème

Le Maroc traverse une sécheresse structurelle : le taux de remplissage des barrages est
devenu un indicateur national. Les chiffres officiels sont publiés barrage par barrage,
mais sans vue historique homogène ni localisation spatiale du recul de l'eau.
DamWatch reconstruit cette information **indépendamment, depuis l'espace**.

## Premiers résultats — barrage Al Massira

![Al Massira 2018 vs 2024](docs/figures/al_massira_2018_vs_2024.png)

Entre mai 2018 et juin 2024, la surface en eau d'Al Massira (2ᵉ retenue du pays) passe de **52,5 km² à 5,8 km²
(−89 %)**, avant de remonter à **73 km² en juin 2026** après le retour des pluies.

![Surface printanière Al Massira 2017-2026](docs/figures/al_massira_spring_water.png)

![Al Massira 2024 vs 2026](docs/figures/al_massira_2024_vs_2026.png)

*Méthode actuelle (baseline) : scène la plus dégagée d'avril à juin, choisie via la bande SCL sur la retenue,
MNDWI + seuil d'Otsu, 10–20 m. Exploration détaillée : [notebooks/01_exploration_al_massira.ipynb](notebooks/01_exploration_al_massira.ipynb).*

## Ce que fait le projet

1. **Ingestion** des images Sentinel-2 L2A (10 m, revisite 5 jours) via le catalogue STAC
   de Microsoft Planetary Computer, découpées sur l'emprise de chaque retenue.
2. **Prétraitement** : masque nuages/ombres (bande SCL), composites mensuels, indices spectraux
   (NDWI, MNDWI).
3. **Segmentation de l'eau** : baseline par seuillage MNDWI (Otsu), puis **U-Net** entraîné
   sur des labels issus de JRC Global Surface Water + corrections manuelles. Comparaison IoU/F1.
4. **Séries temporelles** : surface en eau (km²) par barrage et par mois, 2017 → aujourd'hui,
   détection des ruptures et des anomalies (années sèches).
5. **Validation** : corrélation avec les taux de remplissage officiels publiés par le
   Ministère de l'Équipement et de l'Eau.
6. **Orchestration** : DAG Airflow mensuel, traitement distribué (Dask / Spark), stockage
   Parquet partitionné + PostGIS.
7. **Exposition** : API FastAPI + dashboard (carte interactive, courbes, comparaison avant/après).

## Architecture

```
 STAC Planetary Computer ──► Ingestion (odc-stac, Dask) ──► data/raw  (COG par barrage/date)
                                                               │
                                     masque nuages, composites, indices
                                                               ▼
                                                        data/interim (Zarr)
                                                               │
                        MNDWI+Otsu (baseline)  |  U-Net (PyTorch, MLflow)
                                                               ▼
                         masques d'eau ──► surfaces km² ──► data/processed (Parquet) ──► PostGIS
                                                               │
                                   Airflow (DAG mensuel)       ▼
                                                FastAPI  ◄──►  Dashboard Streamlit
```

## Stack

| Domaine | Outils |
|---|---|
| Données géospatiales | Sentinel-2 L2A, JRC GSW, OpenStreetMap, pystac-client, odc-stac, rioxarray, geopandas |
| Calcul distribué | Dask, PySpark (agrégations), Parquet / Zarr |
| Deep learning | PyTorch, segmentation-models-pytorch (U-Net), MLflow |
| Data engineering | Airflow, PostgreSQL + PostGIS, Docker Compose |
| Exposition | FastAPI, Streamlit, Folium / Plotly |
| Qualité | pytest, tests de données |

## Structure

```
DamWatch-Maroc/
├── configs/          paramètres (barrages ciblés, dates, chemins)
├── dags/             DAGs Airflow
├── dashboard/        application Streamlit
├── data/             raw / interim / processed (non versionnés)
├── docs/             plan de travail, notes, figures
├── notebooks/        exploration
├── src/damwatch/
│   ├── ingestion/    OSM (emprises des retenues), STAC Sentinel-2
│   ├── processing/   nuages, composites, indices, surfaces
│   ├── models/       baseline Otsu, U-Net, évaluation
│   └── api/          FastAPI
└── tests/
```

## Démarrage

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e .
.\.venv\Scripts\Activate.ps1

python -m damwatch.ingestion.osm                      # contours des 10 retenues -> data/raw/dams.geojson
python -m damwatch.reports.before_after --dam al_massira --before 2018 --after 2024
python -m pytest
```

Python 3.11 recommandé (compatibilité PySpark / Airflow). Airflow et PostGIS tourneront dans Docker.
Derrière un proxy ou un antivirus qui inspecte le TLS, ajouter `--system-certs` aux commandes `uv` ;
le code exporte automatiquement les certificats Windows pour GDAL (`damwatch.config.use_system_certificates`).

Accès aux images : catalogue STAC public de Microsoft Planetary Computer, sans compte ni clé.

## Plan de travail

Voir [docs/PLAN.md](docs/PLAN.md).

## Sources de données

- Sentinel-2 L2A — Copernicus / ESA, servi par Microsoft Planetary Computer (accès libre)
- JRC Global Surface Water — Pekel et al., 2016
- Emprises des retenues — © contributeurs OpenStreetMap (ODbL)
- Taux de remplissage — Ministère de l'Équipement et de l'Eau (publication quotidienne)
