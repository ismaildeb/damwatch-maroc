# DamWatch Maroc — Suivi satellite des barrages marocains

> Mesurer chaque mois, depuis 2017, la surface en eau des principaux barrages du Maroc
> à partir d'images Sentinel-2, et suivre l'impact de la sécheresse — avec un pipeline
> Big Data de bout en bout et un modèle de segmentation deep learning.

![Démo du dashboard](docs/figures/dashboard_demo.gif)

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

## Segmentation de l'eau : U-Net vs seuillage

U-Net (encodeur ResNet18 ImageNet, 8 canaux : 6 bandes Sentinel-2 + MNDWI + NDWI) entraîné sur CPU
sur [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11) (annotations manuelles eau / non-eau),
évalué sur des tuiles jamais vues et sur un pays exclu de l'entraînement (Bolivie) :

| IoU eau | MNDWI + Otsu (baseline) | MNDWI > 0 | **U-Net** |
|---|---|---|---|
| Test (87 tuiles) | 0,571 | 0,659 | **0,835** |
| Bolivie, pays jamais vu (15 tuiles) | 0,499 | 0,551 | **0,814** |

![U-Net vs Otsu](docs/figures/unet_examples.png)

Le seuillage confond l'eau avec les ombres de nuages et les toits sombres ; le U-Net les écarte grâce au
contexte spatial. Limite visible (Inde, 4ᵉ ligne) : de larges ombres de nuages restent parfois prises pour
de l'eau. Détail : [docs/unet_evaluation.md](docs/unet_evaluation.md), suivi des essais dans MLflow.

**Sur les retenues marocaines** (scène printanière la plus dégagée, 3 barrages × 3 années), U-Net et Otsu
s'accordent sur 8 scènes sur 9 (IoU entre masques 0,89 – 0,975, écart de surface < 2 km²) :

![U-Net vs Otsu au Maroc](docs/figures/morocco_unet_vs_otsu.png)

L'exception est instructive : **Mansour Eddahbi, mai 2024** (sécheresse). L'eau, peu profonde et verdâtre,
a un MNDWI faible (0 – 0,2) ; Otsu retrouve la retenue visible en RGB (8,6 km²), le U-Net n'en garde que
2,5 km². Sen1Floods11 contient surtout des eaux de crue turbides : ce type d'eau est hors de sa distribution
d'entraînement. D'où le choix de garder **Otsu borné comme méthode de la série mensuelle**, le U-Net servant
de contrôle croisé — un affinage sur quelques tuiles marocaines annotées est la suite logique.

![Limite du U-Net : Mansour Eddahbi 2024](docs/figures/mansour_eddahbi_2024_unet_limit.png)

## Validation contre les données officielles

Seule série officielle journalière par barrage en open data : les réserves publiées par l'Agence du Bassin
Hydraulique du Tensift (data.gov.ma, ODbL). Sur **Lalla Takerkoust**, la surface mesurée par Sentinel-2 suit
la réserve officielle sur 18 dates sans nuage d'août à novembre 2026 : **r = 0,80 (p < 10⁻⁴), ρ = 0,88**,
y compris les deux épisodes de remplissage.

![Validation surface vs réserve](docs/figures/validation_tensift.png)

Cette validation a aussi révélé une limite du MNDWI : sur une eau très sombre (eutrophisée en été), il ne voit
plus la retenue (r = −0,09), alors qu'un seuillage direct de la bande SWIR reste fiable. Détail et limites
(retenues de gorge) : [docs/VALIDATION.md](docs/VALIDATION.md).

## Résultats : 10 barrages, 119 mois (janvier 2017 → novembre 2026)

![Surface en eau cumulée des 10 retenues](docs/figures/monthly_total.png)

La surface en eau moyenne des 10 retenues passe de **350 km² en 2018 à 205 km² en 2024 (−41 %)**, puis remonte à
**394 km² en 2026** (moyenne janvier – novembre). Point le plus bas : 178 km² en janvier 2024 ; point le plus
haut : 417 km² en mai 2026.

![Remplissage apparent mois par mois](docs/figures/monthly_heatmap.png)

| Retenue (surface moyenne, km²) | 2018 | 2024 | 2026 | 2018 → 2024 |
|---|---|---|---|---|
| Al Massira | 54,9 | 8,3 | 67,2 | −85 % |
| Ahmed El Hansali | 16,0 | 3,5 | 21,0 | −78 % |
| Bin El Ouidane | 25,2 | 8,7 | 31,4 | −65 % |
| Idriss 1er | 47,3 | 24,2 | 48,9 | −49 % |
| Sidi Mohammed Ben Abdellah | 36,8 | 20,0 | 36,6 | −46 % |
| Al Mansour Eddahbi | 22,6 | 14,8 | 24,6 | −35 % |
| Youssef Ben Tachfine | 4,9 | 3,3 | 8,6 | −33 % |
| Al Wahda | 97,4 | 79,2 | 107,1 | −19 % |
| Al Hassan Addakhil | 10,2 | 9,2 | 12,6 | −10 % |
| Oued El Makhazine | 34,9 | 33,7 | 35,8 | −3 % |

La sécheresse n'a pas touché tout le pays de la même façon : les trois retenues du bassin de l'Oum Er-Rbia
(Al Massira, Ahmed El Hansali, Bin El Ouidane) sont les plus atteintes, Oued El Makhazine, au nord-ouest, à peine.

![Série mensuelle par retenue](docs/figures/monthly_small_multiples.png)

**Qualité de la série** : 1 190 mois traités sans échec, 1 178 jugés fiables (≥ 85 % de la retenue observée sans
nuage), 2 valeurs aberrantes écartées. 75 mois, presque tous entre mai et août, ont été corrigés d'un effet de
reflet du soleil sur l'eau qui faussait la bande SWIR ([docs/VALIDATION.md](docs/VALIDATION.md)). La surface
n'est pas un volume : à surface égale, une retenue profonde contient bien plus d'eau. Quelques mois dépassent
100 % de l'étendue maximale JRC, calculée sur 1984-2021.

## Ce que fait le projet

1. **Ingestion** des images Sentinel-2 L2A (10 m, revisite 5 jours) via le catalogue STAC
   de Microsoft Planetary Computer, découpées sur l'emprise de chaque retenue.
2. **Prétraitement** : masque nuages/ombres (bande SCL), composites mensuels, indices spectraux
   (NDWI, MNDWI).
3. **Segmentation de l'eau** : baseline par seuillage MNDWI (Otsu), puis **U-Net** entraîné
   sur les annotations manuelles de Sen1Floods11. Comparaison IoU/F1, suivi MLflow.
4. **Séries temporelles** : surface en eau (km²) par barrage et par mois, 2017 → aujourd'hui,
   détection des ruptures et des anomalies (années sèches).
5. **Validation** : corrélation avec les réserves journalières officielles de l'Agence du Bassin
   Hydraulique du Tensift (data.gov.ma).
6. **Orchestration** : DAG Airflow mensuel, traitement parallèle reprenable (cache par tâche,
   reprise après coupure réseau), stockage Parquet partitionné + PostGIS.
7. **Exposition** : API FastAPI + dashboard (carte interactive, courbes, comparaison avant/après).

## Architecture

```
 STAC Planetary Computer ──► Ingestion (odc-stac, lecture COG à distance, grille UTM par barrage)
                                                               │
                                     masque nuages SCL, composites mensuels, MNDWI
                                                               ▼
                                              data/interim (masques GeoTIFF + cache JSON)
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
| Traitement de données | pool de threads (I/O réseau), pandas / PyArrow, Parquet partitionné |
| Deep learning | PyTorch, segmentation-models-pytorch (U-Net), MLflow |
| Data engineering | Airflow, PostgreSQL + PostGIS, Docker Compose |
| Exposition | FastAPI, Streamlit, Folium / Plotly |
| Qualité | pytest, tests de données |

## Structure

```
DamWatch-Maroc/
├── configs/          paramètres (barrages ciblés, dates, chemins)
├── dags/             DAG Airflow mensuel
├── dashboard/        application Streamlit
├── docker/           image Airflow, dépendances d'exécution, init PostGIS
├── data/             raw / interim / processed (non versionnés)
├── docs/             plan de travail, validation, figures
├── notebooks/        exploration
├── src/damwatch/
│   ├── ingestion/    OSM, emprises (JRC), STAC Sentinel-2
│   ├── processing/   indices, masques d'eau, surfaces
│   ├── pipeline/     série mensuelle parallèle et reprenable, superviseur
│   ├── models/       Sen1Floods11, U-Net, entraînement (MLflow), évaluation
│   ├── validation/   réserves officielles ABH Tensift, surface vs réserve
│   ├── storage/      chargement PostGIS
│   ├── reports/      figures de la série
│   └── api/          FastAPI
├── Dockerfile, docker-compose.yml
└── tests/
```

## Démarrage

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -e .
.\.venv\Scripts\Activate.ps1

python -m damwatch.ingestion.osm                      # contours des 10 retenues -> data/raw/dams.geojson
python -m damwatch.ingestion.aoi                      # emprises élargies (étendue max JRC) -> data/raw/dams_aoi.geojson
python -m damwatch.pipeline.supervise --workers 2     # série mensuelle 2017 → aujourd'hui (reprenable)
python -m damwatch.models.sen1floods11                # jeu annoté (~1 Go)
python -m damwatch.models.train --epochs 30           # U-Net sur CPU (~8 min / époque)
python -m damwatch.models.evaluate                    # U-Net vs Otsu -> docs/unet_evaluation.md
python -m damwatch.validation.surface_vs_reserve      # validation vs réserves officielles (ABH Tensift)
python -m pytest

uvicorn damwatch.api.main:app                         # API : http://127.0.0.1:8000/docs
streamlit run dashboard/app.py                        # dashboard
```

### Avec Docker (Airflow + PostGIS + API + dashboard)

```powershell
docker compose up -d --build
docker compose logs airflow | Select-String password   # mot de passe de l'utilisateur admin d'Airflow
```

| Service | Adresse |
|---|---|
| Airflow (DAG `damwatch_monthly`, le 5 de chaque mois) | http://localhost:8080 |
| API | http://localhost:8010/docs |
| Dashboard | http://localhost:8510 |
| PostGIS (`dams`, `water_monthly`, vue `v_latest`) | `localhost:5433`, base `damwatch` |

Ports modifiables dans un fichier `.env` (voir `.env.example`) s'ils sont déjà pris.

Le DAG : `months → check_stac → water_<barrage> ×10 → aggregate → load_postgis → report`. Chaque run
recalcule les 3 derniers mois (un mois trop nuageux est retenté le mois suivant) ; un backfill se lance depuis
l'interface avec `{"start": "2017-01", "end": "2026-11"}`. Le code métier tourne dans un environnement Python
séparé de celui d'Airflow (`@task.external_python`), donc sans conflit de versions.

### API

| Route | Contenu |
|---|---|
| `GET /dams` | les 10 retenues, dernière surface mesurée et part de l'étendue maximale |
| `GET /dams/{id}` | fiche : min / max depuis 2017, dernier mois, nombre de masques |
| `GET /dams/{id}/timeseries?start=&end=&reliable_only=` | série mensuelle (km², % du max, couverture) |
| `GET /dams/{id}/mask?month=AAAA-MM&format=png\|tif` | masque d'eau du mois (PNG coloré ou GeoTIFF géoréférencé) |
| `GET /dams/{id}/change?before=&after=` | carte de changement (eau perdue / gagnée / stable), surfaces dans les en-têtes |
| `GET /national` | surface totale des 10 retenues (mois où toutes sont mesurées) |

### Dashboard

Chiffres clés, série mensuelle, comparaison avant / après sur deux mois au choix, carte des retenues colorée
selon leur remplissage, classement et tableau des données.

Python 3.11 recommandé. Airflow et PostGIS tournent dans Docker (voir ci-dessus).
Derrière un proxy ou un antivirus qui inspecte le TLS, ajouter `--system-certs` aux commandes `uv` ;
le code exporte automatiquement les certificats Windows pour GDAL (`damwatch.config.use_system_certificates`).

Accès aux images : catalogue STAC public de Microsoft Planetary Computer, sans compte ni clé.

## Plan de travail

Voir [docs/PLAN.md](docs/PLAN.md).

## Sources de données

- Sentinel-2 L2A — Copernicus / ESA, servi par Microsoft Planetary Computer (accès libre)
- JRC Global Surface Water — Pekel et al., 2016
- Emprises des retenues — © contributeurs OpenStreetMap (ODbL)
- Réserves journalières des barrages du Tensift — ABH Tensift, data.gov.ma (ODbL)
