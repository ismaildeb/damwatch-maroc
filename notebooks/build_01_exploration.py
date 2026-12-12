"""Génère notebooks/01_exploration_al_massira.ipynb (à exécuter ensuite avec nbconvert)."""
from pathlib import Path

import nbformat as nbf

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# 01 — Exploration : barrage Al Massira (Sentinel-2 L2A)\n\n"
       "Objectifs : vérifier l'emprise OSM de la retenue, trouver une scène sans nuage, "
       "comparer les bandes et indices spectraux (RGB, NDWI, MNDWI, SCL) et justifier le choix "
       "**MNDWI + seuil d'Otsu** comme baseline de détection de l'eau."),
    code("import geopandas as gpd\nimport matplotlib.pyplot as plt\nimport numpy as np\n\n"
         "from damwatch.config import ROOT\n"
         "from damwatch.ingestion.sentinel2 import aoi_mask, clearest_day, dam_aoi, load_day\n"
         "from damwatch.processing.water import mndwi, ndwi, valid_pixels, water_area_km2, water_mask\n"
         "from damwatch.reports.before_after import rgb\n\n"
         "%matplotlib inline"),
    md("## 1. Les 10 retenues suivies (contours OpenStreetMap)"),
    code("dams = gpd.read_file(ROOT / 'data/raw/dams.geojson')\n"
         "dams[['dam_id', 'name', 'osm_relation', 'osm_area_km2']].round(1)"),
    md("## 2. Choix d'une scène : la plus dégagée **sur la retenue** (et non sur la tuile entière)\n\n"
       "La couverture nuageuse `eo:cloud_cover` porte sur une tuile de 110 × 110 km. On vérifie donc la part de "
       "pixels valides dans l'AOI grâce à la bande de classification SCL."),
    code("aoi = dam_aoi(dams, 'al_massira', buffer_m=1000)\n"
         "day, items, frac = clearest_day(aoi, '2018-04-01', '2018-06-30')\n"
         "print(day, [i.id for i in items], f'pixels valides : {frac:.1%}')\n"
         "ds = load_day(items, aoi, resolution=10)\n"
         "inside = aoi_mask(ds, aoi)\nds"),
    md("## 3. Bandes et indices"),
    code("fig, ax = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)\n"
         "ax[0, 0].imshow(rgb(ds)); ax[0, 0].set_title('Couleurs naturelles (B04, B03, B02)')\n"
         "im = ax[0, 1].imshow(ds['SCL'], cmap='tab20', interpolation='nearest'); ax[0, 1].set_title('SCL (classification de scène)')\n"
         "fig.colorbar(im, ax=ax[0, 1], shrink=0.7)\n"
         "for a, (name, idx) in zip(ax[1], [('NDWI', ndwi(ds)), ('MNDWI', mndwi(ds))]):\n"
         "    im = a.imshow(idx, cmap='RdBu', vmin=-0.8, vmax=0.8); a.set_title(name); fig.colorbar(im, ax=a, shrink=0.7)\n"
         "for a in ax.flat: a.set_axis_off()"),
    md("## 4. Seuil d'Otsu sur le MNDWI\n\n"
       "La distribution du MNDWI dans l'AOI est bimodale (eau / terre) : Otsu place le seuil dans la vallée "
       "entre les deux modes, ce qui s'adapte à la turbidité et à l'éclairage de chaque scène, "
       "contrairement à un seuil fixe à 0."),
    code("valid = valid_pixels(ds) & inside\nindex = mndwi(ds)\n"
         "mask, thr = water_mask(index, valid, method='otsu')\nmask0, _ = water_mask(index, valid, method='fixed')\n"
         "vals = index.where(valid).values.ravel(); vals = vals[np.isfinite(vals)]\n"
         "fig, ax = plt.subplots(1, 2, figsize=(15, 5), constrained_layout=True)\n"
         "ax[0].hist(vals, bins=200, color='grey'); ax[0].axvline(thr, color='red', label=f'Otsu = {thr:.3f}')\n"
         "ax[0].axvline(0, color='blue', ls='--', label='seuil fixe = 0'); ax[0].legend(); ax[0].set_title('Histogramme du MNDWI (AOI)')\n"
         "ax[1].imshow(rgb(ds)); ax[1].imshow(np.where(mask, 1, np.nan), cmap='cool', alpha=0.5, interpolation='nearest')\n"
         "ax[1].set_title('Masque d\\'eau (Otsu) superposé'); ax[1].set_axis_off()\n"
         "print(f'Surface en eau — Otsu : {water_area_km2(mask, 10):.2f} km² | seuil 0 : {water_area_km2(mask0, 10):.2f} km²')"),
    md("## 5. Constats et suite\n\n"
       "- L'emprise OSM + 1 km couvre la retenue ; à surveiller : les bras amont lorsque le barrage est plein (2026).\n"
       "- La retenue chevauche deux tuiles MGRS (29SPR, 29SPS) : il faut mosaïquer par date (`groupby='solar_day'`).\n"
       "- Depuis la baseline 04.00 (2022), les réflectances L2A portent un décalage de +1000, corrigé au chargement.\n"
       "- Limites de la baseline : eau très turbide, vase humide, ombres de relief → motivation du U-Net (semaine 3).\n"
       "- Série annuelle et comparaisons : `python -m damwatch.reports.before_after` (figures dans `docs/figures/`)."),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "damwatch", "display_name": "DamWatch (.venv)"}})
out = Path(__file__).with_name("01_exploration_al_massira.ipynb")
nbf.write(nb, out)
print(out)
