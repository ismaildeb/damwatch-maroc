"""Dashboard DamWatch Maroc.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import folium
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from damwatch.api import data

st.set_page_config(page_title="DamWatch Maroc", page_icon="💧", layout="wide")

BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # séquentiel bleu


def seq_color(pct: float | None) -> str:
    if pct is None or pd.isna(pct):
        return "#c2c2c2"
    return SEQ[min(int(pct / 100 * len(SEQ)), len(SEQ) - 1)]


def axis_style(fig: go.Figure, ytitle: str) -> go.Figure:
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(family="system-ui, Segoe UI, sans-serif", color=INK2), hovermode="x unified",
                      showlegend=False, height=380)
    fig.update_xaxes(showgrid=False, linecolor="#c2c2c2")
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False, rangemode="tozero")
    return fig


dams = data.dams()
names = dict(zip(dams["dam_id"], dams["name"]))
series_all = data.series()

st.title("DamWatch Maroc")
st.caption("Surface en eau des grands barrages marocains, mesurée chaque mois par Sentinel-2 depuis 2017 "
           "(bande SWIR + seuil d'Otsu, 20 m ; méthode validée contre les réserves officielles). Données : Copernicus / ESA via Microsoft Planetary Computer.")

# ------------------------------------------------------------------ filtres (une seule ligne)
c1, c2 = st.columns([2, 1])
dam_id = c1.selectbox("Barrage", list(names), format_func=names.get)
show_all = c2.toggle("Afficher les mois peu fiables", value=False,
                     help="Mois trop nuageux (< 85 % de la retenue observée) ou incohérents avec leurs voisins.")

s = data.series(dam_id)
ok = s[s["usable"]]
info = dams.set_index("dam_id").loc[dam_id]

# ------------------------------------------------------------------ chiffres clés
if ok.empty:
    st.warning("Pas encore de mesure fiable pour ce barrage (calcul en cours).")
else:
    last = ok.iloc[-1]
    prev = ok[ok["month"] == f"{int(last['month'][:4]) - 1}{last['month'][4:]}"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(f"Surface en eau ({last['month']})", f"{last['water_km2']:.1f} km²",
              None if prev.empty else f"{last['water_km2'] - prev['water_km2'].iloc[0]:+.1f} km² sur un an")
    k2.metric("Part de l'étendue maximale", f"{last['pct_of_max']:.0f} %",
              help=f"Étendue maximale historique (JRC, 1984-2021) : {info['jrc_max_km2']:.1f} km²")
    lo = ok.loc[ok["water_km2"].idxmin()]
    k3.metric("Minimum depuis 2017", f"{lo['water_km2']:.1f} km²", lo["month"], delta_color="off")
    k4.metric("Mois mesurés", f"{len(ok)} / {len(s)}", help="mois exploitables / mois traités")

# ------------------------------------------------------------------ série temporelle
st.subheader(f"{names[dam_id]} — surface en eau mensuelle")
fig = go.Figure()
fig.add_hline(y=info["jrc_max_km2"], line=dict(color="#c2c2c2", width=1, dash="dot"),
              annotation_text="étendue maximale historique", annotation_font_color=INK2)
fig.add_scatter(x=pd.to_datetime(ok["month"]), y=ok["water_km2"], mode="lines+markers", line=dict(color=BLUE, width=2),
                marker=dict(size=6, color=BLUE), name="surface",
                hovertemplate="%{x|%b %Y} : %{y:.1f} km²<extra></extra>")
if show_all:
    bad = s[~s["usable"]]
    fig.add_scatter(x=pd.to_datetime(bad["month"]), y=bad["water_km2"], mode="markers", name="peu fiable",
                    marker=dict(size=8, color="white", line=dict(color=INK2, width=1.5)),
                    hovertemplate="%{x|%b %Y} : %{y:.1f} km² (peu fiable)<extra></extra>")
st.plotly_chart(axis_style(fig, "km²"), width="stretch")

# ------------------------------------------------------------------ avant / après
st.subheader("Avant / après")
months = data.mask_months(dam_id)
usable_months = [m for m in months if m in set(ok["month"])]
if len(usable_months) >= 2:
    lo_m = ok.loc[ok["water_km2"].idxmin(), "month"]
    hi_m = ok.loc[ok["water_km2"].idxmax(), "month"]
    b1, b2 = st.columns(2)
    before = b1.selectbox("Mois de référence", usable_months, index=usable_months.index(min(hi_m, lo_m)))
    after = b2.selectbox("Mois comparé", usable_months, index=usable_months.index(max(hi_m, lo_m)))
    png, stats = data.change_png(dam_id, before, after)
    i1, i2 = st.columns([3, 1])
    i1.image(png, caption=f"{before} → {after} : rouge = eau disparue, vert = eau apparue, bleu = eau stable",
             width="stretch")
    i2.metric("Eau disparue", f"{stats['lost_km2']:.1f} km²")
    i2.metric("Eau apparue", f"{stats['gained_km2']:.1f} km²")
    i2.metric("Eau stable", f"{stats['stable_km2']:.1f} km²")
else:
    st.info("Pas assez de masques fiables pour une comparaison.")

# ------------------------------------------------------------------ carte et classement
st.subheader("Les 10 retenues")
m1, m2 = st.columns([1, 1])
fmap = folium.Map(location=[32.3, -6.5], zoom_start=6, tiles="OpenStreetMap")
latest = {d: data.latest(d) for d in names}
for r in dams.itertuples():
    last = latest[r.dam_id]
    pct = last["pct_of_max"] if last else None
    folium.CircleMarker(
        [r.lat, r.lon], radius=6 + r.jrc_max_km2 ** 0.5, weight=2, color="white", fill=True,
        fill_color=seq_color(pct), fill_opacity=0.95,
        tooltip=f"{r.name} : " + (f"{last['water_km2']:.1f} km² ({pct:.0f} % du max, {last['month']})"
                                  if last else "pas encore mesuré"),
    ).add_to(fmap)
with m1:
    st_folium(fmap, height=420, use_container_width=True, returned_objects=[])
rank = pd.DataFrame([{"Barrage": names[d], "Mois": v["month"], "Surface (km²)": round(v["water_km2"], 1),
                      "% du max": round(v["pct_of_max"])} for d, v in latest.items() if v])
m2.dataframe(rank.sort_values("% du max"), hide_index=True, width="stretch",
             column_config={"% du max": st.column_config.ProgressColumn("% du max", min_value=0, max_value=100,
                                                                         format="%d %%"),
                            "Surface (km²)": st.column_config.NumberColumn("km²", format="%.1f")})
m2.caption("Couleur des cercles : part de l'étendue maximale (bleu clair = presque vide, bleu foncé = pleine). "
           "Taille : étendue maximale.")

# ------------------------------------------------------------------ total national
nat = data.national()
st.subheader("Surface totale des 10 retenues")
if nat.empty:
    st.info("Disponible quand les 10 barrages auront une série complète (calcul en cours).")
else:
    fig = go.Figure(go.Scatter(x=pd.to_datetime(nat["month"]), y=nat["water_km2"], mode="lines+markers",
                               line=dict(color=BLUE, width=2), marker=dict(size=5, color=BLUE),
                               hovertemplate="%{x|%b %Y} : %{y:.0f} km²<extra></extra>"))
    st.plotly_chart(axis_style(fig, "km²"), width="stretch")
    st.caption("Uniquement les mois où les 10 retenues sont observées de façon fiable.")

with st.expander("Tableau des données"):
    st.dataframe(s if show_all else ok, hide_index=True, width="stretch")
