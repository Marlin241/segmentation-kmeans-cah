"""Segmentation par Kmeans et CAH : application de déploiement des 4 modèles."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Segmentation Kmeans / CAH", page_icon="🧩", layout="wide")

DOSSIER = Path(__file__).parent / "modeles"
JEUX = {"telecom": "📞 Clients télécom", "graines": "🌾 Graines de blé",
        "mall": "🛍️ Mall Customers", "wholesale": "📦 Wholesale Customers"}


@st.cache_data
def charger(nom):
    return json.loads((DOSSIER / f"{nom}.json").read_text(encoding="utf-8"))


def transformer(m, valeurs):
    """Même préparation que dans le notebook avant l'entraînement."""
    v = np.array(valeurs, dtype=float).reshape(1, -1)
    t = m["transformation"]
    if t["type"] == "normalize":
        n = np.linalg.norm(v)
        return v / n if n > 0 else v
    if t["type"] == "standard":
        return (v - np.array(t["moyenne"])) / np.array(t["ecart_type"])
    if t["type"] == "log_standard":
        return (np.log1p(v) - np.array(t["moyenne"])) / np.array(t["ecart_type"])
    return v


def predire_classe(m, valeurs):
    """Classe du centroïde le plus proche."""
    x = transformer(m, valeurs)
    d = np.linalg.norm(np.array(m["centroides"]) - x, axis=1)
    return m["classes"][int(d.argmin())], x


def coord_vue(m, valeurs, x):
    vue = m["vue"]
    if vue["type"] == "acp":
        p = (x - np.array(vue["moyenne"])) @ np.array(vue["composantes"]).T
        return float(p[0, 0]), float(p[0, 1])
    cols = m["variables"]
    return float(valeurs[cols.index(vue["x"])]), float(valeurs[cols.index(vue["y"])])


def nuage(m, point=None):
    pts = m["points"]
    noms = m["noms_classes"]
    df = pd.DataFrame({"x": pts["x"], "y": pts["y"],
                       "Classe": [f"{c} - {noms[str(c)]}" for c in pts["classe"]]})
    fig = px.scatter(df, x="x", y="y", color="Classe", opacity=0.75,
                     labels={"x": m["vue"]["x"], "y": m["vue"]["y"]},
                     color_discrete_sequence=px.colors.qualitative.Set2)
    if point is not None:
        fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name="Nouvel individu",
                                 marker=dict(symbol="star", size=22, color="crimson",
                                             line=dict(width=1.5, color="black"))))
    fig.update_layout(height=480, legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
    return fig


st.title("🧩 Segmentation par Kmeans et CAH")
st.caption("Pour chaque jeu de données, le modèle déployé est celui qui a la meilleure silhouette. "
           "Un nouvel individu est affecté à la classe du centroïde le plus proche.")

onglets = st.tabs(list(JEUX.values()))
for (nom, libelle), onglet in zip(JEUX.items(), onglets):
    m = charger(nom)
    with onglet:
        st.markdown(f"**{m['titre']}** : {m['description']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Modèle déployé", m["modele_deploye"])
        c2.metric("Silhouette Kmeans", f"{m['silhouettes']['Kmeans']:.3f}")
        c3.metric("Silhouette CAH", f"{m['silhouettes']['CAH']:.3f}")

        gauche, droite = st.columns([1, 1.3], gap="large")
        with gauche:
            st.subheader("Prédire la classe")
            choix = st.selectbox("Remplir avec", ["Valeurs médianes", "Exemple 1", "Exemple 2", "Exemple 3"],
                                 key=f"ex_{nom}")
            base = m["medianes"] if choix == "Valeurs médianes" else m["exemples"][int(choix[-1]) - 1]
            with st.form(f"form_{nom}"):
                cols = st.columns(2)
                valeurs = [cols[i % 2].number_input(var, value=float(base[i]), format="%.4g",
                                                    key=f"{nom}_{i}_{choix}")
                           for i, var in enumerate(m["variables"])]
                ok = st.form_submit_button("Prédire la classe", type="primary", width="stretch")
            point = None
            if ok:
                classe, x = predire_classe(m, valeurs)
                point = coord_vue(m, valeurs, x)
                st.success(f"Classe {classe} : **{m['noms_classes'][str(classe)]}**")
        with droite:
            titre_vue = ("ACP à 2 composantes" + f" ({m['vue']['variance']} % de variance)"
                         if m["vue"]["type"] == "acp" else "Revenu annuel et score de dépenses")
            st.subheader(f"Les classes du modèle {m['modele_deploye']}")
            st.caption(titre_vue)
            st.plotly_chart(nuage(m, point), width="stretch", key=f"nuage_{nom}")

        with st.expander("Effectifs et profil moyen de chaque classe"):
            eff = pd.DataFrame({"Classe": [f"{k} - {m['noms_classes'][k]}" for k in m["effectifs"]],
                                "Effectif": list(m["effectifs"].values())})
            st.plotly_chart(px.bar(eff, x="Classe", y="Effectif", color="Classe", text_auto=True,
                                   color_discrete_sequence=px.colors.qualitative.Set2)
                            .update_layout(showlegend=False, height=330),
                            width="stretch", key=f"bar_{nom}")
            p = m["profil"]
            st.dataframe(pd.DataFrame(p["valeurs"], index=p["index"], columns=p["colonnes"])
                         .rename_axis("Classe"), width="stretch")
