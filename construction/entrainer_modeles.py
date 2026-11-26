"""Entraîne les modèles des 4 notebooks (mêmes méthodes, mêmes paramètres) et enregistre,
pour chaque jeu de données, le modèle à la meilleure silhouette dans modeles/<nom>.json.

Lancer depuis la racine du dépôt :  python construction/entrainer_modeles.py
"""
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score


def exporter(nom, titre, df, x, transfo, kmeans, cah, noms, unite, vue, description):
    p_km = kmeans.fit_predict(x)
    p_cah = cah.fit_predict(x)
    sil_km = float(silhouette_score(x, p_km))
    sil_cah = float(silhouette_score(x, p_cah))
    if sil_km >= sil_cah:
        modele, partition = "Kmeans", p_km
    else:
        modele, partition = "CAH", p_cah
    classes = np.unique(partition)
    # Centroïde de chaque classe (dans l'espace transformé) : on affecte un nouvel individu
    # à la classe du centroïde le plus proche
    centroides = np.array([x[partition == c].mean(axis=0) for c in classes])

    if vue is None:                      # ACP à 2 composantes, comme dans les notebooks
        pca = PCA(n_components=2).fit(x)
        coords = pca.transform(x)
        vue = {"type": "acp", "x": "PC1", "y": "PC2",
               "moyenne": pca.mean_.tolist(), "composantes": pca.components_.tolist(),
               "variance": round(float(pca.explained_variance_ratio_.sum() * 100), 2)}
    else:                                # deux variables d'origine (Mall Customers)
        coords = df[[vue["x"], vue["y"]]].values
        vue = {"type": "variables", **vue}

    profil = df.groupby(partition).mean().round(2)
    sortie = {
        "titre": titre, "description": description, "unite": unite,
        "variables": list(df.columns), "transformation": transfo,
        "modele_deploye": modele,
        "silhouettes": {"Kmeans": round(sil_km, 4), "CAH": round(sil_cah, 4)},
        "classes": [int(c) for c in classes],
        "noms_classes": {str(k): v for k, v in noms.items()},
        "effectifs": {str(int(c)): int((partition == c).sum()) for c in classes},
        "centroides": centroides.tolist(),
        "profil": {"index": [int(i) for i in profil.index], "colonnes": list(profil.columns),
                   "valeurs": profil.values.tolist()},
        "vue": vue,
        "points": {"x": np.round(coords[:, 0], 5).tolist(), "y": np.round(coords[:, 1], 5).tolist(),
                   "classe": [int(c) for c in partition]},
        "exemples": df.sample(3, random_state=1).values.tolist(),
        "medianes": df.median().tolist(),
    }
    json.dump(sortie, open(f"modeles/{nom}.json", "w"), ensure_ascii=False)
    print(f"{nom:10s} Kmeans {sil_km:.4f} | CAH {sil_cah:.4f} -> {modele}, effectifs {sortie['effectifs']}")
    return sortie


# 1. Clients télécom : normalize, Kmeans k=3, CAH 2 classes (average)
df = pd.read_csv("data/Customer_dataset.csv")
exporter("telecom", "Clients télécom", df, normalize(df.values), {"type": "normalize"},
         KMeans(n_clusters=3, init="random", max_iter=500, random_state=0),
         AgglomerativeClustering(n_clusters=2, linkage="average"),
         {0: "non fidèle", 1: "fidèle"}, "client", None,
         "3150 clients d'un opérateur télécom, décrits par 12 variables (appels, SMS, abonnement...).")

# 2. Graines de blé : données brutes, Kmeans k=4, CAH 2 classes (average)
df = pd.read_csv("data/wheat_seeds_dataset.csv")
exporter("graines", "Graines de blé", df, df.values, {"type": "aucune"},
         KMeans(n_clusters=4, init="random", max_iter=500, random_state=0),
         AgglomerativeClustering(n_clusters=2, linkage="average"),
         {0: "petites graines", 1: "grosses graines"}, "graine", None,
         "199 graines de blé décrites par 7 mesures morphologiques.")

# 3. Mall Customers : Age, revenu, score de dépenses, StandardScaler, Kmeans k=5, CAH 5 classes (ward)
df = pd.read_csv("data/Mall_Customers.csv")[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
sc = StandardScaler().fit(df)
exporter("mall", "Clients d'un centre commercial", df, sc.transform(df),
         {"type": "standard", "moyenne": sc.mean_.tolist(), "ecart_type": sc.scale_.tolist()},
         KMeans(n_clusters=5, random_state=42, n_init=10),
         AgglomerativeClustering(n_clusters=5, metric="euclidean", linkage="ward"),
         {0: "revenu faible, dépense peu",
          1: "jeune, revenu moyen, dépense beaucoup",
          2: "revenu élevé, dépense beaucoup",
          3: "revenu élevé, dépense peu",
          4: "plus âgé, revenu et dépenses moyens"}, "client",
         {"x": "Annual Income (k$)", "y": "Spending Score (1-100)"},
         "200 clients d'un centre commercial : âge, revenu annuel et score de dépenses.")

# 4. Wholesale Customers : 6 dépenses, log1p puis StandardScaler, Kmeans k=3, CAH 3 classes (ward)
F = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]
df = pd.read_csv("data/Wholesale_customers_data.csv").drop_duplicates()[F]
xl = np.log1p(df)
sc = StandardScaler().fit(xl)
exporter("wholesale", "Clients d'un grossiste", df, sc.transform(xl),
         {"type": "log_standard", "moyenne": sc.mean_.tolist(), "ecart_type": sc.scale_.tolist()},
         KMeans(n_clusters=3, random_state=42, n_init=10),
         AgglomerativeClustering(n_clusters=3, metric="euclidean", linkage="ward"),
         {0: "épicerie / détaillant (épicerie, lessive, papier)",
          1: "gros acheteur de tous les produits",
          2: "restauration (surtout des produits frais)"}, "client",
         None, "440 clients d'un grossiste, décrits par leurs dépenses annuelles dans 6 catégories.")
