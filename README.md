# Segmentation par Kmeans et CAH

Clustering de 4 jeux de données avec le Kmeans et la CAH, puis déploiement avec Streamlit du modèle
qui a la meilleure silhouette pour chaque jeu.

| Jeu de données | Préparation | Kmeans | CAH | Modèle déployé |
|---|---|---|---|---|
| Clients télécom | `normalize` | k = 3 | 2 classes, liaison *average* | CAH |
| Graines de blé | aucune | k = 4 | 2 classes, liaison *average* | CAH |
| Mall Customers | `StandardScaler` (âge, revenu, score de dépenses) | k = 5 | 5 classes, *ward* | Kmeans |
| Wholesale Customers | `log1p` puis `StandardScaler` | k = 3 | 3 classes, *ward* | Kmeans |

Un nouvel individu est affecté à la classe du centroïde le plus proche.

## Contenu

- `notebooks/` : les 4 notebooks d'analyse
- `data/` : les jeux de données
- `construction/entrainer_modeles.py` : entraîne les modèles et les enregistre dans `modeles/`
- `app.py` : l'application Streamlit

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```
