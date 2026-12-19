# Moteur de recherche de citations

BE n° 2 du cours MOD 7.2 (Introduction à la science des données), École Centrale de Lyon.

Une requête est un article scientifique dont on connaît le titre et les métadonnées. On lui associe une trentaine d'articles candidats, dont environ cinq sont réellement cités. Le but est de classer les articles cités en tête. Le travail compare plusieurs représentations (sac de mots, embeddings denses, LDA, graphe de citations), puis les combine par apprentissage.

## Contenu du dépôt

| Fichier / dossier | Rôle |
|---|---|
| `résolution.ipynb` | notebook principal, organisé en 8 parties qui suivent la consigne |
| `encode_embeddings.py` | calcul des embeddings denses (MiniLM, SPECTER), à lancer une fois avant le notebook |
| `requirements.txt` | bibliothèques nécessaires |
| `rapport/` | rapport final (PDF) et figures |
| `resultats/` | tableaux de résultats et fichier de soumission Kaggle `Prédiction_test.csv` |
| `BE_CS2.ipynb`, `Consigne_BE_2_ML.txt` | consigne du BE, non modifiée |

Les données ne sont pas versionnées. Il faut placer dans `Data/` les fichiers fournis : `corpus.jsonl`, `queries.jsonl`, `valid.tsv`, `test_final.tsv` et `sample_submission.csv`.

## Installation

Python 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (source .venv/bin/activate sous Linux / macOS)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Exécution

1. Calculer les embeddings (une seule fois ; environ 40 minutes sur un processeur sans GPU, le script reprend là où il s'est arrêté s'il est interrompu) :

   ```bash
   python encode_embeddings.py
   python encode_embeddings.py allenai-specter queries,corpus_title
   ```

   Les vecteurs sont enregistrés dans `embeddings/`.

2. Exécuter `résolution.ipynb` de bout en bout (environ 15 minutes). Le notebook recharge les embeddings, calcule toutes les évaluations et écrit `resultats/Prédiction_test.csv`.

## Résultats

Évaluation sur les 700 requêtes annotées (moyennes par requête ; validation croisée par requête pour les modèles appris).

| Système | P@5 | MAP | nDCG@5 | AUC |
|---|---|---|---|---|
| Hasard | 0,164 | 0,250 | 0,165 | 0,499 |
| Creux (TF-IDF sous-linéaire, racinisation) | 0,635 | 0,717 | 0,709 | 0,821 |
| LDA (20 thèmes) | 0,538 | 0,617 | 0,561 | 0,827 |
| Dense (MiniLM + SPECTER) | 0,820 | 0,903 | 0,867 | 0,968 |
| Dense moyenné sur les voisins du graphe | 0,931 | 0,975 | 0,959 | 0,992 |
| Combinaison apprise (texte + structure) | 0,985 | 0,9997 | 0,9995 | 0,9999 |

Pour la compétition Kaggle (AUC-ROC sur toutes les paires), la soumission utilise la moyenne des log-odds d'une régression logistique et d'un classifieur LightGBM : AUC globale de 0,99997 en validation croisée.
