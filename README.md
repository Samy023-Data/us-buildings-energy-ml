# Prédiction & Optimisation de la Consommation Énergétique des Bâtiments US (WiDS Datathon 2022)

<!-- PORTFOLIO-HIGHLIGHTS:START -->
[![CI](https://github.com/Samy023-Data/us-buildings-energy-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Samy023-Data/us-buildings-energy-ml/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white) ![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)

## Chiffres clés & Benchmark des modèles (jeu test, sans *data leakage*)

| Tâche | Meilleur modèle | Métriques clés (Test) | Seuil / Jeu de données |
|---|---|---|---|
| **Classification binaire** (faible vs forte EUI) | **Logistic Regression** *(suivi de Random Forest)* | **ROC-AUC = 0,877** · **F1 = 0,800** · **Accuracy = 79,8 %** *(RF : ROC-AUC 0,876 · Recall 82,5 %)* | Médiane train = **89,41 kBtu/sq ft** (`n = 2 000`) |
| **Régression continue** (`site_eui`) | **Ridge Regression** *(suivi de Random Forest)* | **R² = 0,716** · **RMSE = 20,87** · **MAE = 16,19** *(RF : R² 0,700 · RMSE 21,44)* | Validation croisée 5-fold + split 80/20 |
| **Variables les plus déterminantes** | *Permutation Importance* (jeu Test) | 1. **`facility_type`** (`+18,63` RMSE) · 2. **`energy_star_rating`** (`+10,19`) · 3. **`building_class`** (`+3,52`) · 4. **`heating_degree_days`** (`+2,74`) | Explicabilité post-hoc sur pipeline complet |

## Aperçu visuel (Benchmarks & Explicabilité)

![Benchmark classification et régression WiDS Buildings Energy](images/model_benchmark.png)

![Permutation Importance et relation site_eui vs Energy Star Rating](images/feature_importance_eui.png)
<!-- PORTFOLIO-HIGHLIGHTS:END -->


Projet complet de **Data Science & Machine Learning** visant à identifier les facteurs déterminants de l'intensité énergétique des bâtiments (**`site_eui`**) et à guider les décisions d'investissement en rénovation énergétique selon les caractéristiques structurelles, saisonnières et géographiques (7 États américains, jeu de données **Kaggle WiDS Datathon 2022**).

---

## 1. Architecture du Pipeline ML (sans *data leakage*)

```mermaid
flowchart LR
    RAW["Données brutes<br/>WiDS 2022 (64 var.)<br/>ou échantillon local"] --> FE["Feature Engineering<br/>• Nettoyage year_built=0 → âge<br/>• log1p(floor_area)<br/>• 4 saisons + amplitude<br/>• Ratio HDD/CDD & flag NaN ESR"]
    FE --> SPLIT["Train / Test Split (80/20)<br/>Seuil médian calculé<br/>STRICTEMENT sur Train"]
    SPLIT --> PREP["ColumnTransformer<br/>Num : Imputation médiane + Scaling<br/>Cat : Imputation + OneHotEncoder"]
    PREP --> CLF["Classification Binaire<br/>Stratified 5-Fold CV<br/>KNN • LogReg • DT • RF • HGB"]
    PREP --> REG["Régression Continue site_eui<br/>5-Fold CV (RMSE, MAE, R²)<br/>Ridge • DT • RF • HGB"]
    REG --> EXP["Explicabilité<br/>Permutation Importance"]
    EXP --> REC["Recommandations métier<br/>par État & par saison"]
```

---

## 2. Démarche & montées en gamme techniques

| Volet | Choix technique retenu | Valeur ajoutée |
| :--- | :--- | :--- |
| **Qualité & nettoyage** | Correction des `year_built` aberrants (`0`, `1500`) + indicateur explicite `energy_star_missing` (~34 % de NaN) | Transforme l'absence de certification énergétique en signal prédictif exploitable |
| **Feature Engineering** | `building_age`, `log1p(floor_area)`, 4 moyennes saisonnières, `temp_annual_range`, `hdd_cdd_ratio` | Réduit la multicolinéarité des 12 températures mensuelles tout en améliorant l'interprétabilité métier |
| **Rigueur anti-leakage** | `Pipeline` + `ColumnTransformer` fit uniquement sur train ; seuil médian de binarisation appris sur train | Garantit une évaluation honnête en validation croisée et sur jeu test |
| **Double modélisation** | **Classification binaire** (KNN, LogReg, Decision Tree, Random Forest, HistGradientBoosting) **+** **Régression continue** (`site_eui`, RMSE officielle Kaggle) | Répond à la fois au ciblage des bâtiments énergivores (F1 / ROC-AUC) et au chiffrage précis des consommations (RMSE / MAE / R²) |
| **Explicabilité & Décision** | *Permutation Importance* + moteur de recommandations régionales (`src/recommendations.py`) | Traduit le modèle en plan d'action concret (isolation/PAC pour États froids, CVC/solaire pour États chauds, audits Energy Star) |

---

## 3. Principaux enseignements métier

- **Premier déterminant structurel :** `energy_star_rating` est le facteur le plus fortement corrélé à `site_eui` (corrélation négative marquée, r ≈ -0,51 sur le jeu complet et confirmée sur l'échantillon local), confirmant que la certification énergétique synthétise efficacement la performance du bâti.
- **Effet climatique et saisonnier :** les jours de chauffage (`heating_degree_days`) et les chutes de neige (`snowfall_inches`) augmentent mécaniquement la consommation hivernale dans les États froids (`State_4`, `State_8`), tandis que les pics estivaux pèsent sur les besoins de climatisation dans les États chauds (`State_1`, `State_2`).
- **Priorités d'investissement :**
  - *États froids (`State_4`, `State_8`)* → isolation thermique avancée et pompes à chaleur.
  - *États chauds (`State_1`, `State_2`)* → systèmes CVC haute efficacité, ventilation naturelle et solaire.
  - *Bâtiments sans note ou mal notés Energy Star* → campagnes d'audits énergétiques prioritaires.

---

## 4. Structure du dépôt

```text
us-buildings-energy-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                             # CI GitHub Actions (Python 3.11/3.12, tests & baseline)
├── data/
│   ├── raw/
│   │   └── README_DATA.md                     # Procédure pour brancher le CSV complet Kaggle (75 757 lignes)
│   └── sample/
│       └── wids_energy_sample.csv             # Échantillon réaliste (2 000 bâtiments, calibré WiDS 2022)
├── notebooks/
│   └── energy_efficiency_modeling.ipynb       # Notebook complet EDA + Classification + Régression + Explicabilité (Colab)
├── src/
│   ├── config.py                              # Détection auto : Kaggle complet si présent, sinon échantillon
│   ├── data_generator.py                      # Générateur déterministe (seed=42) de l'échantillon
│   ├── features.py                            # Feature Engineering métier & ColumnTransformer scikit-learn
│   ├── train_classification.py                # Benchmark Stratified 5-Fold CV (KNN, LogReg, DT, RF, HGB)
│   ├── train_regression.py                    # Benchmark 5-Fold CV continu (RMSE/MAE/R²) + Permutation Importance
│   ├── recommendations.py                     # Moteur de recommandations par État et saison
│   └── local_baseline.py                      # Démo autonome Python 3 stdlib (0 dépendance externe)
├── tests/
│   └── test_energy_pipeline.py                # Tests unitaires (unittest)
├── Makefile
├── requirements.txt
└── .gitignore
```

---

## 5. Exécution rapide

### Option A — Mode démo immédiat & tests unitaires (Python 3 pur, 0 installation)
```bash
python3 src/local_baseline.py
python3 -m unittest discover -s tests -v
```

### Option B — Benchmarks complets scikit-learn & Notebook Jupyter / Google Colab
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Lancer les benchmarks Classification & Régression (utilise data/raw/train.csv s'il existe, sinon l'échantillon)
make train-clf
make train-reg

# Ou ouvrir le notebook complet
jupyter notebook notebooks/energy_efficiency_modeling.ipynb
```

## Technologies utilisées

- **Python 3** (`scikit-learn`, `pandas`, `numpy`, `matplotlib`, `seaborn`)
- **Machine Learning :** `Pipeline`, `ColumnTransformer`, `StratifiedKFold`, `HistGradientBoosting`, `RandomForest`, `KNN`, `LogisticRegression`, `Ridge`, `permutation_importance`
- **Qualité & CI :** GitHub Actions, `unittest`, `Makefile`
