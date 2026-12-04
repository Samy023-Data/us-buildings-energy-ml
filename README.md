# Prédiction & Optimisation de la Consommation Énergétique des Bâtiments US — ML, SHAP, FastAPI & Simulateur Streamlit (WiDS Datathon)

[![CI](https://github.com/Samy023-Data/us-buildings-energy-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Samy023-Data/us-buildings-energy-ml/actions/workflows/ci.yml) ![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipelines-F7931E?logo=scikitlearn&logoColor=white) ![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-94A3B8) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-7C3AED) ![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-Simulateur%20What--If-FF4B4B?logo=streamlit&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)

---

## 1. Problématique métier & Objectif du projet

### La question métier (issue de l'EDA sur le jeu Kaggle WiDS Datathon 2022)
> **Quels sont les facteurs structurels et climatiques les plus déterminants de la consommation énergétique d'un bâtiment (`site_eui`), et comment prioriser concrètement les investissements de rénovation selon la région et la saison ?**

Le jeu officiel **WiDS Datathon 2022** (~75 757 bâtiments sur 7 ans et 7 États américains, 64 variables) présente de vrais défis métier et data :
- **Fort taux de valeurs manquantes** : jusqu'à **35,3 %** sur `energy_star_rating` (pourtant le facteur le plus corrélé à `site_eui`, `r = −0,51`), et > 54 % sur plusieurs variables de vent/brouillard.
- **Anomalies & valeurs aberrantes** : années de construction aberrantes (`year_built = 0`), **5,1 %** d'outliers sur `site_eui`, forte asymétrie sur `floor_area`.
- **Risque de *data leakage*** : calculer la médiane de `site_eui`, imputer ou standardiser avant le découpage Train/Test fausse artificiellement les performances.
- **Besoin décisionnel concret** : un modèle « boîte noire » ne suffit pas — un gestionnaire immobilier ou une collectivité veut savoir **pourquoi** un bâtiment surconsomme et **combien il économise** s'il investit dans l'isolation ou une mise à niveau Energy Star.

### Objectif du projet
Construire un **produit Data Science de bout en bout** qui répond directement à cette problématique :
1. **Fiabiliser la modélisation (zéro *data leakage*)** : *Feature Engineering* métier (agrégats saisonniers, amplitude thermique, ratio `HDD/CDD`, indicateur `energy_star_missing`) et benchmark rigoureux en **validation croisée 5-fold** en **classification binaire** ET **régression continue**.
2. **Rendre chaque prédiction explicable (Permutation Importance + SHAP)** : décomposer l'impact global et **local** (bâtiment par bâtiment) via `shap.TreeExplainer` sur **LightGBM**.
3. **Passer de l'analyse à la décision (API FastAPI + Simulateur What-If Streamlit)** : simuler en temps réel l'économie d'énergie avant/après rénovation et générer un plan d'actions ciblé par État et par saison.

---

## 2. Chiffres clés & Benchmark des modèles (jeu Test, sans *data leakage*)

| Tâche / Composant | Modèle | Métriques clés (Test) | Enseignement métier |
|---|---|---|---|
| **Classification binaire** *(faible vs forte EUI, seuil train = 89,41)* | **Logistic Regression** / **Random Forest** / **LightGBM** | **ROC-AUC = 0,877** · **F1 = 0,800** *(RF : ROC-AUC 0,876 · Recall 82,5 % · LGBM : 0,846)* | Excellente détection des bâtiments énergivores |
| **Régression continue** *(prédiction exacte de `site_eui`)* | **Ridge** / **Random Forest** / **LightGBM** | **R² = 0,716 · RMSE = 20,87 · MAE = 16,19** *(RF : R² 0,700 · LGBM : R² 0,677)* | Prédiction fiable de l'intensité énergétique en kBtu/ft² |
| **Explicabilité globale (SHAP & Permutation)** | `TreeExplainer` (LightGBM) & Permutation Test | Top leviers : **`energy_star_rating`** (`11,89` Mean \|SHAP\|), **`facility_type`** (`+18,63` ΔRMSE), **`building_class`**, **`heating_degree_days`** | Le score Energy Star et l'usage du bâtiment dominent l'intensité |
| **Simulation What-If (rénovation bâtiment test 1975)** | API `/simulate-renovation` & Streamlit | **`109,9` → `63,1 kBtu/ft²`** (**−42,6 %** d'intensité) en passant Energy Star `35 → 85` + isolation `−15 %` HDD | Quantifie immédiatement le ROI énergétique d'une rénovation |

---

## 3. Aperçus visuels (Benchmarks, Explicabilité SHAP & Facteurs clés)

![Explicabilité globale et locale SHAP sur LightGBM](images/shap_explainability.png)

> **Ce que ce graphique prouve :** La décomposition SHAP ouvre la « boîte noire » du modèle LightGBM au niveau global (gauche) et pour un bâtiment précis (droite). **Conclusion :** Un score `energy_star_rating` faible (`+16,3` kBtu/ft²) et le climat froid (`days_below_30F`, `heating_degree_days`) expliquent la surconsommation du bâtiment test ; cibler ces leviers permet de simuler une baisse de **109,9 → 63,1 kBtu/ft² (−42,6 %)** avant d'engager des travaux.

![Benchmark classification et régression WiDS Buildings Energy](images/model_benchmark.png)

> **Ce que ce graphique prouve :** Comparaison équitable des modèles sur un jeu test strictement isolé (zéro *data leakage*, médiane et imputations apprises uniquement sur le train). **Conclusion :** Les modèles linéaires régularisés (**Logistic Regression** `ROC-AUC = 0,877` et **Ridge** `R² = 0,716`) rivalisent avec les forêts aléatoires, ce qui confirme que le *Feature Engineering* métier (agrégats saisonniers, `log_floor_area`, flag `energy_star_missing`) capture l'essentiel du signal.

![Permutation Importance et relation site_eui vs Energy Star Rating](images/feature_importance_eui.png)

> **Ce que ce graphique prouve :** La *Permutation Importance* sur le jeu test mesure la dégradation réelle de la RMSE quand on brouille chaque variable, et le nuage de points confirme la relation décroissante nette entre certification Energy Star et consommation. **Conclusion :** L'usage du bâtiment (`facility_type`, `+18,63` RMSE) et la note `energy_star_rating` (`+10,19` RMSE) sont les deux leviers prioritaires sur lesquels fonder les audits énergétiques.

---

## 4. Architecture du pipeline ML & Serving

```mermaid
flowchart LR
    RAW["Données WiDS 2022<br/>(64 var. ou échantillon local)"] --> FE["Feature Engineering<br/>• year_built nettoyé → building_age<br/>• log1p(floor_area)<br/>• 4 saisons + amplitude thermique<br/>• Ratio HDD/CDD + flag NaN ESR"]
    FE --> SPLIT["Train / Test Split (80/20)<br/>Médiane & imputations fit<br/>STRICTEMENT sur Train"]
    SPLIT --> CLF["Classification (5 modèles)<br/>KNN · LogReg · DT · RF · HGB/LGBM"]
    SPLIT --> REG["Régression (5 modèles)<br/>Ridge · DT · RF · HGB · LightGBM"]
    REG --> SHAP["Explicabilité<br/>SHAP TreeExplainer (global + local)<br/>& Permutation Importance"]
    SHAP --> SERVE["Serving & Décision<br/>FastAPI (/predict, /simulate-renovation)<br/>+ Simulateur Streamlit + Docker"]
```

### Stratégies de rénovation par profil climatique (synthèse décisionnelle)
- **États froids / fort `heating_degree_days`** *(ex. `State_4`, `State_8`)* : priorité à l'**isolation thermique de l'enveloppe**, au remplacement des vitrages sur le parc ancien (`<1985`) et au déploiement de **pompes à chaleur**.
- **États chauds / fort `cooling_degree_days`** *(ex. `State_2`)* : modernisation de la **climatisation / CVC haute efficacité** et intégration de **panneaux solaires photovoltaïques**.
- **Gouvernance parc immobilier** : cibler prioritairement les bâtiments **sans certification Energy Star** (`energy_star_missing = 1`) ou notés `< 55` pour déclencher des audits énergétiques à fort retour sur investissement.

---

## 5. Structure du dépôt

```text
us-buildings-energy-ml/
├── api/
│   └── main.py                         # API REST FastAPI (/predict, /simulate-renovation, /model/info, /regional-recommendations)
├── app/
│   └── streamlit_app.py                # Simulateur interactif Streamlit (prédiction, SHAP local, What-If rénovation, stratégies)
├── src/
│   ├── config.py                       # Configuration & résolution auto (Kaggle CSV ou échantillon local)
│   ├── data_generator.py               # Générateur reproductible de l'échantillon réaliste (2 000 bâtiments)
│   ├── features.py                     # Feature Engineering & ColumnTransformer scikit-learn sans data leakage
│   ├── local_baseline.py               # Exécution CLI autonome (Python 3 pur, 0 dépendance)
│   ├── train_classification.py         # Benchmark CV 5-fold (5 classifieurs)
│   ├── train_regression.py             # Benchmark CV 5-fold (4 régresseurs + Permutation Importance)
│   ├── serving_model.py                # Moteur LightGBM + SHAP TreeExplainer + Simulateur What-If
│   └── recommendations.py              # Moteur de recommandations régionales & saisonnières
├── data/
│   ├── sample/wids_energy_sample.csv   # Échantillon prêt à l'emploi (2 000 bâtiments)
│   └── raw/README_DATA.md              # Procédure de chargement du jeu Kaggle complet
├── notebooks/
│   └── energy_efficiency_modeling.ipynb
├── images/                             # Visuels générés (Benchmarks, Permutation Importance, SHAP)
├── tests/
│   ├── test_energy_pipeline.py         # Tests unitaires Feature Engineering, baseline & recommandations
│   └── test_serving_and_api.py         # Tests LightGBM, SHAP, simulateur What-If & endpoints FastAPI
├── .github/workflows/ci.yml            # CI GitHub Actions (Python 3.11 / 3.12)
├── Dockerfile                          # Conteneurisation prête au déploiement (Streamlit / FastAPI)
├── Makefile
├── requirements.txt                    # Dépendances Data Science / Notebooks
└── requirements-app.txt                # Dépendances Serving (LightGBM, SHAP, FastAPI, Streamlit)
```

---

## 6. Démarrage rapide

### Option A — Simulateur interactif Streamlit & API FastAPI (recommandé)

```bash
pip install -r requirements-app.txt

# 1. Lancer le simulateur interactif (prédiction + SHAP local + What-If rénovation)
streamlit run app/streamlit_app.py

# 2. Ou lancer l'API REST FastAPI (Swagger sur http://localhost:8001/docs)
uvicorn api.main:app --reload --port 8001
```

### Option B — Benchmarks CLI & Tests unitaires

```bash
python3 src/local_baseline.py
python3 -m src.train_classification
python3 -m src.train_regression
python3 -m unittest discover -s tests -v
```

### Option C — Conteneur Docker

```bash
docker build -t us-buildings-energy-ml .
docker run -p 8501:8501 us-buildings-energy-ml
```
