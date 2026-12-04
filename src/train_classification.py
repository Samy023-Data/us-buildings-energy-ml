"""Entraînement & benchmark de classification binaire (faible vs forte consommation).

Reproduit et fiabilise l'approche SAÉ :
- Cible binaire construite autour de la médiane de `site_eui` calculée STRICTEMENT
  sur l'ensemble d'entraînement (évite tout data leakage).
- Validation croisée stratifiée (5 folds) comparant :
  KNN (k=20), Régression Logistique, Decision Tree, Random Forest et HistGradientBoosting.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import OUTPUTS_DIR, ModelConfig, resolve_dataset_path
from src.features import build_preprocessor, engineer_dataframe


def run_classification_benchmark(csv_path: Path | None = None, cfg: ModelConfig | None = None) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    cfg = cfg or ModelConfig()
    data_path, source_kind = resolve_dataset_path(csv_path)
    df = pd.read_csv(data_path)

    X_raw = engineer_dataframe(df.drop(columns=[c for c in (cfg.target_col, cfg.id_col) if c in df.columns]), cfg.reference_year)
    y_cont = pd.to_numeric(df[cfg.target_col], errors="coerce")
    valid_mask = y_cont.notna()
    X_raw, y_cont = X_raw.loc[valid_mask], y_cont.loc[valid_mask]

    X_train, X_test, y_train_cont, y_test_cont = train_test_split(
        X_raw, y_cont, test_size=cfg.test_size, random_state=cfg.random_state
    )
    # Seuil médian calculé uniquement sur train (anti data leakage)
    median_threshold = float(np.median(y_train_cont))
    y_train = (y_train_cont > median_threshold).astype(int)
    y_test = (y_test_cont > median_threshold).astype(int)

    models = {
        "KNN (k=20)": (True, KNeighborsClassifier(n_neighbors=20, weights="distance")),
        "Logistic Regression": (True, LogisticRegression(max_iter=1000, random_state=cfg.random_state)),
        "Decision Tree": (False, DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=cfg.random_state)),
        "Random Forest": (False, RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=cfg.random_state, n_jobs=-1)),
        "HistGradientBoosting": (False, HistGradientBoostingClassifier(max_depth=8, learning_rate=0.06, max_iter=250, random_state=cfg.random_state)),
    }

    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    results = {}

    for name, (needs_scaling, estimator) in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=needs_scaling)),
            ("model", estimator),
        ])
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=("accuracy", "f1", "roc_auc"), n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "cv_accuracy_mean": round(float(cv_scores["test_accuracy"].mean()), 4),
            "cv_f1_mean": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_roc_auc_mean": round(float(cv_scores["test_roc_auc"].mean()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        }

    summary = {
        "dataset": str(data_path),
        "dataset_kind": source_kind,
        "n_rows": int(len(X_raw)),
        "train_median_site_eui_threshold": round(median_threshold, 2),
        "models": results,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUTS_DIR / "classification_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_classification_benchmark()
