"""Entraînement & benchmark de régression continue sur `site_eui` + explicabilité.

Complète la classification binaire en traitant la tâche officielle du Kaggle WiDS 2022 :
prédire la valeur continue `site_eui` en minimisant la RMSE (et en suivant MAE et R²),
puis mesurer l'importance des variables par Permutation Importance sur le jeu test.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import OUTPUTS_DIR, ModelConfig, resolve_dataset_path
from src.features import build_preprocessor, engineer_dataframe


def run_regression_benchmark(csv_path: Path | None = None, cfg: ModelConfig | None = None) -> dict:
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
    from sklearn.model_selection import KFold, cross_validate, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeRegressor

    cfg = cfg or ModelConfig()
    data_path, source_kind = resolve_dataset_path(csv_path)
    df = pd.read_csv(data_path)

    X_raw = engineer_dataframe(df.drop(columns=[c for c in (cfg.target_col, cfg.id_col) if c in df.columns]), cfg.reference_year)
    y = pd.to_numeric(df[cfg.target_col], errors="coerce")
    valid_mask = y.notna()
    X_raw, y = X_raw.loc[valid_mask], y.loc[valid_mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X_raw, y, test_size=cfg.test_size, random_state=cfg.random_state
    )

    models = {
        "Ridge Regression": (True, Ridge(alpha=10.0, random_state=cfg.random_state)),
        "Decision Tree Regressor": (False, DecisionTreeRegressor(max_depth=8, min_samples_leaf=20, random_state=cfg.random_state)),
        "Random Forest Regressor": (False, RandomForestRegressor(n_estimators=200, max_depth=14, min_samples_leaf=5, random_state=cfg.random_state, n_jobs=-1)),
        "HistGradientBoosting Regressor": (False, HistGradientBoostingRegressor(max_depth=8, learning_rate=0.05, max_iter=300, random_state=cfg.random_state)),
    }

    cv = KFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)
    results = {}
    best_name, best_rmse, best_pipe = None, float("inf"), None

    for name, (needs_scaling, estimator) in models.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(scale_numeric=needs_scaling)),
            ("model", estimator),
        ])
        cv_scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=("neg_root_mean_squared_error", "r2"), n_jobs=-1
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        test_rmse = float(root_mean_squared_error(y_test, y_pred))

        results[name] = {
            "cv_rmse_mean": round(float(-cv_scores["test_neg_root_mean_squared_error"].mean()), 3),
            "cv_r2_mean": round(float(cv_scores["test_r2"].mean()), 4),
            "test_rmse": round(test_rmse, 3),
            "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 3),
            "test_r2": round(float(r2_score(y_test, y_pred)), 4),
        }
        if test_rmse < best_rmse:
            best_name, best_rmse, best_pipe = name, test_rmse, pipe

    # Explicabilité : Permutation Importance sur le meilleur modèle (variables métier brutes)
    perm = permutation_importance(
        best_pipe, X_test, y_test, n_repeats=10, random_state=cfg.random_state, scoring="neg_root_mean_squared_error"
    )
    importance_ranking = sorted(
        [
            {"feature": col, "rmse_increase_when_permuted": round(float(imp), 4)}
            for col, imp in zip(X_test.columns, perm.importances_mean)
        ],
        key=lambda item: item["rmse_increase_when_permuted"],
        reverse=True,
    )

    summary = {
        "dataset": str(data_path),
        "dataset_kind": source_kind,
        "n_rows": int(len(X_raw)),
        "best_model": best_name,
        "models": results,
        "top_10_features_by_permutation_importance": importance_ranking[:10],
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUTS_DIR / "regression_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    run_regression_benchmark()
