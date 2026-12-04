"""Moteur d'inférence ML, explicabilité SHAP et simulateur de rénovation énergétique.

Entraîne un pipeline scikit-learn + LightGBM (sans data leakage) sur les données WiDS
(échantillon réaliste intégré ou jeu Kaggle complet), calcule les valeurs SHAP locales
et globales, et simule l'impact d'actions de rénovation énergétique (What-If).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import resolve_dataset_path
from src.features import CATEGORICAL_FEATURES, ENGINEERED_NUMERIC_FEATURES, engineer_dataframe
from src.local_baseline import load_engineered_rows
from src.recommendations import build_regional_recommendations

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:  # pragma: no cover
    from sklearn.ensemble import HistGradientBoostingClassifier as LGBMClassifier
    from sklearn.ensemble import HistGradientBoostingRegressor as LGBMRegressor
    HAS_LGBM = False

try:
    import shap
    HAS_SHAP = True
except ImportError:  # pragma: no cover
    HAS_SHAP = False


DEFAULT_BUILDING_PROFILE: dict[str, Any] = {
    "State_Factor": "State_4",
    "building_class": "Commercial",
    "facility_type": "Office_Uncategorized",
    "floor_area": 120000.0,
    "year_built": 1978,
    "energy_star_rating": 45.0,
    "ELEVATION": 120.0,
    "january_avg_temp": 28.0,
    "february_avg_temp": 31.0,
    "march_avg_temp": 41.0,
    "april_avg_temp": 52.0,
    "may_avg_temp": 62.0,
    "june_avg_temp": 71.0,
    "july_avg_temp": 76.0,
    "august_avg_temp": 74.0,
    "september_avg_temp": 66.0,
    "october_avg_temp": 55.0,
    "november_avg_temp": 44.0,
    "december_avg_temp": 33.0,
    "heating_degree_days": 5400.0,
    "cooling_degree_days": 780.0,
    "snowfall_inches": 28.0,
    "precipitation_inches": 40.0,
    "days_below_30F": 42.0,
    "days_above_80F": 38.0,
    "avg_temp": 52.9,
}


def _build_tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), ENGINEERED_NUMERIC_FEATURES),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def _clean_feature_name(raw_name: str) -> str:
    return raw_name.replace("num__", "").replace("cat__", "")


def _building_recommendations(profile: dict[str, Any], pred_eui: float, median_eui: float) -> list[str]:
    actions: list[str] = []
    esr = profile.get("energy_star_rating")
    hdd = float(profile.get("heating_degree_days") or 0)
    cdd = float(profile.get("cooling_degree_days") or 0)
    year_built = profile.get("year_built")

    if esr is None:
        actions.append("Audit prioritaire : réaliser une certification Energy Star pour établir une référence mesurée.")
    elif float(esr) < 55:
        actions.append("Rénovation énergétique prioritaire : score Energy Star faible (<55) — fort potentiel de gain immédiat.")

    if hdd >= 4500:
        actions.append("Climat hivernal exigeant : renforcer l'isolation de l'enveloppe thermique et déployer des pompes à chaleur.")
    if cdd >= 1100:
        actions.append("Climat estival chaud : moderniser la climatisation (CVC haute efficacité) et envisager du solaire photovoltaïque.")
    if year_built is not None and float(year_built) < 1985:
        actions.append("Bâtiment ancien (<1985) : remplacer le vitrage, traiter les ponts thermiques et installer une GTB/pilotage intelligent.")
    if pred_eui > median_eui * 1.15:
        actions.append(f"Intensité élevée ({pred_eui:.1f} vs médiane {median_eui:.1f} kBtu/sq ft) : planifier un audit énergétique complet.")
    if not actions:
        actions.append("Performance maîtrisée : maintenir le suivi saisonnier et les réglages préventifs CVC.")
    return actions


@dataclass
class EnergyModelBundle:
    reg_preprocessor: ColumnTransformer
    reg_model: Any
    clf_preprocessor: ColumnTransformer
    clf_model: Any
    feature_names: list[str]
    train_median_eui: float
    metrics: dict[str, Any]
    global_shap: list[dict[str, Any]]
    explainer: Any
    valid_categories: dict[str, list[str]]
    dataset_path: Path

    def _profile_to_df(self, profile: dict[str, Any]) -> pd.DataFrame:
        merged = {**DEFAULT_BUILDING_PROFILE, **profile}
        # Recompute avg_temp if monthly temps are supplied without avg_temp override
        month_cols = [
            "january_avg_temp", "february_avg_temp", "march_avg_temp", "april_avg_temp",
            "may_avg_temp", "june_avg_temp", "july_avg_temp", "august_avg_temp",
            "september_avg_temp", "october_avg_temp", "november_avg_temp", "december_avg_temp",
        ]
        if "avg_temp" not in profile:
            vals = [float(merged[c]) for c in month_cols if merged.get(c) is not None]
            if vals:
                merged["avg_temp"] = sum(vals) / len(vals)
        raw_df = pd.DataFrame([merged])
        return engineer_dataframe(raw_df)

    def predict_one(self, profile: dict[str, Any]) -> dict[str, Any]:
        X_eng = self._profile_to_df(profile)
        X_reg_t = self.reg_preprocessor.transform(X_eng)
        X_clf_t = self.clf_preprocessor.transform(X_eng)

        pred_eui = float(self.reg_model.predict(X_reg_t)[0])
        proba_high = float(self.clf_model.predict_proba(X_clf_t)[0, 1])

        if proba_high >= 0.65:
            risk_level = "Élevé"
        elif proba_high >= 0.40:
            risk_level = "Modéré"
        else:
            risk_level = "Faible"

        local_shap: list[dict[str, Any]] = []
        base_value = self.train_median_eui
        if self.explainer is not None:
            sv = self.explainer.shap_values(X_reg_t)
            sv_row = np.asarray(sv)[0]
            ev = self.explainer.expected_value
            base_value = float(ev[0] if isinstance(ev, (list, np.ndarray)) else ev)
            pairs = sorted(
                zip(self.feature_names, sv_row),
                key=lambda item: abs(float(item[1])),
                reverse=True,
            )[:10]
            local_shap = [
                {"feature": f, "shap_impact": round(float(v), 3)}
                for f, v in pairs
            ]

        return {
            "predicted_site_eui": round(pred_eui, 2),
            "high_consumption_probability": round(proba_high, 4),
            "risk_level": risk_level,
            "reference_median_eui": round(self.train_median_eui, 2),
            "delta_vs_median": round(pred_eui - self.train_median_eui, 2),
            "shap_base_value": round(base_value, 2),
            "local_shap_drivers": local_shap,
            "recommended_actions": _building_recommendations(profile, pred_eui, self.train_median_eui),
        }

    def simulate_renovation(
        self,
        profile: dict[str, Any],
        target_energy_star: float,
        hdd_reduction_pct: float = 0.0,
    ) -> dict[str, Any]:
        """Simule l'impact énergétique (What-If) d'une rénovation (gain Energy Star + isolation)."""
        before = self.predict_one(profile)
        updated = dict(profile)
        updated["energy_star_rating"] = float(np.clip(target_energy_star, 1.0, 100.0))
        if hdd_reduction_pct > 0:
            base_hdd = float(updated.get("heating_degree_days", DEFAULT_BUILDING_PROFILE["heating_degree_days"]))
            updated["heating_degree_days"] = base_hdd * (1.0 - min(hdd_reduction_pct, 50.0) / 100.0)

        after = self.predict_one(updated)
        delta_eui = after["predicted_site_eui"] - before["predicted_site_eui"]
        pct_change = (delta_eui / before["predicted_site_eui"] * 100.0) if before["predicted_site_eui"] > 0 else 0.0
        return {
            "before": before,
            "after": after,
            "delta_site_eui": round(delta_eui, 2),
            "energy_savings_pct": round(-pct_change, 2),
            "scenario": {
                "target_energy_star": updated["energy_star_rating"],
                "hdd_reduction_pct": hdd_reduction_pct,
            },
        }


def train_serving_bundle(csv_path: Path | None = None, random_state: int = 42) -> EnergyModelBundle:
    """Entraîne le bundle de serving (LightGBM + SHAP) sans aucune fuite de données."""
    data_path, dataset_kind = resolve_dataset_path(csv_path)
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["site_eui"]).copy()

    X = engineer_dataframe(df)
    y_reg = pd.to_numeric(df["site_eui"], errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=random_state
    )
    train_median = float(y_train.median())
    y_train_clf = (y_train > train_median).astype(int)
    y_test_clf = (y_test > train_median).astype(int)

    reg_pre = _build_tree_preprocessor()
    X_train_t = reg_pre.fit_transform(X_train)
    X_test_t = reg_pre.transform(X_test)
    feature_names = [_clean_feature_name(n) for n in reg_pre.get_feature_names_out()]

    if HAS_LGBM:
        reg_model = LGBMRegressor(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            random_state=random_state,
            verbose=-1,
        )
        clf_model = LGBMClassifier(
            n_estimators=220,
            learning_rate=0.05,
            num_leaves=31,
            random_state=random_state,
            verbose=-1,
        )
        model_label = "LightGBM"
    else:
        reg_model = LGBMRegressor(max_iter=200, learning_rate=0.05, random_state=random_state)
        clf_model = LGBMClassifier(max_iter=200, learning_rate=0.05, random_state=random_state)
        model_label = "HistGradientBoosting"

    reg_model.fit(X_train_t, y_train)
    y_pred_reg = reg_model.predict(X_test_t)

    clf_pre = _build_tree_preprocessor()
    X_train_c = clf_pre.fit_transform(X_train)
    X_test_c = clf_pre.transform(X_test)
    clf_model.fit(X_train_c, y_train_clf)
    y_proba_clf = clf_model.predict_proba(X_test_c)[:, 1]

    metrics = {
        "model_engine": model_label,
        "dataset_kind": dataset_kind,
        "n_rows": int(len(df)),
        "train_median_site_eui": round(train_median, 2),
        "test_rmse": round(float(root_mean_squared_error(y_test, y_pred_reg)), 3),
        "test_mae": round(float(mean_absolute_error(y_test, y_pred_reg)), 3),
        "test_r2": round(float(r2_score(y_test, y_pred_reg)), 4),
        "test_roc_auc": round(float(roc_auc_score(y_test_clf, y_proba_clf)), 4),
    }

    explainer = None
    global_shap: list[dict[str, Any]] = []
    if HAS_SHAP and HAS_LGBM:
        explainer = shap.TreeExplainer(reg_model)
        sv_test = np.asarray(explainer.shap_values(X_test_t))
        mean_abs = np.abs(sv_test).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:12]
        global_shap = [
            {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 3)}
            for i in order
        ]

    valid_categories = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
        if col in df.columns
    }

    return EnergyModelBundle(
        reg_preprocessor=reg_pre,
        reg_model=reg_model,
        clf_preprocessor=clf_pre,
        clf_model=clf_model,
        feature_names=feature_names,
        train_median_eui=train_median,
        metrics=metrics,
        global_shap=global_shap,
        explainer=explainer,
        valid_categories=valid_categories,
        dataset_path=data_path,
    )


def get_regional_summary(csv_path: Path | None = None) -> list[dict]:
    data_path, _ = resolve_dataset_path(csv_path)
    rows, _ = load_engineered_rows(data_path)
    return build_regional_recommendations(rows)
