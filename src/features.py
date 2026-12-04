"""Feature Engineering métier et prétraitement scikit-learn sans data leakage.

Transformations réalisées :
- Nettoyage de `year_built` (valeurs aberrantes <= 1800 ou > année courante -> NaN) et calcul de `building_age`.
- Transformation logarithmique `log_floor_area = log1p(floor_area)` pour réduire l'asymétrie.
- Indicateur binaire `energy_star_missing` capturant l'absence de certification Energy Star.
- Agrégats saisonniers (hiver, printemps, été, automne) + amplitude thermique annuelle `temp_annual_range`.
- Ratio climatique `hdd_cdd_ratio = heating_degree_days / (cooling_degree_days + 1)`.
"""

from __future__ import annotations

import math
from typing import Any

SEASON_MONTHS = {
    "winter_avg_temp": ["december_avg_temp", "january_avg_temp", "february_avg_temp"],
    "spring_avg_temp": ["march_avg_temp", "april_avg_temp", "may_avg_temp"],
    "summer_avg_temp": ["june_avg_temp", "july_avg_temp", "august_avg_temp"],
    "autumn_avg_temp": ["september_avg_temp", "october_avg_temp", "november_avg_temp"],
}

CATEGORICAL_FEATURES = ["State_Factor", "building_class", "facility_type"]

ENGINEERED_NUMERIC_FEATURES = [
    "log_floor_area",
    "building_age",
    "energy_star_rating",
    "energy_star_missing",
    "winter_avg_temp",
    "spring_avg_temp",
    "summer_avg_temp",
    "autumn_avg_temp",
    "temp_annual_range",
    "heating_degree_days",
    "cooling_degree_days",
    "hdd_cdd_ratio",
    "snowfall_inches",
    "precipitation_inches",
    "days_below_30F",
    "days_above_80F",
    "avg_temp",
    "ELEVATION",
]


def clean_year_built(year_val: Any, reference_year: int = 2022) -> float | None:
    """Filtre les années aberrantes (0, 1500, valeurs futures) et renvoie None si invalide."""
    if year_val is None or year_val == "":
        return None
    try:
        y = float(year_val)
    except (TypeError, ValueError):
        return None
    if math.isnan(y) or y < 1800 or y > reference_year:
        return None
    return y


def compute_row_features(row: dict[str, Any], reference_year: int = 2022) -> dict[str, Any]:
    """Calcule les variables métier sur un enregistrement dictionnaire (Python pur, testable sans pandas)."""
    def _to_float(key: str) -> float | None:
        v = row.get(key)
        if v is None or v == "":
            return None
        try:
            fv = float(v)
            return None if math.isnan(fv) else fv
        except (TypeError, ValueError):
            return None

    year_clean = clean_year_built(row.get("year_built"), reference_year=reference_year)
    building_age = (reference_year - year_clean) if year_clean is not None else None

    fa = _to_float("floor_area")
    log_fa = math.log1p(max(0.0, fa)) if fa is not None else None

    esr = _to_float("energy_star_rating")
    esr_missing = 1 if esr is None else 0

    seasons = {}
    for s_name, cols in SEASON_MONTHS.items():
        vals = [_to_float(c) for c in cols]
        valid = [v for v in vals if v is not None]
        seasons[s_name] = (sum(valid) / len(valid)) if valid else None

    temp_range = (
        seasons["summer_avg_temp"] - seasons["winter_avg_temp"]
        if seasons["summer_avg_temp"] is not None and seasons["winter_avg_temp"] is not None
        else None
    )

    hdd = _to_float("heating_degree_days")
    cdd = _to_float("cooling_degree_days")
    hdd_cdd_ratio = (hdd / (cdd + 1.0)) if (hdd is not None and cdd is not None) else None

    return {
        "State_Factor": (row.get("State_Factor") or "Unknown").strip(),
        "building_class": (row.get("building_class") or "Unknown").strip(),
        "facility_type": (row.get("facility_type") or "Unknown").strip(),
        "log_floor_area": log_fa,
        "building_age": building_age,
        "energy_star_rating": esr,
        "energy_star_missing": esr_missing,
        **seasons,
        "temp_annual_range": temp_range,
        "heating_degree_days": hdd,
        "cooling_degree_days": cdd,
        "hdd_cdd_ratio": hdd_cdd_ratio,
        "snowfall_inches": _to_float("snowfall_inches"),
        "precipitation_inches": _to_float("precipitation_inches"),
        "days_below_30F": _to_float("days_below_30F"),
        "days_above_80F": _to_float("days_above_80F"),
        "avg_temp": _to_float("avg_temp"),
        "ELEVATION": _to_float("ELEVATION"),
    }


def engineer_dataframe(df, reference_year: int = 2022):
    """Applique le Feature Engineering vectorisé sur un DataFrame pandas."""
    import numpy as np
    import pandas as pd

    out = df.copy()

    # Nettoyage year_built et âge du bâtiment
    yb = pd.to_numeric(out.get("year_built"), errors="coerce")
    yb = yb.where((yb >= 1800) & (yb <= reference_year), np.nan)
    out["building_age"] = reference_year - yb

    # Transformation logarithmique de la superficie
    fa = pd.to_numeric(out.get("floor_area"), errors="coerce").clip(lower=0)
    out["log_floor_area"] = np.log1p(fa)

    # Indicateur d'absence d'Energy Star Rating
    esr = pd.to_numeric(out.get("energy_star_rating"), errors="coerce")
    out["energy_star_rating"] = esr
    out["energy_star_missing"] = esr.isna().astype(int)

    # Agrégats saisonniers de températures
    for s_name, cols in SEASON_MONTHS.items():
        present = [c for c in cols if c in out.columns]
        if present:
            out[s_name] = out[present].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        else:
            out[s_name] = np.nan

    out["temp_annual_range"] = out["summer_avg_temp"] - out["winter_avg_temp"]

    hdd = pd.to_numeric(out.get("heating_degree_days"), errors="coerce")
    cdd = pd.to_numeric(out.get("cooling_degree_days"), errors="coerce")
    out["hdd_cdd_ratio"] = hdd / (cdd + 1.0)

    selected = [c for c in CATEGORICAL_FEATURES + ENGINEERED_NUMERIC_FEATURES if c in out.columns]
    return out[selected]


def build_preprocessor(scale_numeric: bool = True):
    """Construit un ColumnTransformer scikit-learn sans fuite de données (fit uniquement sur train)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), ENGINEERED_NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
