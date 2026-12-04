#!/usr/bin/env python3
"""Exécuteur autonome (Python 3 stdlib) d'EDA, de baseline ML et de recommandations.

Permet d'exécuter instantanément sans dépendance externe :
1. Audit qualité & Feature Engineering (anomalies `year_built`, taux NaN `energy_star_rating`).
2. Corrélations de Pearson avec la cible `site_eui`.
3. Baseline de classification binaire (seuil médian strictement sur train) & régression linéaire simple.
4. Plan d'optimisation énergétique par État et par saison.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import resolve_dataset_path
from src.features import compute_row_features
from src.recommendations import build_regional_recommendations


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den else 0.0


def load_engineered_rows(csv_path: Path) -> tuple[list[dict], dict]:
    rows = []
    invalid_year_count = 0
    total_raw = 0
    with csv_path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            total_raw += 1
            try:
                target = float(raw["site_eui"])
            except (KeyError, ValueError):
                continue
            feats = compute_row_features(raw)
            if feats["building_age"] is None:
                invalid_year_count += 1
            feats["site_eui"] = target
            rows.append(feats)
    meta = {
        "total_rows": total_raw,
        "valid_target_rows": len(rows),
        "invalid_year_built_cleaned": invalid_year_count,
        "energy_star_missing_count": sum(1 for r in rows if r["energy_star_missing"] == 1),
    }
    return rows, meta


def run_simple_baseline(rows: list[dict], seed: int = 42) -> dict:
    """Évalue une régression OLS sur `energy_star_rating` + classification binaire (split 80/20 strict)."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    split = int(len(shuffled) * 0.8)
    train, test = shuffled[:split], shuffled[split:]

    train_esrs = [r["energy_star_rating"] for r in train if r["energy_star_rating"] is not None]
    esr_median = statistics.median(train_esrs)
    eui_median = statistics.median(r["site_eui"] for r in train)

    # Régression OLS simple y = a + b * esr_imputed sur train
    xs_tr = [r["energy_star_rating"] if r["energy_star_rating"] is not None else esr_median for r in train]
    ys_tr = [r["site_eui"] for r in train]
    mx, my = statistics.mean(xs_tr), statistics.mean(ys_tr)
    var_x = sum((x - mx) ** 2 for x in xs_tr)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs_tr, ys_tr)) / var_x if var_x else 0.0
    intercept = my - slope * mx

    sq_errs, abs_errs = [], []
    tp = tn = fp = fn = 0
    for r in test:
        x = r["energy_star_rating"] if r["energy_star_rating"] is not None else esr_median
        pred_eui = intercept + slope * x
        actual_eui = r["site_eui"]
        sq_errs.append((pred_eui - actual_eui) ** 2)
        abs_errs.append(abs(pred_eui - actual_eui))

        y_true = 1 if actual_eui > eui_median else 0
        y_pred = 1 if pred_eui > eui_median else 0
        if y_true == 1 and y_pred == 1: tp += 1
        elif y_true == 0 and y_pred == 0: tn += 1
        elif y_true == 0 and y_pred == 1: fp += 1
        else: fn += 1

    rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
    mae = sum(abs_errs) / len(abs_errs)
    acc = (tp + tn) / len(test)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    return {
        "train_size": len(train),
        "test_size": len(test),
        "train_median_site_eui": round(eui_median, 2),
        "baseline_ols_rmse": round(rmse, 2),
        "baseline_ols_mae": round(mae, 2),
        "baseline_clf_accuracy": round(acc, 4),
        "baseline_clf_f1": round(f1, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exécution locale autonome (EDA, corrélations, baseline, recommandations).")
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    csv_path, kind = resolve_dataset_path(args.csv)
    rows, meta = load_engineered_rows(csv_path)

    print(f"=== ANALYSE ÉNERGÉTIQUE BÂTIMENTS US ({kind} : {meta['valid_target_rows']} bâtiments) ===\n")
    print(f"Anomalies year_built nettoyées : {meta['invalid_year_built_cleaned']}")
    print(f"Valeurs manquantes energy_star : {meta['energy_star_missing_count']} ({meta['energy_star_missing_count']/len(rows)*100:.1f}%)")

    # Corrélations clés avec site_eui
    cand_cols = [
        "energy_star_rating", "heating_degree_days", "snowfall_inches",
        "winter_avg_temp", "summer_avg_temp", "temp_annual_range",
        "building_age", "log_floor_area", "cooling_degree_days",
    ]
    corrs = []
    for col in cand_cols:
        pairs = [(r[col], r["site_eui"]) for r in rows if r.get(col) is not None]
        corrs.append((col, pearson([a for a, _ in pairs], [b for _, b in pairs])))
    corrs.sort(key=lambda item: abs(item[1]), reverse=True)

    print("\n1. Corrélations de Pearson avec la cible `site_eui`")
    print("-" * 55)
    for col, r_val in corrs:
        print(f"  {col:<24} : r = {r_val:+.3f}")

    base = run_simple_baseline(rows)
    print("\n2. Baseline mono-variable (sans data leakage, split 80/20)")
    print("-" * 55)
    print(f"  Seuil médian train (site_eui) : {base['train_median_site_eui']}")
    print(f"  Régression OLS  -> RMSE = {base['baseline_ols_rmse']} | MAE = {base['baseline_ols_mae']}")
    print(f"  Classification  -> Accuracy = {base['baseline_clf_accuracy']*100:.1f}% | F1 = {base['baseline_clf_f1']*100:.1f}%")

    print("\n3. Recommandations d'optimisation par État (triées par consommation moyenne)")
    print("-" * 82)
    for rec in build_regional_recommendations(rows):
        print(
            f"  {rec['state']:<9} | n={rec['nb_buildings']:4d} | EUI moy={rec['mean_site_eui']:5.1f} "
            f"| Hiver={rec['mean_winter_temp_F']:4.1f}°F | Été={rec['mean_summer_temp_F']:4.1f}°F "
            f"| -> {rec['recommended_actions'][0]}"
        )


if __name__ == "__main__":
    main()
