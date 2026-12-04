"""Générateur reproductible d'un échantillon réaliste calibré sur WiDS Datathon 2022.

Reproduit fidèlement la structure et les propriétés statistiques du jeu Kaggle :
- 7 États US (`State_1`, `State_2`, `State_4`, `State_6`, `State_8`, `State_10`, `State_11`),
- 2 classes (`Commercial`, `Residential`) et 8 types d'usage (`facility_type`),
- ~34 % de valeurs manquantes sur `energy_star_rating`,
- anomalies réalistes `year_built == 0` (~2 %) pour tester le pipeline de nettoyage,
- forte corrélation négative `energy_star_rating` vs `site_eui` (r ≈ -0.51) et effets saisonniers.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path

from src.config import SAMPLE_CSV

STATE_PROFILES = {
    # (weight, winter_base_F, summer_base_F, snowfall_base, state_eui_bias)
    "State_6":  (0.42, 33.0, 75.0, 28.0,  2.0),
    "State_1":  (0.14, 51.5, 81.5,  1.5,  6.0),
    "State_2":  (0.13, 47.0, 84.5,  2.5,  4.0),
    "State_4":  (0.11, 25.5, 72.0, 48.0,  9.0),
    "State_8":  (0.10, 29.0, 79.5, 36.0,  7.0),
    "State_11": (0.07, 42.0, 74.0, 12.0, -4.0),
    "State_10": (0.03, 46.0, 71.0,  5.0, -8.0),
}

FACILITY_PROFILES = [
    # (facility_type, building_class, weight, eui_shift)
    ("Multifamily_Uncategorized", "Residential", 0.36, -6.0),
    ("Office_Uncategorized",      "Commercial",  0.22,  8.0),
    ("Education_Other_classroom", "Commercial",  0.12,  3.0),
    ("Warehouse_Uncategorized",   "Commercial",  0.10, -28.0),
    ("Retail_Uncategorized",      "Commercial",  0.08,  14.0),
    ("Lodging_Hotel",             "Commercial",  0.05,  24.0),
    ("Health_Care_Inpatient",     "Commercial",  0.04,  85.0),
    ("Data_Center",               "Commercial",  0.03, 145.0),
]

MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
# Courbe saisonnière normalisée (0 = creux hiver, 1 = pic été)
SEASONAL_CURVE = [0.00, 0.06, 0.22, 0.42, 0.65, 0.86, 1.00, 0.96, 0.78, 0.52, 0.28, 0.08]


def generate_sample_dataset(output_path: Path = SAMPLE_CSV, n_rows: int = 2000, seed: int = 42) -> Path:
    rng = random.Random(seed)
    states = list(STATE_PROFILES.keys())
    state_weights = [STATE_PROFILES[s][0] for s in states]
    fac_weights = [f[2] for f in FACILITY_PROFILES]

    fieldnames = [
        "id", "Year_Factor", "State_Factor", "building_class", "facility_type",
        "floor_area", "year_built", "energy_star_rating", "ELEVATION",
        *[f"{m}_avg_temp" for m in MONTHS],
        "january_min_temp", "july_max_temp",
        "cooling_degree_days", "heating_degree_days",
        "precipitation_inches", "snowfall_inches", "days_below_30F", "days_above_80F",
        "avg_temp", "days_with_fog", "site_eui",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row_id in range(1, n_rows + 1):
            year_factor = rng.randint(1, 6)
            state = rng.choices(states, weights=state_weights, k=1)[0]
            _, w_base, s_base, snow_base, state_bias = STATE_PROFILES[state]
            fac_type, b_class, _, fac_shift = rng.choices(FACILITY_PROFILES, weights=fac_weights, k=1)[0]

            # Superficie asymétrique (log-normale, médiane ~91 000 sq ft)
            floor_area = round(min(2_500_000.0, max(5_000.0, math.exp(rng.gauss(11.42, 0.85)))), 1)

            # Année de construction avec ~2% d'anomalies (0 ou 1500) comme dans WiDS 2022
            anomaly_roll = rng.random()
            if anomaly_roll < 0.015:
                year_built = 0
                eff_age = 55
            elif anomaly_roll < 0.020:
                year_built = 1500
                eff_age = 55
            else:
                year_built = int(min(2016, max(1890, round(rng.gauss(1955, 28)))))
                eff_age = max(1, 2022 - year_built)

            # Températures mensuelles réalistes
            year_cold_shock = -4.5 if year_factor == 5 else rng.gauss(0.0, 1.5)
            month_temps = {}
            for m, frac in zip(MONTHS, SEASONAL_CURVE):
                base = w_base + (s_base - w_base) * frac
                if m == "february" and year_factor == 5:
                    base += year_cold_shock
                month_temps[f"{m}_avg_temp"] = round(base + rng.gauss(0.0, 2.2), 2)

            jan_avg = month_temps["january_avg_temp"]
            jul_avg = month_temps["july_avg_temp"]
            jan_min = round(jan_avg - abs(rng.gauss(14.0, 4.0)), 2)
            jul_max = round(jul_avg + abs(rng.gauss(15.0, 4.0)), 2)
            avg_temp = round(sum(month_temps.values()) / 12.0, 2)

            hdd = int(max(100, round((65.0 - min(62.0, w_base)) * 165 + rng.gauss(0, 350))))
            cdd = int(max(50, round(max(0.0, s_base - 65.0) * 115 + rng.gauss(0, 180))))
            snowfall = round(max(0.0, snow_base + rng.gauss(0.0, max(2.0, snow_base * 0.25))), 1)
            precip = round(max(8.0, rng.gauss(40.0, 11.0)), 1)
            days_below_30 = int(max(0, round((40.0 - jan_avg) * 2.4 + rng.gauss(0, 6))))
            days_above_80 = int(max(0, round((jul_avg - 66.0) * 4.5 + rng.gauss(0, 8))))
            elevation = round(max(3.0, rng.gauss(45.0, 35.0)), 1)
            days_with_fog = "" if rng.random() < 0.58 else str(int(max(0, round(rng.gauss(95, 35)))))

            # Energy Star Rating (latent 1..100, ~34% de valeurs manquantes)
            latent_esr = min(100.0, max(1.0, round(rng.gauss(61.0, 26.0), 1)))
            esr_missing = rng.random() < 0.34
            esr_str = "" if esr_missing else str(int(round(latent_esr)))

            # Génération de la cible site_eui (corrélation ~ -0.51 avec energy_star_rating)
            site_eui = (
                96.0
                - 0.85 * latent_esr
                + 0.0040 * hdd
                + 0.0032 * cdd
                + 0.15 * snowfall
                + 0.10 * eff_age
                + 1.5 * math.log1p(floor_area / 10_000.0)
                + fac_shift * 0.75
                + state_bias
                + (8.0 if esr_missing else 0.0)
                + rng.gauss(0.0, 15.0)
            )
            site_eui = round(min(950.0, max(8.0, site_eui)), 2)

            row = {
                "id": row_id,
                "Year_Factor": year_factor,
                "State_Factor": state,
                "building_class": b_class,
                "facility_type": fac_type,
                "floor_area": floor_area,
                "year_built": year_built,
                "energy_star_rating": esr_str,
                "ELEVATION": elevation,
                **month_temps,
                "january_min_temp": jan_min,
                "july_max_temp": jul_max,
                "cooling_degree_days": cdd,
                "heating_degree_days": hdd,
                "precipitation_inches": precip,
                "snowfall_inches": snowfall,
                "days_below_30F": days_below_30,
                "days_above_80F": days_above_80,
                "avg_temp": avg_temp,
                "days_with_fog": days_with_fog,
                "site_eui": site_eui,
            }
            writer.writerow(row)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Génère un échantillon réaliste calibré sur WiDS 2022.")
    parser.add_argument("--output", type=Path, default=SAMPLE_CSV)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = generate_sample_dataset(args.output, n_rows=args.rows, seed=args.seed)
    print(f"Échantillon réaliste généré : {out} ({args.rows} bâtiments)")


if __name__ == "__main__":
    main()
