"""Moteur de recommandations d'optimisation énergétique par État et par saison.

Traduit les résultats analytiques en priorités d'investissement concrètes
(isolation thermique, pompes à chaleur, climatisation performante, audits Energy Star)
selon le profil climatique et énergétique de chaque région.
"""

from __future__ import annotations

import statistics
from collections import defaultdict


def build_regional_recommendations(rows: list[dict]) -> list[dict]:
    """Agrège les indicateurs par État (`State_Factor`) et génère des actions ciblées."""
    by_state: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_state[r["State_Factor"]].append(r)

    recs = []
    for state, sub in sorted(by_state.items()):
        euis = [r["site_eui"] for r in sub if r.get("site_eui") is not None]
        winters = [r["winter_avg_temp"] for r in sub if r.get("winter_avg_temp") is not None]
        summers = [r["summer_avg_temp"] for r in sub if r.get("summer_avg_temp") is not None]
        esrs = [r["energy_star_rating"] for r in sub if r.get("energy_star_rating") is not None]
        miss_rate = sum(1 for r in sub if r.get("energy_star_missing") == 1) / len(sub)

        mean_eui = statistics.mean(euis) if euis else 0.0
        mean_winter = statistics.mean(winters) if winters else 40.0
        mean_summer = statistics.mean(summers) if summers else 75.0
        mean_esr = statistics.mean(esrs) if esrs else 50.0

        actions = []
        if mean_winter < 35.0:
            actions.append("Priorité Hiver : isolation thermique renforcée et déploiement de pompes à chaleur")
        if mean_summer > 79.0:
            actions.append("Priorité Été : modernisation CVC/climatisation haute efficacité et panneaux solaires")
        if mean_esr < 62.0 or miss_rate > 0.30:
            actions.append("Gouvernance : lancer des audits Energy Star ciblés sur les bâtiments non certifiés ou mal notés")
        if not actions:
            actions.append("Suivi saisonnier : maintenir les audits énergétiques préventifs et le pilotage CVC")

        recs.append({
            "state": state,
            "nb_buildings": len(sub),
            "mean_site_eui": round(mean_eui, 2),
            "mean_winter_temp_F": round(mean_winter, 1),
            "mean_summer_temp_F": round(mean_summer, 1),
            "mean_energy_star": round(mean_esr, 1),
            "energy_star_missing_pct": round(miss_rate * 100, 1),
            "recommended_actions": actions,
        })

    recs.sort(key=lambda item: item["mean_site_eui"], reverse=True)
    return recs
