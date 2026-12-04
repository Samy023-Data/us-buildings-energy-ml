"""Simulateur interactif Streamlit — Efficacité Énergétique, Explicabilité SHAP & Rénovation.

Lancement local :
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.serving_model import get_regional_summary, train_serving_bundle

st.set_page_config(
    page_title="US Buildings Energy ML & SHAP Simulator",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def load_bundle():
    return train_serving_bundle()


bundle = load_bundle()
metrics = bundle.metrics

st.title("⚡ US Buildings Energy ML — Prédiction, Explicabilité SHAP & Rénovation")
st.markdown(
    "Aide à la décision énergétique (jeu **Kaggle WiDS Datathon 2022**) : identifiez les facteurs "
    "déterminants de l'intensité énergétique (`site_eui`), expliquez chaque prédiction avec **SHAP** "
    "et simulez le gain d'une rénovation thermique."
)

tab1, tab2, tab3 = st.tabs([
    "🎛️ Simulateur & Explicabilité SHAP",
    "📊 Performances & SHAP Global",
    "🗺️ Stratégies Régionales & Saisonnières",
])

with tab1:
    st.sidebar.header("🏢 Caractéristiques du bâtiment")
    states = bundle.valid_categories.get("State_Factor", ["State_1", "State_2", "State_4", "State_8", "State_10", "State_11"])
    b_classes = bundle.valid_categories.get("building_class", ["Commercial", "Residential"])
    f_types = bundle.valid_categories.get("facility_type", ["Office_Uncategorized"])

    state = st.sidebar.selectbox("État (State_Factor)", states, index=min(2, len(states) - 1))
    b_class = st.sidebar.selectbox("Classe de bâtiment", b_classes)
    f_type = st.sidebar.selectbox("Type d'établissement", f_types)
    floor_area = st.sidebar.number_input("Superficie (sq ft)", min_value=1000, max_value=2000000, value=120000, step=10000)
    year_built = st.sidebar.slider("Année de construction", min_value=1900, max_value=2022, value=1978)
    has_esr = st.sidebar.checkbox("Certification Energy Star présente", value=True)
    esr = st.sidebar.slider("Energy Star Rating (0–100)", 1, 100, 45) if has_esr else None
    hdd = st.sidebar.slider("Degrés-jours de chauffage (HDD)", 500, 9000, 5400, step=100)
    cdd = st.sidebar.slider("Degrés-jours de climatisation (CDD)", 0, 3500, 780, step=50)

    profile = {
        "State_Factor": state,
        "building_class": b_class,
        "facility_type": f_type,
        "floor_area": float(floor_area),
        "year_built": int(year_built),
        "energy_star_rating": float(esr) if esr is not None else None,
        "heating_degree_days": float(hdd),
        "cooling_degree_days": float(cdd),
    }

    pred = bundle.predict_one(profile)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Intensité prédite (site_eui)", f"{pred['predicted_site_eui']:.1f} kBtu/ft²", f"{pred['delta_vs_median']:+.1f} vs médiane")
    c2.metric("Probabilité forte conso.", f"{pred['high_consumption_probability']*100:.1f} %")
    c3.metric("Niveau de risque énergétique", pred["risk_level"])
    c4.metric("Moteur ML", metrics["model_engine"], f"R² = {metrics['test_r2']:.3f}")

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Explicabilité locale (valeurs SHAP pour ce bâtiment)")
        if pred["local_shap_drivers"]:
            shap_df = pd.DataFrame(pred["local_shap_drivers"]).set_index("feature")
            st.caption("Impact positif (+) = augmente la consommation · Impact négatif (−) = réduit la consommation")
            st.bar_chart(shap_df)
        else:
            st.info("Installez `lightgbm` et `shap` pour afficher la décomposition SHAP locale.")
    with right:
        st.subheader("Plan d'actions recommandé")
        for act in pred["recommended_actions"]:
            st.markdown(f"- {act}")

    st.divider()
    st.subheader("🔧 Simulation What-If : impact d'un plan de rénovation")
    s1, s2 = st.columns(2)
    target_esr = s1.slider("Objectif Energy Star après travaux", 50, 100, 82)
    hdd_red = s2.slider("Gain d'isolation thermique (% réduction besoin chauffage)", 0, 40, 15)
    sim = bundle.simulate_renovation(profile, target_energy_star=float(target_esr), hdd_reduction_pct=float(hdd_red))

    r1, r2, r3 = st.columns(3)
    r1.metric("site_eui Avant travaux", f"{sim['before']['predicted_site_eui']:.1f} kBtu/ft²")
    r2.metric("site_eui Après travaux", f"{sim['after']['predicted_site_eui']:.1f} kBtu/ft²", f"{sim['delta_site_eui']:+.1f} kBtu/ft²")
    r3.metric("Économie énergétique estimée", f"{sim['energy_savings_pct']:.1f} %")

with tab2:
    st.subheader("Performance du modèle de serving (jeu Test, sans data leakage)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE (Test)", f"{metrics['test_rmse']:.2f}")
    m2.metric("MAE (Test)", f"{metrics['test_mae']:.2f}")
    m3.metric("R² (Test)", f"{metrics['test_r2']:.3f}")
    m4.metric("ROC-AUC Classification", f"{metrics['test_roc_auc']:.3f}")

    if bundle.global_shap:
        st.subheader("Importance globale des variables — Mean(|SHAP|) sur le jeu Test")
        g_df = pd.DataFrame(bundle.global_shap).set_index("feature")
        st.bar_chart(g_df)

with tab3:
    st.subheader("Priorités d'investissement par État et profil climatique")
    recs = get_regional_summary()
    recs_df = pd.DataFrame(recs)
    st.dataframe(recs_df, use_container_width=True, hide_index=True)
    st.bar_chart(recs_df.set_index("state")[["mean_site_eui"]])
