"""API REST FastAPI — Prédiction de consommation énergétique (site_eui), SHAP & Rénovation.

Lancement local :
    uvicorn api.main:app --reload --port 8001
Swagger interactif :
    http://localhost:8001/docs
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.serving_model import EnergyModelBundle, get_regional_summary, train_serving_bundle


class BuildingInput(BaseModel):
    State_Factor: str = Field(default="State_4", description="Code État américain (ex: State_1, State_4)")
    building_class: str = Field(default="Commercial", description="Commercial ou Residential")
    facility_type: str = Field(default="Office_Uncategorized", description="Type d'établissement")
    floor_area: float = Field(default=120000.0, gt=0, description="Superficie au sol (sq ft)")
    year_built: int | None = Field(default=1978, description="Année de construction")
    energy_star_rating: float | None = Field(default=45.0, ge=0, le=100, description="Score Energy Star (0–100)")
    heating_degree_days: float = Field(default=5400.0, ge=0, description="Degrés-jours de chauffage (HDD)")
    cooling_degree_days: float = Field(default=780.0, ge=0, description="Degrés-jours de climatisation (CDD)")
    snowfall_inches: float = Field(default=28.0, ge=0)
    precipitation_inches: float = Field(default=40.0, ge=0)
    days_below_30F: float = Field(default=42.0, ge=0)
    days_above_80F: float = Field(default=38.0, ge=0)
    ELEVATION: float = Field(default=120.0)


class RenovationSimulationInput(BaseModel):
    building: BuildingInput
    target_energy_star: float = Field(default=80.0, ge=1, le=100, description="Score Energy Star visé après rénovation")
    hdd_reduction_pct: float = Field(default=15.0, ge=0, le=50, description="Réduction estimée du besoin de chauffage (%)")


def create_app(csv_path: Path | None = None) -> FastAPI:
    bundle: EnergyModelBundle = train_serving_bundle(csv_path=csv_path)

    app = FastAPI(
        title="US Buildings Energy Efficiency ML & SHAP API",
        description=(
            "API ML de prédiction de l'intensité énergétique (site_eui), d'explicabilité locale SHAP "
            "et de simulation What-If d'investissements de rénovation énergétique (WiDS Datathon)."
        ),
        version="2.0.0",
    )

    @app.get("/health", tags=["System"])
    def health() -> dict:
        return {"status": "ok", "model_engine": bundle.metrics["model_engine"]}

    @app.get("/api/v1/model/info", tags=["Model & Explainability"])
    def model_info() -> dict:
        return {
            "metrics": bundle.metrics,
            "global_shap_top_features": bundle.global_shap,
            "valid_categories": bundle.valid_categories,
        }

    @app.post("/api/v1/predict", tags=["Inference"])
    def predict(payload: BuildingInput) -> dict:
        return bundle.predict_one(payload.model_dump())

    @app.post("/api/v1/simulate-renovation", tags=["What-If Simulator"])
    def simulate_renovation(payload: RenovationSimulationInput) -> dict:
        return bundle.simulate_renovation(
            profile=payload.building.model_dump(),
            target_energy_star=payload.target_energy_star,
            hdd_reduction_pct=payload.hdd_reduction_pct,
        )

    @app.get("/api/v1/regional-recommendations", tags=["Decision Support"])
    def regional_recommendations() -> dict:
        recs = get_regional_summary(csv_path=bundle.dataset_path)
        return {"count": len(recs), "states": recs}

    return app


app = create_app()
