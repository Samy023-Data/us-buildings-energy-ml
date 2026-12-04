"""Configuration centralisée du projet de prédiction énergétique des bâtiments."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_TRAIN_CSV = PROJECT_ROOT / "data" / "raw" / "train.csv"
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample" / "wids_energy_sample.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@dataclass(frozen=True)
class ModelConfig:
    target_col: str = "site_eui"
    id_col: str = "id"
    random_state: int = 42
    test_size: float = 0.20
    cv_folds: int = 5
    reference_year: int = 2022


def resolve_dataset_path(explicit_path: Path | None = None) -> tuple[Path, str]:
    """Retourne le chemin du dataset à charger (Kaggle complet en priorité, sinon échantillon)."""
    if explicit_path is not None:
        return explicit_path, "custom"
    if RAW_TRAIN_CSV.exists():
        return RAW_TRAIN_CSV, "kaggle_full"
    return SAMPLE_CSV, "realistic_sample"
