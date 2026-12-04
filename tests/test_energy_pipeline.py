import tempfile
import unittest
from pathlib import Path

from src.data_generator import generate_sample_dataset
from src.features import clean_year_built, compute_row_features
from src.local_baseline import load_engineered_rows, pearson, run_simple_baseline
from src.recommendations import build_regional_recommendations

SAMPLE_CSV = Path(__file__).resolve().parent.parent / "data" / "sample" / "wids_energy_sample.csv"


class TestEnergyEfficiencyPipeline(unittest.TestCase):
    def test_clean_year_built_filters_anomalies(self) -> None:
        self.assertIsNone(clean_year_built(0))
        self.assertIsNone(clean_year_built(1500))
        self.assertIsNone(clean_year_built(2099))
        self.assertIsNone(clean_year_built(""))
        self.assertEqual(clean_year_built(1955), 1955.0)

    def test_feature_engineering_row(self) -> None:
        sample_row = {
            "State_Factor": "State_4",
            "building_class": "Commercial",
            "facility_type": "Office_Uncategorized",
            "floor_area": "100000",
            "year_built": "1972",
            "energy_star_rating": "",
            "december_avg_temp": "26",
            "january_avg_temp": "24",
            "february_avg_temp": "28",
            "june_avg_temp": "70",
            "july_avg_temp": "76",
            "august_avg_temp": "74",
            "heating_degree_days": "6000",
            "cooling_degree_days": "499",
        }
        feats = compute_row_features(sample_row, reference_year=2022)
        self.assertEqual(feats["building_age"], 50.0)
        self.assertEqual(feats["energy_star_missing"], 1)
        self.assertIsNone(feats["energy_star_rating"])
        self.assertAlmostEqual(feats["winter_avg_temp"], 26.0, places=2)
        self.assertAlmostEqual(feats["summer_avg_temp"], 73.333, places=2)
        self.assertAlmostEqual(feats["temp_annual_range"], 73.333 - 26.0, places=2)
        self.assertAlmostEqual(feats["hdd_cdd_ratio"], 12.0, places=4)

    def test_sample_dataset_properties_and_baseline(self) -> None:
        rows, meta = load_engineered_rows(SAMPLE_CSV)
        self.assertEqual(meta["valid_target_rows"], 2000)
        self.assertGreater(meta["invalid_year_built_cleaned"], 10)
        self.assertGreater(meta["energy_star_missing_count"], 500)

        # Vérifie la relation métier clé : corrélation négative forte Energy Star vs site_eui
        pairs = [(r["energy_star_rating"], r["site_eui"]) for r in rows if r["energy_star_rating"] is not None]
        r_esr = pearson([a for a, _ in pairs], [b for _, b in pairs])
        self.assertLess(r_esr, -0.35)

        base = run_simple_baseline(rows)
        self.assertGreater(base["baseline_clf_accuracy"], 0.65)
        self.assertGreater(base["baseline_clf_f1"], 0.65)

        recs = build_regional_recommendations(rows)
        self.assertEqual(len(recs), 7)
        self.assertTrue(all(len(r["recommended_actions"]) >= 1 for r in recs))

    def test_generator_reproducibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = generate_sample_dataset(Path(tmp) / "a.csv", n_rows=100, seed=123)
            p2 = generate_sample_dataset(Path(tmp) / "b.csv", n_rows=100, seed=123)
            self.assertEqual(p1.read_text(encoding="utf-8"), p2.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
