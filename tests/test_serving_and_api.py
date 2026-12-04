import unittest


class TestServingAndFastAPI(unittest.TestCase):
    def test_serving_model_shap_and_renovation_simulator(self) -> None:
        try:
            from src.serving_model import train_serving_bundle
        except ImportError:
            self.skipTest("Dépendances ML (pandas/sklearn/lightgbm) non installées dans l'env CI minimal")

        bundle = train_serving_bundle()
        self.assertGreater(bundle.metrics["test_r2"], 0.60)
        self.assertGreater(bundle.metrics["test_roc_auc"], 0.80)

        sample = {
            "State_Factor": "State_4",
            "building_class": "Commercial",
            "facility_type": "Office_Uncategorized",
            "floor_area": 120000.0,
            "year_built": 1975,
            "energy_star_rating": 35.0,
            "heating_degree_days": 5800.0,
            "cooling_degree_days": 650.0,
        }
        pred = bundle.predict_one(sample)
        self.assertGreater(pred["predicted_site_eui"], 0)
        self.assertGreaterEqual(len(pred["recommended_actions"]), 1)

        # Une amélioration importante de l'Energy Star Rating doit réduire l'intensité énergétique prédite
        sim = bundle.simulate_renovation(sample, target_energy_star=90.0, hdd_reduction_pct=15.0)
        self.assertLess(sim["after"]["predicted_site_eui"], sim["before"]["predicted_site_eui"])
        self.assertGreater(sim["energy_savings_pct"], 0.0)

    def test_fastapi_endpoints_if_installed(self) -> None:
        try:
            from fastapi.testclient import TestClient
            from api.main import create_app
        except ImportError:
            self.skipTest("FastAPI ou dépendances ML non installés dans l'env CI minimal")

        app = create_app()
        client = TestClient(app)

        self.assertEqual(client.get("/health").status_code, 200)
        info = client.get("/api/v1/model/info")
        self.assertEqual(info.status_code, 200)
        self.assertIn("metrics", info.json())

        r_pred = client.post("/api/v1/predict", json={"State_Factor": "State_4", "energy_star_rating": 40.0})
        self.assertEqual(r_pred.status_code, 200)
        self.assertIn("predicted_site_eui", r_pred.json())

        r_sim = client.post(
            "/api/v1/simulate-renovation",
            json={"building": {"State_Factor": "State_4", "energy_star_rating": 35.0}, "target_energy_star": 88.0, "hdd_reduction_pct": 15.0},
        )
        self.assertEqual(r_sim.status_code, 200)
        self.assertGreater(r_sim.json()["energy_savings_pct"], 0)

        r_reg = client.get("/api/v1/regional-recommendations")
        self.assertEqual(r_reg.status_code, 200)
        self.assertEqual(r_reg.json()["count"], 7)


if __name__ == "__main__":
    unittest.main()
