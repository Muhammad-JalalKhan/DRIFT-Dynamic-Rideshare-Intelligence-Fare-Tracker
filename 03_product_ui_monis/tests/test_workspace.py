"""Model contracts and real Dash HTTP callback integration for the SaaS views."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import app
from services.engine_service import engine, DriftInferenceEngine, time_bucket
from pages.workspace import route_map


class ConstantModel:
    def __init__(self, value):
        self.value = value

    def predict(self, frame):
        return np.array([self.value])


class TestWorkspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.server.test_client()
        cls.client.get("/_dash-layout")

    def callback(self, output, inputs, changed=None):
        target, prop = output.rsplit(".", 1)
        response = self.client.post("/_dash-update-component", json={
            "output": output, "outputs": {"id": target, "property": prop},
            "inputs": [{"id": key.rsplit(".", 1)[0], "property": key.rsplit(".", 1)[1], "value": value} for key, value in inputs],
            "state": [], "changedPropIds": [changed or inputs[0][0]],
        })
        self.assertEqual(response.status_code, 200, response.data.decode()[:500])
        return response.get_json()["response"][target][prop]

    def test_three_routes_render_over_http(self):
        for path, expected in [("/ride", "Plan your ride."), ("/driver", "Understand an offer at a glance."), ("/lab", "Understand how DRIFT works.")]:
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
                result = self.callback("page-content.children", [("url.pathname", path)])
                self.assertIn(expected, json.dumps(result))

    def test_rider_and_driver_callbacks(self):
        rider = self.callback("rider-result.children", [("rider-pickup.value", 161), ("rider-dropoff.value", 132),
            ("rider-day.data", "Monday"), ("rider-hour.value", 12), ("rider-passengers.value", 1), ("rider-fare.value", 85)])
        text = json.dumps(rider)
        for label in ["Estimated fare", "Lower estimate", "Higher estimate", "How this estimate works", "Your offered price"]:
            self.assertIn(label, text)
        driver = self.callback("driver-result.children", [("driver-pickup.value", 161), ("driver-dropoff.value", 132),
            ("driver-fare.value", 65), ("driver-hour.value", 12), ("driver-day.data", "Monday")])
        text = json.dumps(driver)
        self.assertIn("Tip potential", text)
        self.assertIn("Typical fare estimate", text)
        self.assertIn("Why this suggestion?", text)
        self.assertIn("choroplethmap", text)
        self.assertNotIn("surge_classifier", text)

    def test_four_stress_scenarios_and_http_controls(self):
        for key, expected in [("normal", False), ("airport", False), ("gouge", True), ("idle", True)]:
            with self.subTest(key=key):
                result = engine.run_stress_scenario(key)
                self.assertTrue(result["is_available"])
                self.assertEqual(result["is_anomaly"], expected)
                response = self.callback("stress-result.children", [(f"stress-{k}.n_clicks", int(k == key)) for k in engine.SCENARIOS], f"stress-{key}.n_clicks")
                self.assertEqual(response["props"]["data-scenario"], key)
                self.assertIn("Worth a closer look" if expected else "No unusual pattern found", json.dumps(response))
                self.assertIn("Raw model response", json.dumps(response))
                self.assertIn(result["message"], json.dumps(response, ensure_ascii=False))

    def test_registry_uses_only_intended_models(self):
        health = engine.get_model_health()
        self.assertEqual(len(health), 5)
        self.assertTrue(all(r["status"] == "ACTIVE" and r["size_ok"] for r in health))
        self.assertNotIn("services.surge_service", sys.modules)
        self.assertIn("zone_demand_clusters_bundle.pkl", health[2]["files"])
        self.assertNotIn("kmeans_bundle.pkl", json.dumps(health))

    def test_lab_explains_status_and_keeps_technical_details_optional(self):
        response = self.callback("page-content.children", [("url.pathname", "/lab")])
        text = json.dumps(response)
        for label in ["1. See the models in action", "2. Try the price checker", "3. Check system status",
                      "5 of 5 features ready", "Saved rules (JSON)", "Why do destination patterns often say Manhattan?"]:
            self.assertIn(label, text)

        def components(node):
            if isinstance(node, dict):
                yield node
                for value in node.values():
                    yield from components(value)
            elif isinstance(node, list):
                for value in node:
                    yield from components(value)

        by_id = {node["props"].get("id"): node for node in components(response) if "props" in node}
        for component_id in ["lab-data-sources", "lab-technical-models", "lab-evaluation-charts"]:
            self.assertEqual(by_id[component_id]["type"], "Details")
            self.assertFalse(by_id[component_id]["props"].get("open", False))

    def test_rider_first_use_and_optional_price_check(self):
        inputs = [("rider-pickup.value", None), ("rider-dropoff.value", None), ("rider-day.data", "Monday"),
                  ("rider-hour.value", 12), ("rider-passengers.value", 1), ("rider-fare.value", None)]
        response = self.callback("rider-result.children", inputs)
        self.assertIn("Where would you like to go?", json.dumps(response))
        self.assertNotIn("Not available", json.dumps(response))
        inputs[0], inputs[1], inputs[-1] = ("rider-pickup.value", 161), ("rider-dropoff.value", 132), ("rider-fare.value", -1)
        response = self.callback("rider-result.children", inputs)
        self.assertIn("Estimated fare", json.dumps(response))
        self.assertIn("greater than $0", json.dumps(response))

    def test_rider_presets_swap_and_clear(self):
        from pages.workspace import change_rider_route
        for trigger, expected in [("rider-example-airport", (161, 132, None)),
                                  ("rider-example-city", (211, 61, None)),
                                  ("rider-swap", (132, 161, None)), ("rider-clear", (None, None, None))]:
            with self.subTest(trigger=trigger), patch("pages.workspace.ctx") as context:
                context.triggered_id = trigger
                self.assertEqual(change_rider_route(0, 0, 0, 0, 161, 132), expected)

    def test_driver_first_use_invalid_fares_and_clear(self):
        inputs = [("driver-pickup.value", None), ("driver-dropoff.value", None),
                  ("driver-fare.value", None), ("driver-hour.value", 12), ("driver-day.data", "Monday")]
        response = self.callback("driver-result.children", inputs)
        self.assertIn("Check an offer before you decide.", json.dumps(response))
        self.assertNotIn("Not available", json.dumps(response))
        inputs[0], inputs[1] = ("driver-pickup.value", 161), ("driver-dropoff.value", 132)
        for fare in [None, 0, -1, "invalid"]:
            with self.subTest(fare=fare):
                inputs[2] = ("driver-fare.value", fare)
                response = self.callback("driver-result.children", inputs)
                self.assertNotIn("Tip potential", json.dumps(response))
                self.assertIn("fare", json.dumps(response).lower())
        from pages.workspace import apply_preset
        with patch("pages.workspace.ctx") as context:
            context.triggered_id = "driver-clear"
            self.assertEqual(apply_preset(0, 0, 1), (None, None, None))

    def test_driver_explains_comparison_and_uses_dropoff_profile(self):
        result = engine.evaluate_driver_offer(211, 61, 18, 12, "Monday")
        response = self.callback("driver-result.children", [("driver-pickup.value", 211), ("driver-dropoff.value", 61),
            ("driver-fare.value", 18), ("driver-hour.value", 12), ("driver-day.data", "Monday")])
        text = json.dumps(response, ensure_ascii=False)
        direction = "above" if result["offer_delta"] > 0 else "below"
        self.assertIn(f"${abs(result['offer_delta']):.2f} {direction}", text)
        self.assertIn("not take-home pay", text)
        self.assertIn(engine.classify_zone(61)["cluster_name"].split(": ", 1)[-1], text)
        self.assertNotIn("OFFER VS. FAIR P50", text)

    def test_plain_language_model_examples_use_live_results(self):
        from pages.workspace import MODEL_EXAMPLES
        for key, example in MODEL_EXAMPLES.items():
            with self.subTest(example=key):
                response = self.callback("model-walkthrough-results.children", [("model-example.value", key)])
                cards = response[1]["props"]["children"]
                self.assertEqual(len(cards), 5)
                text = json.dumps(response, ensure_ascii=False)
                for label in ["Fare prediction", "Tip classification", "Zone-demand clustering", "FP-Growth association rules", "Isolation Forest"]:
                    self.assertIn(label, text)
                result = engine.evaluate_driver_offer(example["pickup"], example["dropoff"], example["fare"], hour=12)
                self.assertIn(f"Typical fare: ${result['p50_fare']:.2f}", text)
                verdict = "Worth reviewing" if result["audit"]["is_anomaly"] else "No unusual pattern detected"
                self.assertIn(verdict, text)
                self.assertIn("not live trip records", text)

    def test_zone_map_matches_bundle_and_missing_is_neutral(self):
        result = engine.quote_rider_trip(161, 132)
        trace = route_map(result, zones=True).figure.data[0]
        plotted = dict(zip(trace.locations, trace.z))
        rows = engine.bundles["clustering"]["zone_assignments"]
        self.assertEqual(len(rows), 253)
        self.assertEqual({r["cluster_id"] for r in rows}, {0, 1, 2, 3})
        for row in rows:
            if row["LocationID"] in plotted:
                self.assertEqual(plotted[row["LocationID"]], row["cluster_id"])
        assigned = {r["LocationID"] for r in rows}
        for location_id in set(plotted) - assigned:
            self.assertEqual(plotted[location_id], -1)
        self.assertFalse(engine.classify_zone(999999)["is_available"])

    def test_quantile_crossing_and_floor_are_corrected(self):
        bundle = dict(engine.bundles["fare"])
        for raw, expected in [((10, 7, 5), (10, 10, 10)), ((-2, 1, 2), (3, 3, 3))]:
            bundle["quantile_models"] = {k: ConstantModel(v) for k, v in zip(["p25", "p50", "p75"], raw)}
            with patch.dict(engine.bundles, {"fare": bundle}):
                result = engine.quote_rider_trip(161, 132)
            self.assertEqual(tuple(result[k] for k in ["p25_fare", "p50_fare", "p75_fare"]), expected)

    def test_time_bins_match_training_categories(self):
        for hour, expected in [(0, "Night"), (5, "Night"), (6, "Morning"), (11, "Morning"),
                               (12, "Afternoon"), (16, "Afternoon"), (17, "Evening"), (23, "Evening")]:
            self.assertEqual(time_bucket(hour), expected)
        self.assertEqual(time_bucket("Midday"), "Afternoon")

    def test_compound_rules_require_every_predicate(self):
        features, _ = engine.trip_features(161, 132, 12)
        rules = engine.matching_rules(features)
        target = ["PU_borough_Manhattan", "is_airport_trip"]
        self.assertTrue(any(r["antecedents"] == target for r in rules))
        features["is_airport_trip"] = 0
        self.assertFalse(any(r["antecedents"] == target for r in engine.matching_rules(features)))

    def test_invalid_inputs_and_missing_artifacts(self):
        for args in [(None, 132), (999999, 132), (161, 132, 24), (161, 132, 12, 0)]:
            self.assertFalse(engine.quote_rider_trip(*args)["is_available"])
        for bid in [-1, float("nan"), float("inf")]:
            self.assertFalse(engine.quote_rider_trip(161, 132, proposed_bid=bid)["is_available"])
        with tempfile.TemporaryDirectory() as folder:
            isolated = DriftInferenceEngine(folder, folder)
            self.assertFalse(isolated.quote_rider_trip(161, 132)["is_available"])
            self.assertTrue(all(row["status"] == "UNAVAILABLE" for row in isolated.get_model_health()))
            self.assertFalse(isolated.run_stress_scenario("gouge")["is_available"])

    def test_real_demo_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            isolated = DriftInferenceEngine(data_dir=folder)
            # An unrelated training dataset must never become the dashboard source.
            pd.DataFrame({"source": ["unrelated"]}).to_parquet(Path(folder) / "model_ready_trips.parquet")
            self.assertFalse(isolated.dashboard_data("real")["is_available"])
            self.assertEqual(isolated.dashboard_data("demo")["mode"], "demo")
            self.assertFalse(isolated.dashboard_data("real")["is_available"])
            pd.DataFrame({"fare_amount": [12, 18]}).to_parquet(Path(folder) / "dashboard_sample.parquet")
            actual = isolated.dashboard_data("real")
            self.assertEqual(actual["rows"], 2)
            self.assertEqual(actual["source"], "dashboard_sample.parquet")


if __name__ == "__main__":
    unittest.main()
