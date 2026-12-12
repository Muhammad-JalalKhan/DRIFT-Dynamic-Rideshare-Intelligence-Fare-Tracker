"""Single inference boundary for DRIFT. No network or training at application startup."""
from pathlib import Path
import json
import math
import warnings

import joblib
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def time_bucket(value):
    """Match the supplied training bins: 0–5, 6–11, 12–16, 17–23."""
    text = str("12:00" if value is None or value == "" else value).strip()
    labels = {"morning": "Morning", "midday": "Afternoon", "afternoon": "Afternoon",
              "evening": "Evening", "night": "Night"}
    if text.lower() in labels:
        return labels[text.lower()]
    hour = int(text.split(":")[0])
    if not 0 <= hour <= 23:
        raise ValueError("Hour must be between 0 and 23.")
    return "Night" if hour < 6 else "Morning" if hour < 12 else "Afternoon" if hour < 17 else "Evening"


class DriftInferenceEngine:
    FILES = {"fare": ["fare_regressor_bundle.pkl"], "tip": ["tip_classifier_bundle.joblib"],
             "clustering": ["zone_demand_clusters_bundle.pkl"],
             "rules": ["repositioning_rules.json", "surge_rules.json"],
             "anomaly": ["isoforest_bundle.pkl"]}
    SCENARIOS = {"normal": (2.5, 14.50, 12.0), "airport": (17.0, 70.0, 45.0),
                 "gouge": (1.0, 85.0, 6.0), "idle": (1.0, 85.0, 72.0)}

    def __init__(self, models_dir=None, data_dir=None):
        self.models_dir = Path(models_dir) if models_dir else ROOT / "models"
        self.data_dir = Path(data_dir) if data_dir else ROOT / "data"
        self.bundles, self.errors = {}, {}
        for module, names in self.FILES.items():
            try:
                values = []
                for name in names:
                    path = self.models_dir / name
                    if path.stat().st_size > 15 * 1024 * 1024:
                        raise ValueError("Artifact exceeds 15 MB")
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", sklearn.exceptions.InconsistentVersionWarning)
                        values.append(json.loads(path.read_text()) if path.suffix == ".json" else joblib.load(path))
                required = {"fare": ["model", "features"], "tip": ["pipeline", "num_cols", "cat_cols"],
                            "clustering": ["zone_assignments", "cluster_names"], "anomaly": ["model", "features", "threshold"]}
                if module != "rules":
                    for key in required[module]:
                        if key not in values[0]:
                            raise ValueError(f"Missing bundle key: {key}")
                elif not all(isinstance(value, list) for value in values):
                    raise ValueError("Rule artifacts must contain JSON arrays.")
                self.bundles[module] = values if module == "rules" else values[0]
                if module == "anomaly":
                    self.bundles[module]["model"].set_params(n_jobs=1)
            except Exception as exc:
                self.bundles.pop(module, None)
                self.errors[module] = str(exc)
        self.zones = {}
        zone_path = self.data_dir / "zones.csv"
        if zone_path.exists():
            records = pd.read_csv(zone_path).to_dict("records")
        else:
            lookup = ROOT / "03_product_ui_monis/data/taxi_zone_lookup.json"
            records = json.loads(lookup.read_text()) if lookup.exists() else []
        self.zones = {int(z["LocationID"]): z for z in records}

    def resolve_zone(self, value):
        try:
            zone = self.zones.get(int(value))
        except (ValueError, TypeError):
            zone = None
        if zone:
            return zone
        boroughs = {"manhattan": (40.7831, -73.9712), "brooklyn": (40.6782, -73.9442),
                    "queens": (40.7282, -73.7949), "bronx": (40.8448, -73.8648),
                    "staten island": (40.5795, -74.1502)}
        name = str(value).lower()
        if name in boroughs:
            lat, lon = boroughs[name]
            return {"LocationID": None, "Zone": name.title(), "Borough": name.title(),
                    "lat": lat, "lon": lon, "is_airport": False}
        raise ValueError("Select a valid pickup and drop-off zone.")

    def trip_features(self, pickup, dropoff, hour=12, passengers=1, day="Monday"):
        pu, do = self.resolve_zone(pickup), self.resolve_zone(dropoff)
        hour = int(str(hour).split(":")[0])
        bucket = time_bucket(hour)
        passengers = int(passengers)
        if not 1 <= passengers <= 6:
            raise ValueError("Passenger count must be between 1 and 6.")
        lat1, lat2 = math.radians(pu["lat"]), math.radians(do["lat"])
        dlat, dlon = lat2-lat1, math.radians(do["lon"]-pu["lon"])
        a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        distance = max(0.5, 3958.8 * 2 * math.asin(min(1, math.sqrt(a))))
        if pickup == dropoff:
            distance = 0.85
        speed = 10 if 7 <= hour <= 9 or 16 <= hour <= 19 else 20 if hour < 6 else 15
        duration = max(2, distance / speed * 60)
        features = {"trip_distance": round(distance, 2), "duration_min": round(duration, 1),
                    "avg_speed_mph": distance / duration * 60, "passenger_count": passengers,
                    "is_airport_trip": int(bool(pu.get("is_airport") or do.get("is_airport"))),
                    "PU_lat": pu["lat"], "PU_lon": pu["lon"], "DO_lat": do["lat"], "DO_lon": do["lon"],
                    "PU_borough": pu["Borough"], "DO_borough": do["Borough"], "time_of_day": bucket}
        return features, {"pickup": pu, "dropoff": do, "day": day, "hour": hour,
                          "hour_sin": math.sin(2*math.pi*hour/24), "hour_cos": math.cos(2*math.pi*hour/24)}

    @threadpool_limits.wrap(limits=1)
    def classify_tip(self, features):
        if "tip" not in self.bundles:
            return {"is_available": False, "message": "Tip model unavailable."}
        b = self.bundles["tip"]
        cols = b["num_cols"] + b["cat_cols"]
        for key in b["num_cols"]:
            if not math.isfinite(float(features[key])) or float(features[key]) <= 0:
                raise ValueError(f"{key} must be a positive finite number.")
        pipeline = b["pipeline"]
        classes = list(pipeline.classes_)
        probability = float(pipeline.predict_proba(pd.DataFrame([features])[cols])[0, classes.index(1)])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Tip model returned an invalid probability.")
        return {"is_available": True, "probability": probability, "is_generous_tip": probability >= .5,
                "label": "High Tip Potential (>20%)" if probability >= .5 else "Standard Tip Tier",
                "model_name": b.get("model_name", "HistGradientBoostingClassifier")}

    def classify_zone(self, location_id):
        if "clustering" not in self.bundles:
            return {"is_available": False, "message": "Zone clustering unavailable."}
        b = self.bundles["clustering"]
        for row in b["zone_assignments"]:
            if str(row["LocationID"]) == str(location_id):
                return {"is_available": True, **row}
        return {"is_available": False, "message": "No trained assignment for this zone."}

    def audit(self, distance, fare, duration):
        values = [float(distance), float(fare), float(duration)]
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Distance, fare and duration must be positive finite numbers.")
        if "anomaly" not in self.bundles:
            return {"is_available": False, "message": "Isolation Forest unavailable."}
        b = self.bundles["anomaly"]
        frame = pd.DataFrame([dict(zip(["trip_distance", "fare_amount", "duration_min"], values))])[b["features"]]
        model_input = frame if hasattr(b["model"], "feature_names_in_") else frame.to_numpy()
        score = -float(b["model"].score_samples(model_input)[0])
        threshold = float(b["threshold"])
        anomaly = score > threshold
        return {"is_available": True, "is_anomaly": anomaly, "score": score, "threshold": threshold,
                "score_direction": "higher_is_more_anomalous (negative score_samples)",
                "message": "Unusual fare or duration — review this offer." if anomaly else "Within the model's learned range.",
                "inputs": dict(zip(["trip_distance", "fare_amount", "duration_min"], values))}

    def matching_rules(self, features, kind=0):
        if "rules" not in self.bundles:
            return []
        tokens = {f"PU_borough_{features['PU_borough']}", f"DO_borough_{features['DO_borough']}",
                  f"time_of_day_{features['time_of_day']}"}
        if features["is_airport_trip"]:
            tokens.add("is_airport_trip")
        result = []
        for raw in self.bundles["rules"][kind]:
            antecedent = raw.get("antecedents", raw.get("antecedent", []))
            antecedent = [part.strip() for part in antecedent.split(" & ")] if isinstance(antecedent, str) else antecedent
            if set(antecedent).issubset(tokens):
                result.append({**raw, "antecedents": antecedent,
                               "consequents": raw.get("consequents", raw.get("consequent"))})
        return sorted(result, key=lambda r: float(r["lift"]), reverse=True)

    @threadpool_limits.wrap(limits=1)
    def quote_rider_trip(self, pickup, dropoff, hour=12, passengers=1, day="Monday", proposed_bid=None):
        try:
            features, context = self.trip_features(pickup, dropoff, hour, passengers, day)
            result = {"is_available": False, "features": features, "context": context,
                      "cluster": self.classify_zone(context["pickup"]["LocationID"]), "tip": self.classify_tip(features),
                      "rules": self.matching_rules(features), "price_rules": self.matching_rules(features, 1)}
            if "fare" not in self.bundles:
                return {**result, "message": "Fare model unavailable. No substitute estimate is shown."}
            b = self.bundles["fare"]
            frame = pd.DataFrame([features])[b["features"]]
            quantiles = b.get("quantile_models", {})
            values = [float(quantiles.get(q, b["model"]).predict(frame)[0]) for q in ["p25", "p50", "p75"]]
            if not all(math.isfinite(v) for v in values):
                raise ValueError("Fare model returned a non-finite value.")
            p25 = round(max(3, values[0]), 2)
            p50 = round(max(p25, values[1]), 2)
            p75 = round(max(p50, values[2]), 2)
            result.update(is_available=True, p25_fare=p25, p50_fare=p50, p75_fare=p75,
                          predicted_fare=p50, fare_range=(p25, p75), message="Trained quantile predictions")
            if proposed_bid is not None:
                result["audit"] = self.audit(features["trip_distance"], proposed_bid, features["duration_min"])
            return result
        except (ValueError, TypeError, KeyError) as exc:
            return {"is_available": False, "message": str(exc)}

    def evaluate_driver_offer(self, pickup, dropoff, offered_fare, hour=12, day="Monday"):
        result = self.quote_rider_trip(pickup, dropoff, hour, day=day, proposed_bid=offered_fare)
        if result["is_available"]:
            if offered_fare is None:
                return {"is_available": False, "message": "Enter an offered fare."}
            result["offer_delta"] = round(float(offered_fare) - result["p50_fare"], 2)
            # Repositioning begins at the drop-off, not the original pickup.
            next_features = dict(result["features"], PU_borough=result["features"]["DO_borough"])
            next_features["is_airport_trip"] = int(bool(result["context"]["dropoff"].get("is_airport")))
            result["repositioning"] = self.matching_rules(next_features)
        return result

    def run_stress_scenario(self, scenario):
        if scenario not in self.SCENARIOS:
            return {"is_available": False, "message": "Unknown stress scenario."}
        return {"scenario": scenario, **self.audit(*self.SCENARIOS[scenario])}

    def get_model_health(self):
        result = []
        for module, files in self.FILES.items():
            b = self.bundles.get(module, {})
            metrics = {k: b[k] for k in ["mae", "rmse", "r2", "cv_mae", "cv_r2", "cv_macro_f1_mean", "cv_pr_auc_mean", "temporal_ari", "temporal_nmi"] if isinstance(b, dict) and k in b}
            sizes = {name: (self.models_dir / name).stat().st_size if (self.models_dir / name).exists() else None for name in files}
            result.append({"module": module, "status": "ACTIVE" if module in self.bundles else "UNAVAILABLE",
                           "files": sizes, "size_ok": all(v is not None and v < 15*1024*1024 for v in sizes.values()),
                           "sklearn_version": b.get("sklearn_version", "not recorded") if isinstance(b, dict) else "not applicable",
                           "runtime_version": sklearn.__version__, "metrics": metrics, "error": self.errors.get(module)})
        return result

    def get_stage7_diagnostics(self):
        assets = ROOT / "03_product_ui_monis/assets"
        return [p.name for p in sorted(assets.glob("stage7*.png"))]

    def dashboard_data(self, mode="real"):
        if mode == "demo":
            return {"is_available": True, "mode": "demo", "message": "Demo mode: manually simulated trip inputs; no live demand is claimed."}
        for name in ["dashboard_sample.parquet", "zone_hour_demand.parquet"]:
            path = self.data_dir / name
            if path.exists():
                try:
                    frame = pd.read_parquet(path)
                    return {"is_available": True, "mode": "real", "rows": len(frame), "source": name,
                            "message": f"Real data: {len(frame):,} records from {name}."}
                except Exception as exc:
                    return {"is_available": False, "mode": "real", "message": f"Cannot read {name}: {exc}"}
        return {"is_available": False, "mode": "real", "message": "Real demand data is not connected. Quotes use trained models and your trip inputs. Historical zone profiles remain available."}


engine = DriftInferenceEngine()
