"""Compatibility adapter for the centralized quantile inference engine."""
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple
from services.engine_service import engine, DriftInferenceEngine


@dataclass
class PredictionResult:
    is_available: bool
    status_code: str
    message: str
    predicted_fare: Optional[float] = None
    currency: str = "USD"
    fare_range: Optional[Tuple[float, float]] = None
    model_version: Optional[str] = None
    features_used: Optional[Dict[str, Any]] = None
    cluster_info: Optional[Dict[str, Any]] = None
    baseline_estimate: Optional[float] = None
    p25_fare: Optional[float] = None
    p50_fare: Optional[float] = None
    p75_fare: Optional[float] = None


class FarePredictionService:
    def __init__(self, models_dir=None):
        self.engine = engine if models_dir is None else DriftInferenceEngine(models_dir)
        bundle = self.engine.bundles.get("fare", {})
        self.model = bundle.get("model")
        self.quantile_models = bundle.get("quantile_models", {})

    def is_model_ready(self):
        return self.model is not None

    def predict_fare(self, pickup_location, dropoff_location, pickup_date=None, pickup_time=None, passenger_count=1):
        if not pickup_location or not dropoff_location:
            return PredictionResult(False, "INCOMPLETE_SELECTION", "Select both pickup and drop-off.")
        result = self.engine.quote_rider_trip(pickup_location, dropoff_location,
            pickup_time or "12:00", passenger_count, pickup_date)
        features = result.get("features", {})
        cluster = result.get("cluster", {})
        info = {**cluster, "badge_color": "#D97706"}
        used = {**features, "pickup_location": str(pickup_location), "dropoff_location": str(dropoff_location),
                "passenger_count": passenger_count, "pickup_date": pickup_date, "pickup_time": pickup_time,
                "trip_distance_miles": features.get("trip_distance"), "duration_minutes": features.get("duration_min"),
                "is_airport": bool(features.get("is_airport_trip"))}
        return PredictionResult(is_available=result["is_available"],
            status_code="SUCCESS" if result["is_available"] else "INFERENCE_ERROR" if self.is_model_ready() else "MODEL_AWAITING_INTEGRATION",
            message=result["message"], features_used=used, cluster_info=info,
            model_version="HistGradientBoosting quantiles (sklearn 1.6.1)",
            **{k: result.get(k) for k in ["predicted_fare", "fare_range", "p25_fare", "p50_fare", "p75_fare"]})


fare_service = FarePredictionService()
