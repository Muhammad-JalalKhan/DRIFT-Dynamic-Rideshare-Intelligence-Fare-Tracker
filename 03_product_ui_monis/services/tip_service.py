"""Tip classifier adapter; model loading and inference belong to drift_engine."""
from dataclasses import dataclass
from typing import Optional
from services.engine_service import engine, DriftInferenceEngine, time_bucket


@dataclass
class TipClassificationResult:
    is_available: bool
    is_generous_tip: bool = False
    probability: Optional[float] = None
    label: str = "Tip model unavailable"
    badge_color: str = "#475569"
    model_name: Optional[str] = None
    message: str = ""


class TipClassificationService:
    def __init__(self, models_dir=None):
        self.engine = engine if models_dir is None else DriftInferenceEngine(models_dir)
        self.pipeline = self.engine.bundles.get("tip", {}).get("pipeline")

    def classify_trip(self, trip_distance, duration_min, avg_speed_mph, passenger_count,
                      pickup_time, pickup_borough, dropoff_borough):
        try:
            result = self.engine.classify_tip({"trip_distance": trip_distance, "duration_min": duration_min,
                "avg_speed_mph": avg_speed_mph, "passenger_count": passenger_count,
                "time_of_day": time_bucket(pickup_time), "PU_borough": pickup_borough,
                "DO_borough": dropoff_borough})
            return TipClassificationResult(**result, badge_color="#065F46" if result.get("is_generous_tip") else "#475569")
        except (ValueError, TypeError, KeyError) as exc:
            return TipClassificationResult(False, message=str(exc))


tip_service = TipClassificationService()
