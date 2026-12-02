"""
DRIFT — High-Fare / Surge Tier Classification Service
Architecture Layer: Stage 5 ML Inference Adapter

Loads teammate's trained RandomForestClassifier bundle (surge_classifier_bundle.pkl)
to classify whether a planned trip falls into the High-Fare / Surge Tier ($19.80+)
based on distance, estimated duration, speed, airport status, time of day, and pickup borough.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any
import warnings
import joblib
import pandas as pd


@dataclass
class SurgeClassificationResult:
    is_available: bool
    is_high_fare: bool = False
    probability: float = 0.0
    fare_cutoff: float = 19.80
    label: str = "Standard Fare Tier"
    badge_color: str = "#10b981"
    model_name: Optional[str] = None
    metrics: Optional[Dict[str, Any]] = None
    message: str = ""


def _map_time_bucket(pickup_time: Optional[str]) -> str:
    """Maps HH:MM or label strings into Morning / Midday / Evening / Night."""
    if not pickup_time:
        return "Midday"
    t = str(pickup_time).strip().lower()
    if "morning" in t or t.startswith(("05:", "06:", "07:", "08:", "09:", "10:", "11:")):
        return "Morning"
    if "evening" in t or t.startswith(("16:", "17:", "18:", "19:", "20:")):
        return "Evening"
    if "night" in t or t.startswith(("21:", "22:", "23:", "00:", "01:", "02:", "03:", "04:")):
        return "Night"
    return "Midday"


class SurgeClassificationService:
    """Adapter for loading and querying surge_classifier_bundle.pkl."""

    def __init__(self, models_dir: Optional[str] = None):
        if models_dir is None:
            base_dir = Path(__file__).resolve().parent.parent
            self.models_dir = base_dir / "saved_models"
        else:
            self.models_dir = Path(models_dir)

        self.model = None
        self.features = []
        self.fare_cutoff = 19.80
        self.prob_threshold = 0.50
        self.model_name = "RandomForestClassifier"
        self.metrics = {}
        self._load_bundle()

    def _load_bundle(self) -> None:
        candidate_paths = [
            self.models_dir / "surge_classifier_bundle.pkl",
            self.models_dir.parent.parent / "02_ml_modeling_anoushey" / "saved_models" / "surge_classifier_bundle.pkl",
            Path("saved_models/surge_classifier_bundle.pkl"),
        ]
        found = next((p for p in candidate_paths if p.exists()), None)
        if not found:
            return

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                bundle = joblib.load(found)

            if isinstance(bundle, dict) and "model" in bundle:
                self.model = bundle["model"]
                self.features = bundle.get("features", [])
                self.fare_cutoff = float(bundle.get("fare_cutoff", 19.80))
                self.prob_threshold = float(bundle.get("prob_threshold", 0.50))
                self.model_name = bundle.get("model_name", "RandomForestClassifier")
                self.metrics = bundle.get("metrics", {})
        except Exception:
            self.model = None

    def is_ready(self) -> bool:
        return self.model is not None

    def classify_trip(
        self,
        trip_distance: float,
        duration_min: float,
        avg_speed_mph: float,
        is_airport: bool = False,
        pickup_time: Optional[str] = None,
        pickup_borough: Optional[str] = None
    ) -> SurgeClassificationResult:
        """Predicts whether a trip belongs to the High-Fare / Surge Tier."""
        if not self.is_ready():
            return SurgeClassificationResult(
                is_available=False,
                message="Surge classifier bundle not loaded."
            )

        time_bucket = _map_time_bucket(pickup_time)
        borough = str(pickup_borough or "Manhattan").strip()

        row = {
            "trip_distance": float(trip_distance),
            "duration_min": float(duration_min),
            "avg_speed_mph": float(avg_speed_mph),
            "is_airport": 1 if is_airport else 0,
            "time_of_day_Evening": 1 if time_bucket == "Evening" else 0,
            "time_of_day_Morning": 1 if time_bucket == "Morning" else 0,
            "time_of_day_Night": 1 if time_bucket == "Night" else 0,
            "PU_borough_Brooklyn": 1 if borough == "Brooklyn" else 0,
            "PU_borough_EWR": 1 if borough == "EWR" else 0,
            "PU_borough_Manhattan": 1 if borough == "Manhattan" else 0,
            "PU_borough_Queens": 1 if borough == "Queens" else 0,
            "PU_borough_Staten Island": 1 if borough == "Staten Island" else 0,
        }

        cols = self.features if self.features else list(row.keys())
        input_df = pd.DataFrame([{c: row.get(c, 0) for c in cols}])

        try:
            probs = self.model.predict_proba(input_df)[0]
            prob_high = float(probs[1]) if len(probs) > 1 else float(probs[0])
            is_high = prob_high >= self.prob_threshold
            return SurgeClassificationResult(
                is_available=True,
                is_high_fare=is_high,
                probability=prob_high,
                fare_cutoff=self.fare_cutoff,
                label=(f"High-Fare Tier (>${self.fare_cutoff:.0f})" if is_high else f"Standard Tier (<${self.fare_cutoff:.0f})"),
                badge_color="#f59e0b" if is_high else "#10b981",
                model_name=self.model_name,
                metrics=self.metrics,
                message=f"RandomForest Surge Classifier ({prob_high * 100:.1f}% high-fare probability)"
            )
        except Exception as e:
            return SurgeClassificationResult(
                is_available=False,
                message=f"Surge classification failed: {str(e)}"
            )


surge_service = SurgeClassificationService()
