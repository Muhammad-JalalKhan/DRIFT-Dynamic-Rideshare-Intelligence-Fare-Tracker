"""Zone demand assignment adapter for the centralized model registry."""
from dataclasses import dataclass
from typing import Optional
from services.engine_service import engine, DriftInferenceEngine


@dataclass
class ClusterResult:
    is_available: bool
    status_code: str
    message: str
    cluster_id: Optional[int] = None
    cluster_name: Optional[str] = None
    badge_color: str = "#D97706"
    icon: str = "bi-geo-alt"
    description: Optional[str] = None
    total_pickups: Optional[int] = None


class ClusteringService:
    def __init__(self, models_dir=None):
        self.engine = engine if models_dir is None else DriftInferenceEngine(models_dir)

    def is_ready(self):
        return "clustering" in self.engine.bundles

    def classify_zone(self, location_id):
        row = self.engine.classify_zone(location_id)
        return ClusterResult(row["is_available"], "SUCCESS" if row["is_available"] else "UNAVAILABLE",
            row.get("message", "Historical zone assignment"), cluster_id=row.get("cluster_id"),
            cluster_name=row.get("cluster_name"), total_pickups=row.get("total_pickups"))


clustering_service = ClusteringService()
