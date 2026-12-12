"""Import bridge for the repository's centralized inference engine."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.drift_engine import engine, DriftInferenceEngine, time_bucket
