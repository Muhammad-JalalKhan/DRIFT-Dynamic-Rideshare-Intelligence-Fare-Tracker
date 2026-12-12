# Current SaaS workspace

The active application follows the new three-view guide: Rider Quote (/ride), Driver Copilot (/driver), and System & Model Lab (/lab). Models now load from root models/ through src/drift_engine.py. The old trip clustering bundle has been replaced by zone_demand_clusters_bundle.pkl (four profiles, 253 assignments).

Run from the repository root: python 03_product_ui_monis/app.py, then open http://localhost:7860. Build containers from the repository root with docker compose up --build; both Dockerfile locations require the root build context. See the root README for model contracts, missing-data behavior, and verification commands.

The historical notes below describe the previous four-page implementation, whose helper functions remain for regression coverage. They do not describe the active navigation or model registry.

---

# DRIFT — Product UI & Live Beta (`03_product_ui_monis`)

Interactive Plotly Dash 4.5.1 web application for **DRIFT (Dynamic Rideshare Intelligence & Fare Tracker)**, built for DS-311 Data Mining (P11: NYC Mobility Pattern Miner).

## Features
- **Welcome Portal (`/`):** Glassmorphic overview with key dataset metrics and quick navigation.
- **DRIFT Ride (`/ride`):** 263 NYC TLC zone planner, interactive Carto-Dark map with route corridors, K-Means mobility archetype classification, and itemized TLC reference fare breakdown.
- **Receipt Fraud Guard (`/fraud-guard`):** Real-time fare anomaly auditing powered by trained Isolation Forest (`saved_models/isoforest_bundle.pkl`) with animated risk gauge and plain-English verdicts.
- **Intelligence Hub (`/intelligence`):** KDD analytics dashboard with Real Data vs. 500-trip Demo Mode, borough/time filters, and FP-Growth association rules.

## Run Locally
From the repository root:
```bash
pip install -r requirements.txt
python 03_product_ui_monis/app.py
```
Then open `http://127.0.0.1:8050/`.

## Run Automated Tests (Matches GitHub CI)
From the repository root:
```bash
python -m unittest discover -s 03_product_ui_monis -p "test*.py" -v
```

## Public Deployment (Hugging Face Spaces / Render)
- **Hugging Face Spaces (Docker SDK):** Upload/sync `03_product_ui_monis/` with the included `Dockerfile` and `requirements.txt` (exposes port `7860` via `gunicorn app:server`).
- **Render / Railway:** Point the root directory to `03_product_ui_monis`, build with `pip install -r requirements.txt`, and start with `gunicorn app:server --bind 0.0.0.0:$PORT`.
