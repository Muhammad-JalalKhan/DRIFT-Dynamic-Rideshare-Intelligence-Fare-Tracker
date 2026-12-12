---
title: DRIFT NYC Mobility Intelligence
sdk: docker
app_port: 7860
---

# DRIFT - Dynamic Rideshare Intelligence & Fare Tracker

End-to-end Knowledge Discovery in Databases (KDD) and rideshare analytics platform built on 2.83M NYC TLC Yellow Taxi trip records.

## Repository Structure

- Notebooks/ & src/ (Muhammad Jalal): Stages 1-4 DuckDB ingestion, cleaning, EDA, scaling & feature engineering
- 02_ml_modeling_anoushey/ (Anoushey Khushhal): Stage 5 FP-Growth rules, Isolation Forest anomaly detection, K-Means validation
- 03_product_ui_monis/ (Monis): Stage 6 Plotly Dash 4.5.1 Rider Quote & Fleet Intelligence web/mobile app
- data/ (Shared): Lightweight runtime artifacts (dashboard_sample.parquet, taxi_zone_lookup.json)
- Documentations/ & Tasks Assignments/ (Shared): KDD reports, proposal, role assignments, and peer reviews
- requirements.txt (Shared): Pinned Python dependencies (scikit-learn==1.6.1, dash==4.5.1)

## Quickstart Setup

The current app follows the three-view SaaS guide: **Rider Quote** (`/ride`),
**Driver Copilot** (`/driver`), and **System & Model Lab** (`/lab`). The root URL
opens Rider Quote; `/intelligence` and `/fraud-guard` remain aliases to the new views.

Use Python 3.11 (the Docker runtime) or 3.12 (CI) with `scikit-learn==1.6.1`.
Run `python 03_product_ui_monis/app.py`, then open http://localhost:7860.
For containers, run `docker compose up --build`. The image runs as UID 1000,
serves Gunicorn on port 7860, and excludes notebooks and parquet datasets.

All five analytical modules load once from root `models/` through
`src/drift_engine.py`. The fare and tip bundles were supplied separately; Isolation
Forest and the two FP-Growth JSON files match the modeling team's repository.
`zone_demand_clusters_bundle.pkl` replaces the old trip `kmeans_bundle.pkl`:
it contains four historical demand profiles and 253 zone assignments. Zones without
an assignment are shown in gray. `data/zones.csv` is a direct conversion of the
existing product taxi-zone lookup, retaining its centroids and airport flags.
The surge classifier is not loaded or displayed by the application.

Real demand mode reads only `data/dashboard_sample.parquet` or
`data/zone_hour_demand.parquet`. Neither has been supplied in this checkout, so the
app shows an explicit unavailable banner. Demo mode labels manually simulated
inputs; it never substitutes synthetic demand in Real mode. To add real dashboard
data to a container, mount the desired parquet file read-only into `/app/data/`.
Stage 7 charts can be added as `03_product_ui_monis/assets/stage7*.png`; until then,
the Model Lab displays an unavailable state rather than invented diagnostics.

Trip distance is a centroid approximation, duration is estimated, and day selection
is metadata only: the supplied fare/tip models use the training time categories
Night (00–05), Morning (06–11), Afternoon (12–16), Evening (17–23).
The P75 title “Fast Accept” is a tier name, not an acceptance-speed prediction.
FP-Growth recommendations are borough-level historical associations, not live
zone demand or profit guarantees. Model Lab reports the supplied metrics and actual
Isolation Forest scores; the stress scenarios do not force a desired verdict.

Verification from the repository root:

```sh
python -m unittest discover -s 03_product_ui_monis -p "test*.py" -v
```

The optional Selenium browser smoke check lives in
`03_product_ui_monis/tests/browser_smoke.py`; it needs Selenium, Chrome and a
running server on port 7860. No deployment is performed by these commands.

1. Clone repo: git clone https://github.com/Muhammad-JalalKhan/DRIFT-Dynamic-Rideshare-Intelligence-Fare-Tracker.git
2. Create venv & install: pip install -r requirements.txt
3. Run app: python 03_product_ui_monis/app.py
4. Full 123 MB dataset (model_ready_trips.parquet) is hosted externally on Google Drive.
