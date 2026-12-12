"""DRIFT three-view SaaS workspace and WSGI entry point."""
from pathlib import Path
import os
from dash import Dash, html, dcc, Input, Output
import dash_bootstrap_components as dbc
from pages.workspace import rider_page, driver_page, lab_page
from services.engine_service import engine

app = Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP],
           assets_folder=str(Path(__file__).parent / "assets"),
           title="DRIFT · NYC Mobility Intelligence", suppress_callback_exceptions=True,
           meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"},
                      {"name": "theme-color", "content": "#F8F9FA"}])
server = app.server


def build_navbar():
    return html.Header([
        dcc.Link([html.Strong("DRIFT"), html.Span(" · NYC Mobility Intelligence")], href="/", className="brand"),
        html.Nav([dcc.Link(label, href=path, id=f"nav-{key}") for key, label, path in [
            ("rider", "Rider Quote", "/ride"), ("driver", "Driver Copilot", "/driver"),
            ("lab", "System & Model Lab", "/lab")]], className="view-switcher", **{"aria-label": "Workspace views"}),
    ], className="topbar")


app.layout = html.Div([
    dcc.Location(id="url", refresh=False), build_navbar(),
    # Keep the current view painted while Dash computes its next result.
    html.Div(id="page-content"),
    html.Footer("DRIFT / NYC taxi decision support · Model estimates, not guaranteed quotes."),
])


@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def display_page(pathname):
    if pathname in ("/driver", "/intelligence"):
        return driver_page()
    if pathname in ("/lab", "/fraud-guard"):
        return lab_page()
    if pathname in ("/", "/ride", None):
        return rider_page()
    return html.Main([html.H1("Page not found"), dcc.Link("Return to Rider Quote", href="/ride")])


@app.callback(Output("nav-rider", "className"), Output("nav-driver", "className"), Output("nav-lab", "className"), Input("url", "pathname"))
def highlight_view(path):
    key = "driver" if path in ("/driver", "/intelligence") else "lab" if path in ("/lab", "/fraud-guard") else "rider"
    return tuple("active" if name == key else "" for name in ["rider", "driver", "lab"])


@app.callback(Output("data-status", "children"), Input("data-mode", "value"))
def show_data_status(mode):
    return engine.dashboard_data(mode)["message"]


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=os.environ.get("DRIFT_DEBUG") == "1")
