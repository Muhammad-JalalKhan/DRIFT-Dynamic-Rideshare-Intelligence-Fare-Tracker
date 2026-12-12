"""Three-view Dash workspace. All inference is delegated to the engine service."""
import json
import math
from pathlib import Path

from dash import html, dcc, callback, Input, Output, State, ctx
import plotly.graph_objects as go
from services.engine_service import engine, ROOT


def panel(children, class_name=""):
    return html.Div(children, className=f"panel {class_name}")


def pill(text, tone="neutral"):
    return html.Span(text, className=f"status-pill {tone}")


def empty(message):
    return panel([html.H3("Not available"), html.P(message)], "empty-state")


def field(label, control):
    return html.Div([html.Label(label, htmlFor=getattr(control, "id", None)), control], className="field")


def options():
    return [{"label": f"{z['LocationID']} — {z['Zone']} ({z['Borough']})", "value": z["LocationID"]}
            for z in sorted(engine.zones.values(), key=lambda z: z["Zone"])]


def trip_controls(prefix, driver=False):
    return [
        field("Pickup zone", dcc.Dropdown(id=f"{prefix}-pickup", options=options(), value=161, clearable=False)),
        field("Drop-off zone", dcc.Dropdown(id=f"{prefix}-dropoff", options=options(), value=132, clearable=False)),
        field("Day", dcc.Dropdown(id=f"{prefix}-day", options=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], value="Monday", clearable=False)),
        field("Pickup hour · NYC local time", dcc.Slider(id=f"{prefix}-hour", min=0, max=23, step=1, value=12,
              marks={0: "00", 6: "06", 12: "12", 18: "18", 23: "23"}, tooltip={"placement": "bottom", "always_visible": True})),
        field("Offered fare ($)" if driver else "Proposed bid ($) · optional", dcc.Input(id=f"{prefix}-fare", type="number", min=.01, step=.01, debounce=.35, value=65 if driver else None, placeholder="Enter amount")),
    ]


def header(kicker, title, description):
    return html.Div([html.Div(kicker, className="eyebrow"), html.H1(title), html.P(description)], className="page-heading")


def rider_page():
    places = [{"label": f"{z['Zone']} ({z['Borough']})", "value": z["LocationID"]}
              for z in sorted(engine.zones.values(), key=lambda z: z["Zone"])]
    times = [{"label": f"{hour % 12 or 12}:00 {'AM' if hour < 12 else 'PM'}", "value": hour} for hour in range(24)]
    return html.Main([
        header("RIDER QUOTE", "Plan your ride.", "Know what to expect before you agree to a price."),
        html.Div([
            panel([html.H2("1. Choose your route"),
                   field("Where should the ride start?", dcc.Dropdown(id="rider-pickup", options=places, placeholder="Search a pickup area or airport", searchable=True)),
                   html.Button("Swap pickup and destination", id="rider-swap", n_clicks=0, className="secondary rider-swap"),
                   field("Where are you going?", dcc.Dropdown(id="rider-dropoff", options=places, placeholder="Search a destination", searchable=True)),
                   html.Div([
                       field("Pickup time", dcc.Dropdown(id="rider-hour", options=times, value=12, clearable=False)),
                       field("Passengers", dcc.Dropdown(id="rider-passengers", options=[{"label": f"{n} {'person' if n == 1 else 'people'}", "value": n} for n in range(1, 7)], value=1, clearable=False)),
                   ], className="rider-trip-options"),
                   dcc.Store(id="rider-day", data="Monday"),
                   html.P("Times are in New York local time. Your estimate updates automatically.", className="muted"),
                   html.A("View fare estimate", href="#rider-result", className="rider-view-estimate"),
                   html.Details([html.Summary("Already have a price? Check it here"),
                       html.P("Optional: enter the price you were offered to compare it with the estimate.", className="muted"),
                       field("Offered price ($)", dcc.Input(id="rider-fare", type="number", min=.01, step=.01, debounce=.35, placeholder="For example, 25.00")),
                   ], className="rider-price-check"),
                   html.Div([html.Span("Just exploring?", className="muted"),
                       html.Button("Midtown to JFK", id="rider-example-airport", n_clicks=0, className="secondary"),
                       html.Button("SoHo to Brooklyn", id="rider-example-city", n_clicks=0, className="secondary"),
                   ], className="rider-examples"),
                   html.Button("Clear route", id="rider-clear", n_clicks=0, className="rider-clear"),
            ], "control-rail"),
            html.Div(id="rider-result", children=rider_start_state(), className="decision-canvas", **{"aria-live": "polite"}),
        ], className="workspace-grid"),
    ], className="rider-page")


def rider_start_state(pickup=None):
    return panel([
        html.Div("YOUR FARE ESTIMATE", className="eyebrow"),
        html.H2("Now choose your destination." if pickup else "Where would you like to go?"),
        html.P("Select a pickup area and destination to see your estimated fare. You can also start with one of the example routes."),
        html.Ol([html.Li("Choose where your ride starts and ends."),
                 html.Li("See a typical fare and a lower-to-higher estimate."),
                 html.Li("Optionally check a price you have been offered.")]),
        html.Small("Estimates are based on NYC taxi trip data. This page does not book a ride."),
    ], "rider-welcome")


@callback(Output("rider-pickup", "value"), Output("rider-dropoff", "value"), Output("rider-fare", "value"),
          Input("rider-example-airport", "n_clicks"), Input("rider-example-city", "n_clicks"),
          Input("rider-swap", "n_clicks"), Input("rider-clear", "n_clicks"),
          State("rider-pickup", "value"), State("rider-dropoff", "value"), prevent_initial_call=True)
def change_rider_route(airport_clicks, city_clicks, swap_clicks, clear_clicks, pickup, dropoff):
    if ctx.triggered_id == "rider-example-airport":
        return 161, 132, None
    if ctx.triggered_id == "rider-example-city":
        return 211, 61, None
    if ctx.triggered_id == "rider-swap":
        return dropoff, pickup, None
    return None, None, None


def driver_page():
    places = [{"label": f"{z['Zone']} ({z['Borough']})", "value": z["LocationID"]}
              for z in sorted(engine.zones.values(), key=lambda z: z["Zone"])]
    times = [{"label": f"{hour % 12 or 12}:00 {'AM' if hour < 12 else 'PM'}", "value": hour} for hour in range(24)]
    return html.Main([
        header("DRIVER COPILOT", "Understand an offer at a glance.", "Enter the route and fare to compare the offer and plan what comes next."),
        html.Div([
            panel([html.H2("1. Enter the offer"),
                field("Where is the pickup?", dcc.Dropdown(id="driver-pickup", options=places, placeholder="Search a pickup area or airport", searchable=True)),
                field("Where is the passenger going?", dcc.Dropdown(id="driver-dropoff", options=places, placeholder="Search a destination", searchable=True)),
                field("Offered fare ($)", dcc.Input(id="driver-fare", type="number", min=.01, step=.01, debounce=.35, placeholder="For example, 25.00")),
                field("Pickup time", dcc.Dropdown(id="driver-hour", options=times, value=12, clearable=False)),
                dcc.Store(id="driver-day", data="Monday"),
                html.P("Times are in New York local time. The comparison updates automatically.", className="muted"),
                html.A("View offer comparison", href="#driver-result", className="rider-view-estimate"),
                html.Div([html.Span("Try an example offer", className="muted"),
                    html.Button("Midtown to JFK · $65", id="preset-airport", n_clicks=0, className="secondary"),
                    html.Button("SoHo to Brooklyn · $18", id="preset-city", n_clicks=0, className="secondary")], className="rider-examples"),
                html.Button("Clear offer", id="driver-clear", n_clicks=0, className="rider-clear"),
                html.P("You enter the offer manually. This page is not connected to a live dispatch feed.", className="muted driver-control-note"),
            ], "control-rail"),
            html.Div(id="driver-result", children=driver_start_state(), className="decision-canvas", **{"aria-live": "polite"}),
        ], className="workspace-grid"),
    ], className="driver-page")


def driver_start_state(message=None):
    return panel([html.Div("YOUR OFFER COMPARISON", className="eyebrow"),
        html.H2("Check an offer before you decide."),
        html.P(message or "Choose the pickup and destination, then enter the offered fare. Or start with an example offer."),
        html.Ol([html.Li("Compare the offered amount with a typical fare."),
                 html.Li("Check for unusual pricing and see tip potential."),
                 html.Li("Explore historical trip patterns around your drop-off.")]),
        html.Small("Fare comparisons are estimates. They do not calculate your take-home pay or tell you to accept a trip."),
    ], "rider-welcome")


def health_table():
    rows = []
    labels = {"fare": "M1 · Quantile fare", "tip": "M2 · Tip generosity", "clustering": "M3 · Zone archetypes", "rules": "M4 · FP-Growth", "anomaly": "M5 · Isolation Forest"}
    for row in engine.get_model_health():
        sizes = [f"{v / 1024:.0f} KB" if v is not None else "Missing" for v in row["files"].values()]
        rows.append(html.Tr([html.Td(labels[row["module"]]), html.Td(pill(row["status"], "verified" if row["status"] == "ACTIVE" else "caution")),
                            html.Td(" / ".join(sizes), className="numeric"),
                            html.Td("Pass" if row["size_ok"] else "Fail"),
                            html.Td("Saved rules (JSON)" if row["module"] == "rules" else f"scikit-learn {row['sklearn_version']}", className="mono"),
                            html.Td(html.Details([html.Summary("Inspect"), html.Pre(json.dumps(row, indent=2, default=str))]))]))
    return panel([html.Div([html.H3("Model files and evaluation scores"), pill("5 analytical modules")], className="section-heading"),
                  html.P("Live artifact metadata. Metrics are shown only when recorded in the supplied bundle.", className="muted"),
                  html.Div(html.Table([html.Thead(html.Tr([html.Th(t) for t in ["Module", "Status", "Size", "<15 MB", "Format / version", "Metrics"]])), html.Tbody(rows)]), className="table-scroll")])


MODEL_EXAMPLES = {
    "city": {"label": "City trip · Midtown to East Village", "pickup": 161, "dropoff": 79, "fare": 14.50},
    "airport": {"label": "Airport trip · Midtown to JFK", "pickup": 161, "dropoff": 132, "fare": 65.00},
    "high_offer": {"label": "High-price offer · Midtown to East Village", "pickup": 161, "dropoff": 79, "fare": 85.00},
}


def model_walkthrough():
    return panel([
        html.H2("1. See the models in action"),
        html.P("Choose a sample trip. Each card shows a question the app answers and the result from its trained model."),
        field("Example trip", dcc.Dropdown(id="model-example", options=[
            {"label": example["label"], "value": key} for key, example in MODEL_EXAMPLES.items()
        ], value="city", clearable=False)),
        html.Div(id="model-walkthrough-results", **{"aria-live": "polite"}),
    ], "model-walkthrough")


def model_use_card(number, title, name, purpose, result, explanation, link, link_text):
    return html.Article([
        html.Div([html.Span(f"0{number}", className="model-number"), html.Span(name, className="muted")], className="model-card-heading"),
        html.H3(title), html.P(purpose, className="model-purpose"),
        html.Div(result, className="model-example-value numeric"),
        html.Details([html.Summary("What does this mean?"), html.P(explanation, className="muted")], className="lab-explanation"),
        dcc.Link(link_text, href=link, className="model-try-link") if not link.startswith("#") else html.A(link_text, href=link, className="model-try-link"),
    ], className="model-use-card")


@callback(Output("model-walkthrough-results", "children"), Input("model-example", "value"))
def explain_models(example_key):
    example = MODEL_EXAMPLES.get(example_key, MODEL_EXAMPLES["city"])
    result = engine.evaluate_driver_offer(example["pickup"], example["dropoff"], example["fare"], hour=12, day="Monday")
    if not result.get("is_available"):
        return empty(result.get("message", "The example could not be evaluated."))
    tip = result["tip"]
    zone = engine.resolve_zone(example["dropoff"])
    cluster = engine.classify_zone(example["dropoff"])
    rules = result.get("repositioning", [])
    audit = result.get("audit", {})
    if rules:
        rule = rules[0]
        destination = rule["consequents"]
        if isinstance(destination, list):
            destination = ", ".join(destination)
        destination = str(destination).replace("DO_borough_", "").replace("PU_borough_", "")
        rule_value = f"Historical destination pattern: {destination}"
        rule_explanation = (f"{rule['confidence']:.1%} of trips matching this rule ended there. "
                            f"Lift {rule['lift']:.2f}× compares that pattern with its overall frequency. "
                            "This is a borough-level pattern, not a promise of your next fare.")
    else:
        rule_value = "No matching historical pattern"
        rule_explanation = "There is no rule for this context, so the app does not invent a recommendation."
    tip_value = f"{tip['probability']:.1%} estimated chance" if tip.get("is_available") else "Tip model unavailable"
    if tip.get("is_available") and tip["probability"] > .999:
        tip_value = "Over 99.9% estimated chance"
    if tip.get("is_available") and tip["probability"] < .001:
        tip_value = "Under 0.1% estimated chance"
    cluster_value = cluster.get("cluster_name", "No assignment for this zone").split(": ", 1)[-1]
    audit_value = ("Worth reviewing" if audit.get("is_anomaly") else "No unusual pattern detected") if audit.get("is_available") else "Anomaly model unavailable"
    cards = [
        model_use_card(1, "What is a fair fare?", "Fare prediction", "Helps riders compare a low, typical and higher fare for the same trip.",
            f"Typical fare: ${result['p50_fare']:.2f}",
            f"Lower estimate: ${result['p25_fare']:.2f}. Higher estimate: ${result['p75_fare']:.2f}. These are estimated fare levels, not guaranteed prices.", "/ride", "Try your own trip"),
        model_use_card(2, "How likely is a generous tip?", "Tip classification", "Helps drivers estimate the chance of a tip above 20% of the total amount.",
            tip_value, "The model learned from credit-card trips. A probability describes a chance; it does not guarantee a tip.", "/driver", "Explore tip potential"),
        model_use_card(3, "What kind of pickup area is this?", "Zone-demand clustering", "Groups areas with similar historical pickup patterns, such as morning commuters or late-night activity.",
            cluster_value, f"Destination zone: {zone['Zone']}. This describes the area's historical pattern, not how busy it is right now.", "/driver", "Explore the zone map"),
        model_use_card(4, "Where did similar trips end?", "FP-Growth association rules", "Finds repeated destination patterns in past trips. It does not locate waiting passengers.",
            rule_value, rule_explanation, "/driver", "Explore destination patterns"),
        model_use_card(5, "Does this offer look unusual?", "Isolation Forest", "Checks whether the fare, distance and duration form an unusual combination.",
            pill(audit_value, "anomaly" if audit.get("is_anomaly") else "verified" if audit.get("is_available") else "neutral"),
            f"Checks the ${example['fare']:.2f} example offer. A flag means review the trip; it is not proof of fraud.", "#lab-stress-tests", "Try the price checker"),
    ]
    return [html.P(f"Example inputs: Monday, 12:00 NYC time, one passenger, offered fare ${example['fare']:.2f}. Distance and duration are estimated; these are not live trip records.", className="muted numeric"),
            html.Div(cards, className="model-guide-grid")]


SCENARIO_LABELS = {
    "normal": "City trip", "airport": "Airport trip",
    "gouge": "High price for a short trip", "idle": "Long wait on a short trip",
}


def lab_system_status():
    health = engine.get_model_health()
    ready = sum(row["status"] == "ACTIVE" for row in health)
    names = {"fare": ("Fare estimates", "Estimates a lower, typical and higher trip fare."),
             "tip": ("Tip potential", "Estimates the chance of a tip above 20%."),
             "clustering": ("Area profiles", "Groups areas by their past pickup patterns."),
             "rules": ("Destination patterns", "Applies saved FP-Growth rules to your trip context."),
             "anomaly": ("Price checker", "Checks for unusual fare, distance and time combinations.")}
    features = [html.Li([html.Div([html.Strong(names[row["module"]][0]), html.P(names[row["module"]][1], className="muted")]),
                        pill("Ready" if row["status"] == "ACTIVE" else "Unavailable", "verified" if row["status"] == "ACTIVE" else "caution")]) for row in health]
    figures = engine.get_stage7_diagnostics()
    return panel([
        html.Div([html.H2("3. Check system status"), pill(f"{ready} of {len(health)} features ready", "verified" if ready == len(health) else "caution")], className="section-heading"),
        html.P("Ready means the model or saved rules have loaded. It does not guarantee that every prediction is correct.", className="muted"),
        html.Ul(features, className="lab-feature-list"),
        html.Details([html.Summary("Data sources"),
            html.P("The examples above always use sample inputs and trained models. This setting checks the separate demand-data source.", className="muted"),
            html.Div([html.Label("Data source", htmlFor="data-mode"),
                dcc.RadioItems(id="data-mode", options=[{"label": "Real data", "value": "real"},
                    {"label": "Demo scenarios", "value": "demo"}], value="real", inline=True),
                html.Span(id="data-status", role="status")], className="data-toolbar"),
        ], id="lab-data-sources", className="lab-advanced"),
        html.Details([html.Summary("Model files and evaluation scores"), health_table()], id="lab-technical-models", className="lab-advanced"),
        html.Details([html.Summary("Evaluation charts"), *([html.Img(src=f"/assets/{name}", alt=name, className="diagnostic-image") for name in figures] if figures else [html.P("No evaluation charts have been supplied yet.", className="muted")])], id="lab-evaluation-charts", className="lab-advanced"),
    ])


def lab_common_questions():
    return panel([
        html.H2("A few things worth knowing"),
        html.Details([html.Summary("Why can the fare change with passenger count?"),
            html.P("Passenger count is one of the model's inputs. The estimate can change because of patterns in its training data; the app does not add a fixed charge per passenger. Driver Copilot currently assumes one passenger.")], className="lab-faq"),
        html.Details([html.Summary("What is tip potential based on?"),
            html.P("It uses distance, estimated trip time, average speed, passenger count, pickup and drop-off boroughs, and time of day. It estimates the chance that a tip exceeds 20% of the total amount. Changing only the offered fare does not change this estimate. The model learned from credit-card trips, and tips are not guaranteed.")], className="lab-faq"),
        html.Details([html.Summary("Why do destination patterns often say Manhattan?"),
            html.P("Most of the supplied destination rules point to Manhattan. A broad time-of-day rule can also match when there is no rule for a specific area. These are historical destination patterns, not a prediction of the best place to find your next passenger.")], className="lab-faq"),
        html.Details([html.Summary("Are these live trips or guaranteed prices?"),
            html.P("No. The examples use sample inputs and real trained-model outputs. Fare estimates come from NYC taxi data; they do not establish rideshare platform prices or acceptance rates. Distance and trip time are approximations, and area profiles describe historical activity rather than current demand. A price-check flag is a reason to review a trip, not proof of fraud.")], className="lab-faq"),
    ])


def lab_page():
    buttons = []
    for key, (distance, fare, duration) in engine.SCENARIOS.items():
        buttons.append(html.Button([html.Strong(SCENARIO_LABELS[key]),
            html.Span(f"${fare:.2f} · {distance:g} miles · {duration:g} minutes", className="muted numeric")],
            id=f"stress-{key}", n_clicks=0, className="secondary lab-scenario"))
    return html.Main([
        header("SYSTEM & MODEL LAB", "Understand how DRIFT works.", "Try a sample trip, see the results, and learn what the app can and cannot tell you."),
        html.Nav([html.A("See the models in action", href="#lab-examples"), html.A("Try the price checker", href="#lab-stress-tests"),
                  html.A("Check system status", href="#lab-system-status")], className="lab-shortcuts", **{"aria-label": "Jump to a lab section"}),
        html.Section(model_walkthrough(), id="lab-examples"),
        html.Section([
            panel([html.H2("2. Try the price checker"), html.P("Choose a sample receipt to check whether its price and trip time look unusual."),
                   *buttons, html.P("Each button runs the trained price checker. The result is not predetermined.", className="muted")], "control-rail stress-controls"),
            html.Div(id="stress-result", children=panel([html.H2("What will the checker notice?"),
                html.P("Choose a sample receipt. You will see the trip details and a simple explanation of the result."),
                html.Small("These are examples for learning, not actual receipts.")]), className="decision-canvas", **{"aria-live": "polite"}),
        ], className="workspace-grid lab-price-checker", id="lab-stress-tests"),
        html.Section(lab_system_status(), id="lab-system-status", className="lab-status-section"),
        lab_common_questions(),
    ], className="lab-page")


def route_map(result, zones=False):
    fig = go.Figure()
    if zones:
        path = ROOT / "data/taxi_zones.geojson"
        if path.exists():
            geo = json.loads(path.read_text())
            ids = [f["properties"]["LocationID"] for f in geo["features"]]
            assignments = {r["LocationID"]: r for r in engine.bundles.get("clustering", {}).get("zone_assignments", [])}
            colors = ["#E2E8F0", "#D97706", "#0284C7", "#059669", "#64748B"]
            scale = [[edge, color] for n, color in enumerate(colors) for edge in (n/5, (n+1)/5)]
            fig.add_trace(go.Choroplethmap(geojson=geo, locations=ids, featureidkey="properties.LocationID",
                z=[assignments.get(int(i), {}).get("cluster_id", -1) for i in ids], zmin=-1.5, zmax=3.5,
                colorscale=scale, showscale=False, marker_opacity=.6, marker_line_width=.5,
                text=[engine.zones.get(int(i), {}).get("Zone", str(i)) for i in ids],
                customdata=[[assignments.get(int(i), {}).get("cluster_name", "Unassigned"),
                             assignments.get(int(i), {}).get("total_pickups", "Not recorded")] for i in ids],
                hovertemplate="%{text}<br>%{customdata[0]}<br>Training pickups: %{customdata[1]}<extra></extra>"))
    context = result.get("context", {})
    if context:
        pu, do = context["pickup"], context["dropoff"]
        fig.add_trace(go.Scattermap(lat=[pu["lat"], do["lat"]], lon=[pu["lon"], do["lon"]], mode="lines+markers",
            marker={"size": 13, "color": ["#D97706", "#0F172A"]}, line={"width": 3, "color": "#D97706"},
            text=["Pickup: " + pu["Zone"], "Drop-off: " + do["Zone"]], hovertemplate="%{text}<extra></extra>"))
        center = {"lat": (pu["lat"] + do["lat"])/2, "lon": (pu["lon"] + do["lon"])/2}
    else:
        center = {"lat": 40.73, "lon": -73.94}
    fig.update_layout(map={"style": "carto-positron", "center": center, "zoom": 10}, height=380,
                      margin={"l": 0, "r": 0, "t": 0, "b": 0}, showlegend=False, uirevision="nyc")
    return dcc.Graph(figure=fig, config={"displayModeBar": False, "scrollZoom": False}, className="route-map")


def audit_card(audit):
    if not audit or not audit.get("is_available"):
        return empty((audit or {}).get("message", "Enter a bid to run the outlier check."))
    return panel([pill("Review suggested" if audit["is_anomaly"] else "Within learned range", "anomaly" if audit["is_anomaly"] else "verified"),
                  html.P(audit["message"]), html.Small("Model screening only; this is not a fraud determination.")])


def render_quote(result):
    if not result.get("is_available"):
        return empty(result.get("message", "Quote unavailable."))
    f = result["features"]
    context = result["context"]
    route = f"{context['pickup']['Zone']} → {context['dropoff']['Zone']}"
    price_check = None
    if "audit" in result:
        audit = result["audit"]
        if audit.get("is_available"):
            offered = audit["inputs"]["fare_amount"]
            difference = offered - result["p50_fare"]
            comparison = "This matches the typical estimate." if abs(difference) < .005 else f"This is ${abs(difference):.2f} {'above' if difference > 0 else 'below'} the typical estimate."
            price_check = panel([html.H2("Your offered price"), html.Div(f"${offered:.2f}", className="price numeric"),
                html.P(comparison, className="numeric"),
                pill("Take a closer look at this price" if audit["is_anomaly"] else "No unusual pricing pattern found", "caution" if audit["is_anomaly"] else "verified"),
                html.P("The check compares price, distance and trip time with historical trips. It does not prove that an offer is fair or fraudulent.", className="muted")])
        else:
            price_check = panel([html.H2("Price check"), html.P(audit.get("message", "Price check unavailable."))])
    return [panel([
                html.Div("2. YOUR FARE ESTIMATE", className="eyebrow"), html.H2(route),
                html.P("Estimated fare", className="rider-estimate-label"),
                html.Div([html.Strong(f"${result['p50_fare']:,.2f}", className="rider-main-price numeric"), html.Span("USD", className="muted")], className="rider-fare-line"),
                html.P("A typical price for this trip. Use it as a starting point when comparing offers."),
                html.Div([
                    html.Div([html.Span("Lower estimate"), html.Strong(f"${result['p25_fare']:.2f}", className="numeric")]),
                    html.Div([html.Span("Higher estimate"), html.Strong(f"${result['p75_fare']:.2f}", className="numeric")]),
                ], className="rider-fare-range"),
                html.P("Actual prices may differ. This is an estimate, not a booking or a guaranteed fare.", className="muted"),
            ], "rider-fare-summary"), price_check,
            panel([html.H2("Your route"), route_map(result),
                html.P("The line connects the two areas. It is not a driving route.", className="muted"),
                html.Details([html.Summary("How this estimate works"),
                    html.P(f"We use the route, pickup time and passenger count to estimate a fare from historical NYC taxi trips. This trip uses an approximate distance of {f['trip_distance']:.1f} miles and an estimated duration of {f['duration_min']:.0f} minutes.", className="numeric"),
                    html.P("Distance is measured between area centers, and trip time is estimated. Live traffic and rideshare platform prices are not included. The lower and higher figures describe the middle half of predicted fares; prices can fall outside them.", className="muted"),
                ], className="rider-estimate-details"),
            ])]


@callback(Output("rider-result", "children"), Input("rider-pickup", "value"), Input("rider-dropoff", "value"),
          Input("rider-day", "data"), Input("rider-hour", "value"), Input("rider-passengers", "value"), Input("rider-fare", "value"))
def update_rider(pickup, dropoff, day, hour, passengers, bid):
    if not pickup or not dropoff:
        return rider_start_state(pickup)
    result = engine.quote_rider_trip(pickup, dropoff, hour, passengers, day)
    if result.get("is_available") and bid is not None:
        try:
            features = result["features"]
            result["audit"] = engine.audit(features["trip_distance"], bid, features["duration_min"])
        except (ValueError, TypeError):
            result["audit"] = {"is_available": False, "message": "Enter an offered price greater than $0 to check it. Your fare estimate is shown above."}
    return render_quote(result)


@callback(Output("driver-pickup", "value"), Output("driver-dropoff", "value"), Output("driver-fare", "value"),
          Input("preset-airport", "n_clicks"), Input("preset-city", "n_clicks"), Input("driver-clear", "n_clicks"), prevent_initial_call=True)
def apply_preset(airport_clicks, city_clicks, clear_clicks=0):
    if ctx.triggered_id == "driver-clear":
        return None, None, None
    return (211, 61, 18) if ctx.triggered_id == "preset-city" else (161, 132, 65)


@callback(Output("driver-result", "children"), Input("driver-pickup", "value"), Input("driver-dropoff", "value"),
          Input("driver-fare", "value"), Input("driver-hour", "value"), Input("driver-day", "data"))
def update_driver(pickup, dropoff, fare, hour, day):
    if not pickup or not dropoff:
        return driver_start_state()
    if fare is None:
        return driver_start_state("Your route is selected. Add the offered fare to see the comparison.")
    try:
        fare = float(fare)
    except (ValueError, TypeError):
        return driver_start_state("Enter the offered fare as a number greater than $0.")
    if not math.isfinite(fare) or fare <= 0:
        return driver_start_state("Enter an offered fare greater than $0.")
    result = engine.evaluate_driver_offer(pickup, dropoff, fare, hour, day)
    if not result.get("is_available"):
        return empty(result.get("message", "Offer unavailable."))
    context = result["context"]
    delta = result["offer_delta"]
    difference = "This matches the typical fare estimate." if abs(delta) < .005 else f"This offer is ${abs(delta):.2f} {'above' if delta > 0 else 'below'} the typical fare estimate."
    comparison = panel([
        html.Div("2. COMPARE THE OFFER", className="eyebrow"),
        html.H2(f"{context['pickup']['Zone']} → {context['dropoff']['Zone']}"),
        html.Div([
            html.Div([html.Span("Offered fare"), html.Strong(f"${float(fare):,.2f}", className="numeric")]),
            html.Div([html.Span("Typical fare estimate"), html.Strong(f"${result['p50_fare']:,.2f}", className="numeric")]),
        ], className="driver-offer-amounts"),
        html.P(difference, className="driver-offer-difference numeric"),
        html.P("This compares trip fares, not take-home pay. Platform fees, fuel and other costs are not deducted; tips are not included in this comparison.", className="muted"),
        html.Details([html.Summary("How is the comparison made?"),
            html.P(f"The model estimates a typical NYC taxi fare for the selected route and time, assuming one passenger. Its lower and higher estimates are ${result['p25_fare']:.2f} and ${result['p75_fare']:.2f}.", className="muted numeric"),
            html.P("Distance and journey time are approximations, not live traffic. Travel to the pickup is not included. Actual prices may differ.", className="muted")], className="rider-estimate-details"),
    ], "driver-offer-summary")
    audit = result.get("audit", {})
    if audit.get("is_available"):
        price_check = panel([html.H2("Price check"),
            pill("Take a closer look at this offer" if audit["is_anomaly"] else "No unusual pricing pattern found", "caution" if audit["is_anomaly"] else "verified"),
            html.P("The fare, distance and time look unusual together." if audit["is_anomaly"] else "The fare, distance and time fit a pattern seen in the training data."),
            html.P("This is a review signal, not proof that an offer is fair or fraudulent.", className="muted")])
    else:
        price_check = panel([html.H2("Price check"), html.P("The price check is currently unavailable.")])
    tip = result["tip"]
    if tip.get("is_available"):
        probability = "Over 99.9%" if tip["probability"] > .999 else "Under 0.1%" if tip["probability"] < .001 else f"{tip['probability']:.1%}"
        tip_card = panel([html.H2("Tip potential"), html.Div(probability, className="driver-tip-value numeric"),
            html.P("Estimated chance of a tip above 20% of the total amount."),
            html.P("Based on credit-card trips. A tip is not guaranteed.", className="muted")])
    else:
        tip_card = panel([html.H2("Tip potential"), html.P("A tip estimate is currently unavailable.")])
    rules = result.get("repositioning", [])
    if rules:
        rule = rules[0]
        consequent = rule["consequents"]
        destination = (", ".join(consequent) if isinstance(consequent, list) else str(consequent)).replace("DO_borough_", "").replace("PU_borough_", "")
        matched = [f"trips starting in {item.removeprefix('PU_borough_')}" if item.startswith("PU_borough_") else f"{item.removeprefix('time_of_day_').lower()} trips" if item.startswith("time_of_day_") else "airport trips" if item == "is_airport_trip" else item for item in rule["antecedents"]]
        rule_card = panel([html.Div("3. AFTER DROP-OFF", className="eyebrow"), html.H2("A destination pattern to explore"),
            html.Div(destination, className="driver-destination"),
            html.P(f"{rule['confidence']:.1%} of historical trips matching this pattern ended in {destination}.", className="numeric"),
            html.P("This is a borough-level travel pattern. It does not show available passengers or guarantee another fare.", className="muted"),
            html.Details([html.Summary("Why this suggestion?"),
                html.P(f"Matched on: {', '.join(matched)}. The search uses your drop-off area where a rule supports it."),
                html.P(f"Confidence {rule['confidence']:.1%} is the share of matching trips. Lift {rule['lift']:.2f}× compares this destination's frequency with its overall frequency; values below 1 mean it is less common in this pattern.", className="muted numeric"),
            ], className="rider-estimate-details")])
    else:
        rule_card = panel([html.Div("3. AFTER DROP-OFF", className="eyebrow"), html.H2("No matching destination pattern"),
                           html.P("There is no saved rule for this trip context. You can still explore historical area patterns on the map below.")])
    cluster = engine.classify_zone(dropoff)
    pattern = cluster.get("cluster_name", "No historical profile available").split(": ", 1)[-1]
    legend = [("#D97706", "Daytime · 2 PM peak"), ("#0284C7", "Morning · 7 AM peak"),
              ("#059669", "Late night · midnight peak"), ("#64748B", "Late night · 1 AM peak"), ("#E2E8F0", "No profile")]
    return [comparison, html.Div([price_check, tip_card], className="metric-grid two"), rule_card,
            panel([html.H2("Explore pickup areas"),
                   html.P(f"Your drop-off: {context['dropoff']['Zone']}.", className="driver-map-place"),
                   html.P(f"Historical area profile: {pattern}", className="muted"),
                   route_map(result, zones=True),
                   html.Div([html.Span([html.Span(className="driver-legend-swatch", style={"backgroundColor": color}), label], className="driver-legend-item") for color, label in legend], className="driver-map-legend"),
                   html.P("Colors group areas with similar past pickup patterns. They do not show current demand. Select or hover over an area to see its profile.", className="muted")])]


@callback(Output("stress-result", "children"), *[Input(f"stress-{key}", "n_clicks") for key in engine.SCENARIOS], prevent_initial_call=True)
def run_stress(*clicks):
    key = (ctx.triggered_id or "stress-normal").replace("stress-", "")
    result = engine.run_stress_scenario(key)
    if not result.get("is_available"):
        return panel([html.H2("Price check unavailable"), html.P(result.get("message", "The price checker could not run."))])
    values = result["inputs"]
    return html.Div([
        panel([html.Div(SCENARIO_LABELS.get(key, "Sample receipt"), className="eyebrow"),
            html.H2("Worth a closer look" if result["is_anomaly"] else "No unusual pattern found"),
            pill("Review suggested" if result["is_anomaly"] else "Within historical patterns", "caution" if result["is_anomaly"] else "verified"),
            html.Div([html.Div([html.Span(label), html.Strong(value, className="numeric")]) for label, value in [
                ("Fare", f"${values['fare_amount']:.2f}"), ("Distance", f"{values['trip_distance']:g} miles"), ("Trip time", f"{values['duration_min']:g} minutes")]], className="lab-receipt-values"),
            html.P("This combination of fare, distance and time differs from the patterns the model learned." if result["is_anomaly"] else "This combination of fare, distance and time fits patterns the model saw in its training data."),
            html.P("A review flag is not proof of fraud. An unflagged result is not a guarantee of a fair price.", className="muted"),
            html.Details([html.Summary("View model score and raw result"),
                html.P(f"Model score: {result['score']:.4f}. Review threshold: {result['threshold']:.4f}. Higher scores mean a more unusual pattern.", className="muted numeric"),
                html.H3("Raw model response"), html.Pre(json.dumps(result, indent=2, ensure_ascii=False))], className="lab-advanced"),
        ]),
    ], **{"data-scenario": key})
