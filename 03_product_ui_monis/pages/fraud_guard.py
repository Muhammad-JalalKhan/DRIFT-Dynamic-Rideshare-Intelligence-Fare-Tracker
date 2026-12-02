"""
DRIFT — Receipt Fraud Guard Page
Architecture Layer: Audit & Anomaly Detection UI (/fraud-guard)

Interactive receipt auditing tool powered by teammate's trained Isolation Forest
model (isoforest_bundle.pkl). Evaluates fare, distance, and duration telemetry
to detect fraudulent overcharges, metering glitches, and pricing anomalies.
"""

from dash import html, dcc, callback, Input, Output, State, ctx
import dash_bootstrap_components as dbc
from services.anomaly_service import anomaly_service, AnomalyResult


def fraud_guard_page():
    """Builds the Receipt Fraud Guard layout."""

    # Header Section
    header = dbc.Row(
        [
            dbc.Col(
                [
                    html.Div(
                        [
                            html.Span("STAGE 4 ML", className="drift-badge-brand me-2"),
                            html.Span("FRAUD & ANOMALY AUDIT", className="drift-eyebrow")
                        ],
                        className="d-flex align-items-center mb-1"
                    ),
                    html.H2("Receipt Fraud Guard", className="drift-page-title mb-1"),
                    html.P(
                        "Machine learning anomaly detection for rideshare receipts against NYC TLC baseline distributions",
                        className="drift-muted mb-0"
                    )
                ],
                xs=12,
                md=8,
                className="mb-3 mb-md-0"
            ),
            dbc.Col(
                [
                    dcc.Link(
                        dbc.Button(
                            [
                                html.Span("←", className="me-2"),
                                "Rider Experience"
                            ],
                            color="outline-light",
                            size="sm",
                            className="drift-btn-outline me-2"
                        ),
                        href="/ride"
                    ),
                    dcc.Link(
                        dbc.Button(
                            "Intelligence Hub →",
                            color="outline-info",
                            size="sm",
                            className="drift-btn-outline"
                        ),
                        href="/intelligence"
                    )
                ],
                xs=12,
                md=4,
                className="text-md-end align-self-center"
            )
        ],
        className="mb-4 pb-2 border-bottom border-secondary border-opacity-25"
    )

    # Preset Quick-Load Buttons
    preset_bar = dbc.Card(
        dbc.CardBody(
            [
                html.Div(
                    [
                        html.Span("Quick-Load Test Receipts:", className="drift-muted small fw-semibold me-3 mb-2 mb-md-0"),
                        html.Div(
                            [
                                dbc.Button("🟢 Fair Manhattan ($14.50)", id="fg-preset-normal-hop", size="sm", color="dark", className="drift-btn-utility neo-btn me-2 mb-2"),
                                dbc.Button("✈️ JFK Airport ($65.00)", id="fg-preset-airport", size="sm", color="dark", className="drift-btn-utility neo-btn me-2 mb-2"),
                                dbc.Button("🚨 Overcharged ($85.00 / 0.6mi)", id="fg-preset-overcharge", size="sm", color="dark", className="drift-btn-utility neo-btn me-2 mb-2 text-warning"),
                                dbc.Button("⚠️ Gridlock Glitch (68 min)", id="fg-preset-glitch", size="sm", color="dark", className="drift-btn-utility neo-btn mb-2 text-danger")
                            ],
                            className="d-flex flex-wrap"
                        )
                    ],
                    className="d-flex flex-column flex-md-row align-items-md-center justify-content-between"
                )
            ]
        ),
        className="drift-card glass-frosted-strong mb-4"
    )

    # Input Form Card
    form_card = dbc.Card(
        dbc.CardBody(
            [
                html.H4("Receipt Parameters", className="text-white mb-1"),
                html.P("Enter trip distance, fare paid, and elapsed journey duration", className="drift-muted small mb-4"),

                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Label("Trip Distance (miles)", className="drift-input-label"),
                                dbc.Input(
                                    id="fg-distance",
                                    type="number",
                                    min=0.1,
                                    max=100.0,
                                    step=0.1,
                                    value=2.5,
                                    className="drift-form-control neo-inset mb-3 tabular-nums"
                                )
                            ],
                            xs=12,
                            md=4
                        ),
                        dbc.Col(
                            [
                                html.Label("Total Fare Paid ($ USD)", className="drift-input-label"),
                                dbc.Input(
                                    id="fg-fare",
                                    type="number",
                                    min=1.0,
                                    max=500.0,
                                    step=0.5,
                                    value=14.5,
                                    className="drift-form-control neo-inset mb-3 tabular-nums"
                                )
                            ],
                            xs=12,
                            md=4
                        ),
                        dbc.Col(
                            [
                                html.Label("Trip Duration (minutes)", className="drift-input-label"),
                                dbc.Input(
                                    id="fg-duration",
                                    type="number",
                                    min=1.0,
                                    max=300.0,
                                    step=1.0,
                                    value=12.0,
                                    className="drift-form-control neo-inset mb-3 tabular-nums"
                                )
                            ],
                            xs=12,
                            md=4
                        )
                    ]
                ),

                html.Div(
                    [
                        dbc.Button(
                            "🔍 Audit Receipt Telemetry",
                            id="fg-audit-btn",
                            color="info",
                            className="drift-predict-btn me-2"
                        ),
                        dbc.Button(
                            "↺ Reset",
                            id="fg-reset-btn",
                            color="dark",
                            className="drift-btn-utility neo-btn"
                        )
                    ],
                    className="d-flex align-items-center mt-2"
                )
            ]
        ),
        className="drift-card glass-frosted-strong mb-4"
    )

    # Result Output Container
    result_container = html.Div(id="fg-result-container")

    return dbc.Container(
        [
            header,
            preset_bar,
            form_card,
            dcc.Loading(
                id="loading-fraud-guard",
                type="dot",
                color="#22D3EE",
                children=result_container
            )
        ],
        fluid=True,
        className="drift-main"
    )


# ==========================================
# Fraud Guard Callbacks
# ==========================================

@callback(
    Output("fg-distance", "value"),
    Output("fg-fare", "value"),
    Output("fg-duration", "value"),
    Input("fg-preset-normal-hop", "n_clicks"),
    Input("fg-preset-airport", "n_clicks"),
    Input("fg-preset-overcharge", "n_clicks"),
    Input("fg-preset-glitch", "n_clicks"),
    Input("fg-reset-btn", "n_clicks"),
    prevent_initial_call=True
)
def handle_presets(click_normal, click_air, click_over, click_glitch, click_reset):
    """Sets input values based on preset buttons."""
    try:
        triggered = ctx.triggered_id
    except Exception:
        triggered = None

    if triggered is None:
        if click_normal:
            triggered = "fg-preset-normal-hop"
        elif click_air:
            triggered = "fg-preset-airport"
        elif click_over:
            triggered = "fg-preset-overcharge"
        elif click_glitch:
            triggered = "fg-preset-glitch"
        elif click_reset:
            triggered = "fg-reset-btn"

    if triggered == "fg-preset-normal-hop":
        return 2.5, 14.50, 12.0
    elif triggered == "fg-preset-airport":
        return 18.2, 65.00, 42.0
    elif triggered == "fg-preset-overcharge":
        return 0.6, 85.00, 5.0
    elif triggered == "fg-preset-glitch":
        return 1.2, 55.00, 68.0
    elif triggered == "fg-reset-btn":
        return 2.5, 14.50, 12.0
    return 2.5, 14.50, 12.0


@callback(
    Output("fg-result-container", "children"),
    Input("fg-audit-btn", "n_clicks"),
    Input("fg-preset-normal-hop", "n_clicks"),
    Input("fg-preset-airport", "n_clicks"),
    Input("fg-preset-overcharge", "n_clicks"),
    Input("fg-preset-glitch", "n_clicks"),
    State("fg-distance", "value"),
    State("fg-fare", "value"),
    State("fg-duration", "value")
)
def audit_receipt_callback(audit_clicks, p1, p2, p3, p4, distance, fare, duration):
    """Evaluates receipt parameters with AnomalyService and returns verdict UI."""
    if distance is None or fare is None or duration is None:
        return dbc.Alert("Please provide valid numerical values for all trip parameters.", color="warning")

    # Run audit through AnomalyService
    result: AnomalyResult = anomaly_service.audit_receipt(distance, fare, duration)

    if not result.is_available and result.status_code == "MODEL_AWAITING_INTEGRATION":
        return dbc.Card(
            dbc.CardBody(
                [
                    dbc.Badge("Model Awaiting Integration", color="warning", className="mb-2 py-1 px-2"),
                    html.H5("Isolation Forest Model Artifact Pending", className="text-white mb-2"),
                    html.P(result.message, className="drift-muted small mb-0")
                ]
            ),
            className="drift-card p-3 border-warning border-opacity-50"
        )

    if not result.is_available:
        return dbc.Alert(result.message, color="danger")

    is_anomaly = result.is_anomaly
    score = result.anomaly_score
    thresh = result.threshold
    fare_per_mile = float(fare) / max(0.1, float(distance))
    mph = float(distance) / (max(0.5, float(duration)) / 60.0)

    # Style by anomaly state
    badge_color = "danger" if is_anomaly else "success"
    badge_text = "SUSPECTED OVERCHARGE / ANOMALY" if is_anomaly else "VERIFIED FAIR FARE"
    card_border = "border-danger border-opacity-75" if is_anomaly else "border-success border-opacity-75"
    hero_icon = "🚨" if is_anomaly else "✅"
    verdict_class = "drift-verdict-fraud" if is_anomaly else "drift-verdict-safe"

    expected_fare = max(5.50, 3.00 + float(distance) * 3.50 + 2.50)
    overcharge_diff = float(fare) - expected_fare
    if is_anomaly:
        plain_english_summary = (
            f"This receipt (${float(fare):.2f} for {float(distance):.1f} mi) is significantly above the typical NYC TLC baseline (~${expected_fare:.2f}). "
            + (f"Potential overcharge of ~${overcharge_diff:.2f} detected." if overcharge_diff > 5 else "Unusual duration or metering rate detected.")
        )
    else:
        plain_english_summary = (
            f"This fare (${float(fare):.2f} for {float(distance):.1f} mi in {float(duration):.0f} min) aligns cleanly with standard NYC TLC rates (~${expected_fare:.2f} baseline). No meter anomalies detected."
        )

    needle_pct = max(2.0, min(98.0, float(score) * 100.0))
    thresh_pct = max(5.0, min(95.0, float(thresh) * 100.0))

    # Diagnostics items
    diagnostic_items = [
        html.Li(r, className="drift-diagnostic-li mb-2 text-light")
        for r in result.diagnostic_reasons
    ]

    return dbc.Card(
        dbc.CardBody(
            [
                # Laser Scanner Animation Beam
                html.Div(className="drift-laser-beam"),

                # Plain-English Verdict Banner
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span(hero_icon, className="fs-2 me-3"),
                                html.Div(
                                    [
                                        dbc.Badge(badge_text, color=badge_color, className="drift-badge-status mb-1"),
                                        html.H4(
                                            "Flagged for Overcharge / Metering Review" if is_anomaly else "Fair Fare Confirmed",
                                            className="text-white mb-1"
                                        ),
                                        html.P(plain_english_summary, className="text-light opacity-75 small mb-0")
                                    ]
                                )
                            ],
                            className="d-flex align-items-start"
                        )
                    ],
                    className=f"{verdict_class} p-3 mb-4"
                ),

                # Horizontal Speedometer Anomaly Risk Gauge
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span("ANOMALY RISK METER", className="drift-eyebrow"),
                                html.Span(
                                    f"Risk Score: {score:.4f} (Cutoff: {thresh:.4f})",
                                    className="small fw-bold tabular-nums " + ("text-danger" if is_anomaly else "text-success")
                                )
                            ],
                            className="d-flex justify-content-between align-items-center mb-4"
                        ),
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div(
                                            html.Span(f"Cutoff {thresh:.4f}", className="drift-gauge-cutoff-label"),
                                            className="drift-gauge-cutoff",
                                            style={"left": f"{thresh_pct:.2f}%"}
                                        ),
                                        html.Div(
                                            className="drift-gauge-needle",
                                            style={"left": f"{needle_pct:.2f}%"}
                                        )
                                    ],
                                    className="drift-gauge-track"
                                )
                            ],
                            className="position-relative"
                        ),
                        html.Div(
                            [
                                html.Span("0.00 (Safe)", className="drift-muted-subtle small"),
                                html.Span("0.55 (Borderline)", className="drift-muted-subtle small"),
                                html.Span("1.00 (High Anomaly)", className="drift-muted-subtle small")
                            ],
                            className="d-flex justify-content-between mt-2"
                        )
                    ],
                    className="glass-gauge-trough mb-4"
                ),

                # Metric Cards
                dbc.Row(
                    [
                        dbc.Col(
                            html.Div(
                                [
                                    html.Span("ISOLATION SCORE", className="drift-metric-label"),
                                    html.H3(
                                        f"{score:.4f}",
                                        className="drift-metric-val mb-0 tabular-nums " + ("text-danger" if is_anomaly else "text-info")
                                    ),
                                    html.Span(f"Threshold: {thresh:.4f}", className="drift-muted small")
                                ],
                                className="drift-kpi-box p-3 rounded"
                            ),
                            xs=12,
                            sm=4,
                            className="mb-3 mb-sm-0"
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.Span("COST PER MILE", className="drift-metric-label"),
                                    html.H3(
                                        f"${fare_per_mile:.2f}/mi",
                                        className="drift-metric-val mb-0 tabular-nums " + ("text-warning" if fare_per_mile > 10.0 else "text-white")
                                    ),
                                    html.Span("NYC norm: $3.50–$6.50/mi", className="drift-muted small")
                                ],
                                className="drift-kpi-box p-3 rounded"
                            ),
                            xs=12,
                            sm=4,
                            className="mb-3 mb-sm-0"
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.Span("AVERAGE SPEED", className="drift-metric-label"),
                                    html.H3(f"{mph:.1f} mph", className="drift-metric-val text-white mb-0 tabular-nums"),
                                    html.Span(f"Duration: {float(duration):.0f} min for {float(distance):.1f} mi", className="drift-muted small")
                                ],
                                className="drift-kpi-box p-3 rounded"
                            ),
                            xs=12,
                            sm=4
                        )
                    ],
                    className="mb-4"
                ),

                # Collapsible Technical Telemetry & Diagnostic Breakdown
                html.Details(
                    [
                        html.Summary(
                            "Technical Model Telemetry & Diagnostic Reasons",
                            className="text-info small fw-semibold mb-2",
                            style={"cursor": "pointer"}
                        ),
                        html.Div(
                            [
                                html.Code(f"Decision Rule: score ({score:.4f}) > threshold ({thresh:.4f})", className="drift-code-snippet d-block mb-2"),
                                html.Ul(diagnostic_items, className="ps-3 mb-2")
                            ],
                            className="drift-diagnostic-panel p-3 rounded mt-2"
                        )
                    ],
                    className="mb-3"
                ),

                # Model Provenance Footer
                html.Div(
                    [
                        html.Span("Model Engine: ", className="drift-muted small"),
                        html.Span(result.model_version or "IsolationForest (scikit-learn 1.6.1)", className="text-light small fw-semibold me-3"),
                        html.Span("Contamination: 1.0% | Estimators: 200 | Max Samples: 1024", className="drift-muted-subtle small")
                    ],
                    className="pt-2 border-top border-secondary border-opacity-10"
                )
            ]
        ),
        className=f"drift-card glass-frosted-strong drift-scanner-container drift-fade-in {card_border}"
    )
