"""Generate the Phase 2 scenario report and ministerial policy brief PDFs."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).parent
OUT = ROOT / "output"
PDF = OUT / "pdf"
FIG = OUT / "figures" / "phase2"
NAVY = colors.HexColor("#173B63")
BLUE = colors.HexColor("#2B6CB0")
ORANGE = colors.HexColor("#E56B34")
TEAL = colors.HexColor("#2A7F76")
LIGHT = colors.HexColor("#EEF3F8")
PALE_ORANGE = colors.HexColor("#FFF1E8")
TEXT = colors.HexColor("#263442")
MUTED = colors.HexColor("#607080")


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=28,
            textColor=NAVY,
            spaceAfter=7 * mm,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=11,
            leading=15,
            textColor=MUTED,
            spaceAfter=5 * mm,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=17,
            leading=21,
            textColor=NAVY,
            spaceBefore=2 * mm,
            spaceAfter=4 * mm,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=15,
            textColor=BLUE,
            spaceBefore=2 * mm,
            spaceAfter=2 * mm,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            textColor=TEXT,
            spaceAfter=2.4 * mm,
        ),
        "small": ParagraphStyle(
            "Small",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=MUTED,
            spaceAfter=1.5 * mm,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=15,
            textColor=NAVY,
            leftIndent=5 * mm,
            rightIndent=5 * mm,
            spaceBefore=3 * mm,
            spaceAfter=3 * mm,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            leftIndent=5 * mm,
            firstLineIndent=-3 * mm,
            bulletIndent=0,
            textColor=TEXT,
            spaceAfter=1.8 * mm,
        ),
        "metric": ParagraphStyle(
            "Metric",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=19,
            alignment=TA_CENTER,
            textColor=NAVY,
        ),
        "metric_label": ParagraphStyle(
            "MetricLabel",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            alignment=TA_CENTER,
            textColor=MUTED,
        ),
        "right": ParagraphStyle(
            "Right",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=10,
            alignment=TA_RIGHT,
            textColor=MUTED,
        ),
        "cell": ParagraphStyle(
            "Cell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.6,
            leading=10,
            textColor=TEXT,
        ),
        "cell_header": ParagraphStyle(
            "CellHeader",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            leading=10,
            textColor=colors.white,
        ),
    }


S = _styles()


def _footer(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D9E2EC"))
    canvas.line(18 * mm, 13 * mm, 192 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(18 * mm, 8.5 * mm, "IndabaX Botswana 2026 | Phase 2")
    canvas.drawRightString(
        192 * mm, 8.5 * mm, f"Page {document.page}"
    )
    canvas.restoreState()


def _doc(path: Path, title: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    return SimpleDocTemplate(
        str(path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=17 * mm,
        bottomMargin=18 * mm,
        title=title,
        author="IndabaX Botswana Hackathon Team",
    )


def _p(text: str, style: str = "body"):
    return Paragraph(text, S[style])


def _bullet(text: str):
    return Paragraph(f"• {text}", S["bullet"])


def _table(data, widths, header=True, font_size=8):
    wrapped = []
    for row_index, row in enumerate(data):
        style = S["cell_header"] if header and row_index == 0 else S["cell"]
        wrapped.append(
            [
                cell if isinstance(cell, Paragraph) else Paragraph(str(cell), style)
                for cell in row
            ]
        )
    table = Table(wrapped, colWidths=widths, repeatRows=1 if header else 0)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("LEADING", (0, 0), (-1, -1), font_size + 3),
        ("TEXTCOLOR", (0, 0), (-1, -1), TEXT),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E0")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
        for row in range(1, len(data)):
            if row % 2 == 0:
                commands.append(
                    ("BACKGROUND", (0, row), (-1, row), LIGHT)
                )
    table.setStyle(TableStyle(commands))
    return table


def _metric_strip(metrics):
    cells = []
    for value, label in metrics:
        cells.append(
            [
                Paragraph(value, S["metric"]),
                Paragraph(label, S["metric_label"]),
            ]
        )
    data = [[cell[0] for cell in cells], [cell[1] for cell in cells]]
    table = Table(data, colWidths=[174 * mm / len(cells)] * len(cells))
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#C7D5E3")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4,
                 colors.HexColor("#C7D5E3")),
                ("TOPPADDING", (0, 0), (-1, 0), 8),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    return table


def build_scenario_report(results: dict):
    path = PDF / "phase2_scenario_analysis.pdf"
    story = []
    hormuz = results["scenarios"]["hormuz"]
    drought = results["scenarios"]["regional_drought"]

    # Page 1
    story.extend(
        [
            _p("Scenario Analysis Report", "title"),
            _p(
                "Botswana food inflation under global and regional shocks | "
                "Two-model stress test with uncertainty and sensitivity",
                "subtitle",
            ),
            _metric_strip(
                [
                    ("+1.31 pp", "Hormuz mean inflation effect"),
                    ("6.65%", "SARIMA stressed peak"),
                    ("7.23%", "LSTM stressed peak"),
                    ("95%", "Intervals reported"),
                ]
            ),
            Spacer(1, 6 * mm),
            _p("Decision summary", "h1"),
            _p(
                "The mandatory Strait of Hormuz scenario pushes both model "
                "paths above their baselines. The empirical overlay adds "
                "1.31 percentage points on average and 2.37 points by month "
                "12. The regional drought scenario is more severe because "
                "the historical bridge assigns the strongest conditional "
                "pass-through to global staple prices.",
                "callout",
            ),
            _p("Official mandatory scenario", "h2"),
            _bullet("Brent crude level shock: +55%."),
            _bullet("Baltic Dry Index shock: -30%."),
            _bullet("Global food commodity basket shock: +18%."),
            _p("Self-designed scenario", "h2"),
            _bullet(
                "Southern African drought and staple shock: global food "
                "basket +25%, Brent +10%, BDI +5%."
            ),
            _p("Interpretation boundary", "h2"),
            _p(
                "These are associative stress tests, not causal structural "
                "forecasts. The overlay is common to both genuine model "
                "baselines. It does not imply that SARIMA directly consumes "
                "Brent or BDI, and it does not convert correlation into proof "
                "of economic causality."
            ),
            _p(
                "Source: Official Hackathon Guide, pp. 9-10; repository "
                "phase2_results.json (400 bootstrap replications).",
                "small",
            ),
            PageBreak(),
        ]
    )

    # Page 2
    story.extend(
        [
            _p("1. Models, diagnostics and stress-test design", "h1"),
            _p("Model baselines", "h2"),
            _p(
                "<b>Index SARIMA</b> forecasts the FAO food-price index with "
                "SARIMA(1,1,1)(0,1,1)[12], then converts levels to exact "
                "year-on-year inflation using the known prior-year index. "
                "<b>LSTM</b> maps 24 months x 32 integrated features to 12 "
                "log-index-growth outputs, reconstructs positive index "
                "levels, and applies the same inflation formula."
            ),
            _p("Specification evidence", "h2"),
            _bullet(
                "ADF p-value for the index level is 0.996: the level is "
                "non-stationary."
            ),
            _bullet(
                "ADF p-value after first plus seasonal differencing is "
                "3.07e-7: the transformed series is stationary."
            ),
            _bullet(
                "A 17-candidate pre-holdout AIC grid ranked the declared "
                "SARIMA order first (AIC 193.99)."
            ),
            _bullet(
                "The common 2023 holdout remains untouched by architecture "
                "selection: SARIMA RMSE 0.381 versus LSTM RMSE 0.834."
            ),
            _p("Empirical transmission bridge", "h2"),
            _p(
                "At each historical origin the bridge observes year-on-year "
                "movement in Botswana's food index, Brent, BDI, and an "
                "equal-log-weighted food basket covering maize, sorghum, "
                "wheat, palm oil, soybeans and sugar. It predicts cumulative "
                "index growth at horizons 1-12. Ridge shrinkage is chosen by "
                "five-fold time-series cross-validation; non-negative "
                "coefficients stabilize economic direction."
            ),
            _p("Uncertainty", "h2"),
            _bullet(
                "SARIMA: 95% state-space forecast intervals transformed from "
                "index to inflation space."
            ),
            _bullet(
                "LSTM: horizon-specific empirical residual intervals from "
                "13 chronological rolling origins."
            ),
            _bullet(
                "Scenario overlay: 400 moving-block bootstrap refits with "
                "12-month blocks to preserve local time dependence."
            ),
            _p(
                "The combined interval deliberately widens with horizon. "
                "Decision triggers should therefore use both the central path "
                "and the upper-risk bound.",
                "callout",
            ),
            PageBreak(),
        ]
    )

    # Page 3
    h = pd.read_csv(OUT / "scenario_hormuz.csv")
    h_table = [["Model", "Annual mean", "Peak", "Peak month"]]
    for model in ("index_sarima", "lstm"):
        subset = h[h["model"] == model]
        idx = subset["forecast"].idxmax()
        h_table.append(
            [
                model.replace("_", " ").title(),
                f"{subset['forecast'].mean():.2f}%",
                f"{subset['forecast'].max():.2f}%",
                subset.loc[idx, "year_month"],
            ]
        )
    story.extend(
        [
            _p("2. Mandatory Strait of Hormuz scenario", "h1"),
            _p(
                "Official assumptions: Brent +55%, BDI -30%, global food "
                "basket +18%. Both models receive the same horizon-specific "
                "stress adjustment."
            ),
            Image(str(FIG / "scenario_hormuz.png"), 174 * mm, 94 * mm),
            Spacer(1, 3 * mm),
            _table(h_table, [50 * mm, 40 * mm, 40 * mm, 44 * mm]),
            Spacer(1, 4 * mm),
            _p("Reading the result", "h2"),
            _p(
                "SARIMA starts from the lower Phase 1 baseline and reaches "
                "6.65% in October. The refitted production LSTM begins higher "
                "and peaks at 7.23% in February. By construction, the overlay "
                "effect is identical; disagreement between the stressed paths "
                "comes from baseline model uncertainty, not from secretly "
                "changing the shock assumptions."
            ),
            _p(
                "Conditional on current index persistence, the penalized "
                "historical bridge assigns little incremental signal to Brent "
                "or BDI alone; the +18% food-basket shock drives most of the "
                "estimated response. This is a result to report honestly, not "
                "a claim that fuel and freight are economically irrelevant.",
                "callout",
            ),
            PageBreak(),
        ]
    )

    # Page 4
    d = pd.read_csv(OUT / "scenario_regional_drought.csv")
    d_table = [["Model", "Annual mean", "Peak", "Peak month"]]
    for model in ("index_sarima", "lstm"):
        subset = d[d["model"] == model]
        idx = subset["forecast"].idxmax()
        d_table.append(
            [
                model.replace("_", " ").title(),
                f"{subset['forecast'].mean():.2f}%",
                f"{subset['forecast'].max():.2f}%",
                subset.loc[idx, "year_month"],
            ]
        )
    story.extend(
        [
            _p("3. Self-designed regional drought scenario", "h1"),
            _p(
                "Assumptions: global food basket +25%, Brent +10%, BDI +5%. "
                "The scenario represents a regional production shortfall "
                "combined with moderate input and transport pressure."
            ),
            Image(
                str(FIG / "scenario_regional_drought.png"),
                174 * mm,
                94 * mm,
            ),
            Spacer(1, 3 * mm),
            _table(d_table, [50 * mm, 40 * mm, 40 * mm, 44 * mm]),
            Spacer(1, 4 * mm),
            _p("Why the drought case is stronger", "h2"),
            _p(
                "The estimated mean overlay is 1.81 percentage points and "
                "reaches 3.29 points in month 12. Its +25% food shock exceeds "
                "the mandatory scenario's +18%, and the bridge's largest "
                "external coefficients belong to the food basket. SARIMA "
                "peaks at 7.42%; LSTM peaks at 7.72%."
            ),
            _p("Operational implication", "h2"),
            _p(
                "A shock concentrated in staples warrants early protection of "
                "school meals and vulnerable-household purchasing power. A "
                "general monetary response alone would be poorly targeted "
                "because the scenario is an imported supply and food-cost "
                "shock rather than evidence of excess domestic demand."
            ),
            PageBreak(),
        ]
    )

    # Page 5
    sensitivity = pd.read_csv(OUT / "scenario_sensitivity.csv")
    food = sensitivity[sensitivity["variable"] == "food_pct"]
    sensitivity_rows = [["Food shock", "Mean effect", "Peak effect"]]
    for _, row in food.iterrows():
        sensitivity_rows.append(
            [
                f"{row['shock_pct']:.0f}%",
                f"{row['mean_12m_effect']:.2f} pp",
                f"{row['peak_effect']:.2f} pp",
            ]
        )
    story.extend(
        [
            _p("4. Sensitivity, limitations and live defence", "h1"),
            Image(
                str(FIG / "scenario_sensitivity.png"), 174 * mm, 67 * mm
            ),
            Spacer(1, 3 * mm),
            _table(
                sensitivity_rows,
                [58 * mm, 58 * mm, 58 * mm],
            ),
            Spacer(1, 4 * mm),
            _p("What changes the result most?", "h2"),
            _p(
                "Within this regularized historical specification, varying "
                "Brent from +20% to +70% or BDI from -40% to 0% has almost no "
                "incremental conditional effect. Varying the food shock from "
                "+5% to +35% raises the mean overlay from 0.36 to 2.54 points "
                "and the month-12 effect from 0.66 to 4.60 points."
            ),
            _p("Limitations judges should hear explicitly", "h2"),
            _bullet(
                "The response bridge is associative and may omit exchange-rate, "
                "administered-price, substitution and policy-response channels."
            ),
            _bullet(
                "Overlapping horizons reduce the effective independent sample "
                "size; the block bootstrap mitigates but does not eliminate this."
            ),
            _bullet(
                "Positive coefficient constraints improve stability but can "
                "shrink weak conditional relationships exactly to zero."
            ),
            _bullet(
                "The LSTM interval is empirical and based on only 13 rolling "
                "origins; the wide upper range is a warning, not a defect to hide."
            ),
            _p(
                "<b>Recommended live answer:</b> “Our baseline models remain "
                "unchanged. We use a separately validated historical bridge "
                "to translate the scenario into a common overlay. That keeps "
                "the comparison fair and makes the additional assumptions "
                "visible.”",
                "callout",
            ),
            _p(
                "Files: run_phase2.py, src/scenarios.py, "
                "phase2_scenario_forecasts.csv and scenario_sensitivity.csv.",
                "small",
            ),
        ]
    )
    _doc(path, "Phase 2 Scenario Analysis").build(
        story, onFirstPage=_footer, onLaterPages=_footer
    )
    return path


def build_policy_brief(results: dict):
    path = PDF / "phase2_policy_brief.pdf"
    story = []

    # Page 1
    story.extend(
        [
            _p("Policy Brief to the Minister of Finance", "title"),
            _p(
                "Protecting household nutrition and learning under imported "
                "food-price shocks | Decision brief",
                "subtitle",
            ),
            _metric_strip(
                [
                    ("P319m", "Total contingency envelope"),
                    ("6.65-7.23%", "Hormuz model peaks"),
                    ("400k", "Learners protected"),
                    ("50k", "Priority households"),
                ]
            ),
            Spacer(1, 6 * mm),
            _p("Executive decision", "h1"),
            _p(
                "Pre-authorise a trigger-based P319 million package rather "
                "than spend immediately. Activate measures in stages when "
                "three consecutive monthly central forecasts exceed 6%, or "
                "when a model's upper 95% bound exceeds 10% and market "
                "monitoring confirms supply pressure.",
                "callout",
            ),
            _p("Recommended package", "h2"),
            _bullet(
                "<b>P99m targeted food support:</b> six months for 50,000 "
                "priority households."
            ),
            _bullet(
                "<b>P120m revolving staple and logistics facility:</b> rapid "
                "procurement capacity, with unused capital retained."
            ),
            _bullet(
                "<b>P100m school-meal shock buffer:</b> protect nutrition for "
                "approximately 400,000 learners."
            ),
            _p("Why act conditionally", "h2"),
            _p(
                "The mandatory scenario lifts mean food inflation to 6.06% "
                "under SARIMA and 6.57% under LSTM. The drought scenario is "
                "stronger, with peaks of 7.42% and 7.72%. Uncertainty is wide, "
                "so automatic full deployment would risk overspending; "
                "pre-authorisation plus observable triggers balances speed "
                "with fiscal discipline."
            ),
            _p(
                "Planning amounts are transparent envelopes, not tender "
                "prices. Final release requires beneficiary-list, procurement "
                "and market-capacity validation.",
                "small",
            ),
            PageBreak(),
        ]
    )

    # Page 2
    story.extend(
        [
            _p("1. Situation analysis", "h1"),
            _p("Model evidence", "h2"),
            _p(
                "The submitted Index SARIMA won the common 2023 holdout with "
                "RMSE 0.381 versus 0.834 for LSTM. Its advantage reflects the "
                "small monthly sample, smooth underlying food-price index and "
                "strong annual base effects. The LSTM remains valuable as a "
                "richer nonlinear challenger using freight, oil, policy, "
                "regional prices and global commodities."
            ),
            _table(
                [
                    ["Path", "SARIMA mean / peak", "LSTM mean / peak"],
                    ["Baseline", "4.75% / 5.80%", "5.26% / 6.86%"],
                    ["Hormuz", "6.06% / 6.65%", "6.57% / 7.23%"],
                    ["Drought", "6.56% / 7.42%", "7.08% / 7.72%"],
                ],
                [50 * mm, 62 * mm, 62 * mm],
            ),
            Spacer(1, 4 * mm),
            _p("Economic interpretation", "h2"),
            _p(
                "The Bank of Botswana describes 3-6% as its medium-term "
                "inflation objective range. Food inflation is not identical "
                "to headline inflation, but sustained food-price outcomes "
                "above 6% are a practical warning for household welfare. "
                "Statistics Botswana reports substantial monthly food and "
                "beverage imports, illustrating exposure to external prices "
                "and supply conditions."
            ),
            _p("Trigger framework", "h2"),
            _table(
                [
                    ["Level", "Forecast/market condition", "Action"],
                    [
                        "Watch",
                        "Central path below 6%; upper bound below 10%",
                        "Weekly monitoring; no fiscal release",
                    ],
                    [
                        "Prepare",
                        "Central path above 6% for 2 months",
                        "Verify lists, suppliers and school stocks",
                    ],
                    [
                        "Activate",
                        "Above 6% for 3 months, or upper bound above 10% plus "
                        "confirmed market disruption",
                        "Release targeted tranches",
                    ],
                ],
                [25 * mm, 77 * mm, 72 * mm],
                font_size=7.5,
            ),
            Spacer(1, 4 * mm),
            _p(
                "Sources: Bank of Botswana policy framework and inflation "
                "objective; Statistics Botswana food and beverage import "
                "statistics; repository Phase 2 forecasts.",
                "small",
            ),
            PageBreak(),
        ]
    )

    # Page 3
    story.extend(
        [
            _p("2. Human-capital impact and evidence boundary", "h1"),
            _p("Transmission channels", "h2"),
            _bullet(
                "<b>Nutrition:</b> higher food prices reduce the quantity or "
                "quality affordable within a fixed household budget."
            ),
            _bullet(
                "<b>Education:</b> households may defer transport, uniforms, "
                "materials or attendance-related costs to protect food spending."
            ),
            _bullet(
                "<b>Health and productivity:</b> diet substitution and reduced "
                "preventive spending can raise longer-run vulnerability."
            ),
            _p("What the repository proves", "h2"),
            _p(
                "A HAC-robust regional regression explains 51.6% of historical "
                "variation in Botswana food inflation. Lagged Kenya and Namibia "
                "coefficients are statistically significant, while pairwise "
                "Granger tests identify predictive precedence for Namibia and "
                "South Africa in at least one short lag."
            ),
            _p("What it does not prove", "h2"),
            _p(
                "The supplied 'human capital' file contains regional price "
                "indicators, not individual nutrition, attendance or health "
                "outcomes. Therefore, the model cannot honestly estimate that "
                "a 1-point inflation increase causes a particular dropout or "
                "malnutrition rate. Policy projections below use auditable "
                "coverage outputs—household-months, tonnes and meal-days—rather "
                "than invented causal elasticities."
            ),
            _p("Existing delivery platforms", "h2"),
            _p(
                "Botswana already operates large social-protection and school-"
                "feeding systems. Government reporting in 2026 describes nearly "
                "400,000 learners served and approximately P1.6 billion allocated "
                "to school feeding. The proposed buffer strengthens an existing "
                "platform rather than creating a new national scheme during a "
                "crisis."
            ),
            _p(
                "Decision principle: target temporary protection at measurable "
                "human-capital services while commissioning better linked "
                "district-level nutrition and attendance data for future causal "
                "evaluation.",
                "callout",
            ),
            _p(
                "Sources: repository HCP linkage memo; Botswana DailyNews/BOPA "
                "school-feeding reports; World Bank Botswana social-protection "
                "assessment.",
                "small",
            ),
            PageBreak(),
        ]
    )

    # Page 4
    story.extend(
        [
            _p("3. Interventions 1 and 2", "h1"),
            _p("Intervention 1 — Targeted food-support top-up", "h2"),
            _table(
                [
                    ["Field", "Planning specification"],
                    [
                        "Action",
                        "Temporary digital or existing-channel food-support "
                        "top-up for verified priority households.",
                    ],
                    [
                        "Cost",
                        "50,000 households x P300/month x 6 months = P90m; "
                        "10% delivery, verification and grievance reserve = P9m; "
                        "total P99m.",
                    ],
                    [
                        "Projected output",
                        "300,000 household-months of support; P1,800 protected "
                        "purchasing power per enrolled household.",
                    ],
                    [
                        "Timeline",
                        "Lists verified in 30 days; first payment within 45 days; "
                        "monthly reconciliation.",
                    ],
                    [
                        "Safeguard",
                        "No new scoring of individuals by the forecast model; "
                        "use lawful programme eligibility and appeals.",
                    ],
                ],
                [40 * mm, 134 * mm],
                font_size=7.8,
            ),
            Spacer(1, 5 * mm),
            _p("Intervention 2 — Staple and logistics facility", "h2"),
            _table(
                [
                    ["Field", "Planning specification"],
                    [
                        "Action",
                        "Revolving contingency for competitive procurement, "
                        "storage and inland transport of maize/sorghum staples.",
                    ],
                    [
                        "Cost",
                        "P100m provisional commodity capacity plus P20m logistics, "
                        "quality assurance and storage; total ceiling P120m.",
                    ],
                    [
                        "Projected output",
                        "Illustrative 10,000-tonne procurement capacity at "
                        "P10,000/tonne before logistics. Actual tonnes reset to "
                        "winning tender prices.",
                    ],
                    [
                        "Timeline",
                        "Framework contracts within 60 days; staged drawdown "
                        "against independently verified supply gaps.",
                    ],
                    [
                        "Safeguard",
                        "Publish awards and stocks; cap market share; rotate stock "
                        "to prevent waste and crowding out.",
                    ],
                ],
                [40 * mm, 134 * mm],
                font_size=7.8,
            ),
            Spacer(1, 4 * mm),
            _p(
                "The facility is revolving: P120m is authorised capacity, not "
                "an instruction to spend the full amount. Unused capital remains "
                "available or returns to the contingency reserve.",
                "callout",
            ),
            PageBreak(),
        ]
    )

    # Page 5
    story.extend(
        [
            _p("4. Intervention 3 and implementation", "h1"),
            _p("Intervention 3 — School-meal shock buffer", "h2"),
            _table(
                [
                    ["Field", "Planning specification"],
                    [
                        "Action",
                        "Protect menu quality and continuity when staple, fuel "
                        "and logistics costs rise.",
                    ],
                    [
                        "Cost",
                        "400,000 learners x P1.25 incremental meal-day x "
                        "180 school days = P90m; P10m for monitoring, logistics "
                        "and contingency; total P100m.",
                    ],
                    [
                        "Projected output",
                        "Up to 72 million meal-days protected. The P100m buffer "
                        "is approximately 6.25% of the reported P1.6bn 2026 "
                        "school-feeding allocation.",
                    ],
                    [
                        "Timeline",
                        "Immediate menu and stock audit; tranche releases each "
                        "term; monthly delivery dashboard.",
                    ],
                    [
                        "Safeguard",
                        "Do not reduce nutrition standards to meet nominal "
                        "budgets; verify school-level receipt and meal delivery.",
                    ],
                ],
                [40 * mm, 134 * mm],
                font_size=7.8,
            ),
            Spacer(1, 5 * mm),
            _p("Fiscal sequencing", "h2"),
            _table(
                [
                    ["Window", "Lead", "Deliverable"],
                    [
                        "Days 0-30",
                        "Finance + Local Government + Education",
                        "Trigger validation, lists, stock audit, framework tenders",
                    ],
                    [
                        "Days 31-60",
                        "Programme owners",
                        "First household top-up; school buffer; supplier awards",
                    ],
                    [
                        "Months 3-6",
                        "Inter-ministerial unit",
                        "Monthly forecast and delivery review; adjust tranches",
                    ],
                    [
                        "Month 6",
                        "Auditor + evaluation team",
                        "Cost, coverage, leakage and market-impact review",
                    ],
                ],
                [30 * mm, 54 * mm, 90 * mm],
                font_size=7.5,
            ),
            Spacer(1, 5 * mm),
            _p("Financing summary", "h2"),
            _p(
                "Direct temporary programme envelope: P199m (households P99m "
                "+ school meals P100m). Revolving procurement capacity: P120m. "
                "Maximum combined authorisation: P319m. Release in tranches and "
                "cancel unused allocations when triggers normalize."
            ),
            _p(
                "Every unit cost is a planning assumption. Procurement officers "
                "must replace it with validated beneficiary counts, framework-"
                "contract prices and logistics quotes before commitment.",
                "callout",
            ),
            PageBreak(),
        ]
    )

    # Page 6
    story.extend(
        [
            _p("5. AI governance, ethics and accountability", "h1"),
            _p("Governance framework", "h2"),
            _table(
                [
                    ["Risk", "Required control", "Evidence"],
                    [
                        "Model error",
                        "Two-model review; uncertainty bands; override by named "
                        "official with written reason",
                        "Forecast register and decision minutes",
                    ],
                    [
                        "Data leakage/revision",
                        "Vintage checks, source hashes and December 2023 "
                        "information boundary",
                        "DATA_SOURCES.md and run logs",
                    ],
                    [
                        "Bias and exclusion",
                        "Compare benefit reach by district, sex, disability and "
                        "rural/urban status where lawful",
                        "Monthly fairness dashboard",
                    ],
                    [
                        "Privacy",
                        "Forecast on aggregate data; keep beneficiary identifiers "
                        "outside the modelling repository",
                        "Access log and data-protection review",
                    ],
                    [
                        "Automation bias",
                        "Forecasts trigger review, not automatic denial or payment",
                        "Human approval and appeal channel",
                    ],
                    [
                        "Procurement abuse",
                        "Open awards, conflict declarations, stock reconciliation",
                        "Public contract and inventory reports",
                    ],
                ],
                [34 * mm, 89 * mm, 51 * mm],
                font_size=7.3,
            ),
            Spacer(1, 5 * mm),
            _p("Monitoring indicators", "h2"),
            _bullet(
                "Forecast: RMSE, MAE, interval coverage, bias and revisions by month."
            ),
            _bullet(
                "Markets: staple retail prices, stock availability, tender prices "
                "and regional import disruptions."
            ),
            _bullet(
                "Delivery: household payment success, grievance resolution, "
                "meal-days delivered, stock losses and supplier concentration."
            ),
            _bullet(
                "Human capital: school attendance and nutrition screening, "
                "reported only in aggregate with minimum cell-size protection."
            ),
            _p("Accountability commitment", "h2"),
            _p(
                "Publish the forecast version, scenario assumptions, uncertainty "
                "range, trigger decision and monthly expenditure. Re-estimate the "
                "models as new outcomes arrive, but never rewrite the historical "
                "record of what information was available when a decision was made."
            ),
            _p(
                "Ministerial ask: approve the trigger framework, direct officials "
                "to validate the P319m envelope within 30 days, and require a "
                "six-month public implementation and model-performance review.",
                "callout",
            ),
            _p(
                "Sources: Bank of Botswana; Statistics Botswana; Botswana "
                "DailyNews/BOPA; World Bank Botswana social-protection assessment; "
                "project repository and official hackathon guide.",
                "small",
            ),
        ]
    )
    _doc(path, "Phase 2 Policy Brief").build(
        story, onFirstPage=_footer, onLaterPages=_footer
    )
    return path


def main():
    results = json.loads((OUT / "phase2_results.json").read_text())
    scenario_path = build_scenario_report(results)
    policy_path = build_policy_brief(results)
    print(scenario_path)
    print(policy_path)


if __name__ == "__main__":
    main()
