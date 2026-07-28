"""Generate 5-page Scenario Report (Phase 2.1a) from scenario outputs."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("output")
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.style.use("seaborn-v0_8-whitegrid")

# Load data
baseline = pd.read_csv(OUT / "scenario_baseline.csv")
hormuz = pd.read_csv(OUT / "scenario_hormuz.csv")
sa_el_nino = pd.read_csv(OUT / "scenario_sa_el_nino.csv")
tornado = pd.read_csv(OUT / "sensitivity_tornado.csv")
hcp = pd.read_csv(OUT / "hcp_impact_scenarios.csv")

dates = pd.to_datetime(baseline["year_month"])

# Color palette
CLR_BASE = "#7f7f7f"
CLR_HORMUZ = "#d62728"
CLR_SA = "#ff7f0e"
CLR_CI80 = "#ffbbbb"
CLR_CI95 = "#ffdddd"

# ============================================================
# PAGE 1: Scenario Definitions + Baseline Recap
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(9, 9.6), gridspec_kw={"height_ratios": [1, 1.5]})

# Top: Shock tables
ax = axes[0]
ax.axis("off")
shock_text = """
SCENARIO DEFINITIONS

┌─────────────────────┬───────────┬──────────────────────────────────────────────┐
│ Variable            │ Shock     │ Justification                                │
├─────────────────────┼───────────┼──────────────────────────────────────────────┤
│ MANDATORY: Strait of Hormuz Closure                                         │
├─────────────────────┼───────────┼──────────────────────────────────────────────┤
│ BDI_mean            │ -30%      │ 20% global oil trade via Hormuz; tanker      │
│                     │           │ rerouting → short-term freight collapse      │
│ Brent (proxy:       │ +55%      │ 1990 Gulf War: +140% in 3mo; 2019 Abqaiq:    │
│ WB_Urea_yoy)        │           │ +20% in 1 day. +55% = moderate closure       │
│ FAO (proxy:         │ +18%      │ Ukraine war 2022: +30% in 6mo. Energy→       │
│ WB_Maize_yoy)       │           │ fertilizer→food pass-through, 3-6mo lag      │
├─────────────────────┼───────────┼──────────────────────────────────────────────┤
│ SELF-DESIGNED: SA Port Collapse + El Niño                                   │
├─────────────────────┼───────────┼──────────────────────────────────────────────┤
│ BDI_mean            │ -40%      │ Durban floods Apr 2022: SA container         │
│                     │           │ throughput -40% for 2 months                 │
│ ZAF_FAO_CP_23014    │ +40%      │ SA food inflation peak Mar 2023: 14.4% YoY │
│                     │           │ (Stats SA); direct trade partner spillover   │
│ WB_Maize_yoy        │ +25%      │ El Niño 2023/24: SA maize harvest 13.4Mt    │
│                     │           │ vs 16.2Mt avg (-20%)                         │
│ WB_Wheat_yoy        │ +20%      │ SA imports 90% wheat; global tightness       │
│ WB_Palm_oil_yoy     │ +15%      │ Substitution from maize/wheat shortfall      │
└─────────────────────┴───────────┴──────────────────────────────────────────────┘
"""
ax.text(0.02, 0.98, shock_text, transform=ax.transAxes, fontsize=9, va="top", fontfamily="monospace")

# Bottom: Baseline comparison
ax = axes[1]
ax.plot(dates, baseline["index_sarima_baseline"], "o-", color=CLR_BASE, label="Index SARIMA (Official)", lw=2, ms=4)
ax.plot(dates, baseline["lstm_baseline"], "s--", color="#2ca02c", label="LSTM (Candidate)", lw=1.5, ms=3.5)
ax.set_title("Baseline 2024 Forecasts (No Shocks)", fontsize=12, pad=10)
ax.set_ylabel("Food Inflation (% YoY)", fontsize=10)
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", labelsize=9)
ax.legend(fontsize=9, loc="upper right")
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "scenario_report_p1_definitions.png", dpi=180)
plt.close(fig)

# ============================================================
# PAGE 2: Hormuz Scenario
# ============================================================
fig, ax = plt.subplots(figsize=(9, 4.8))

# Baseline
ax.plot(dates, hormuz["index_sarima_baseline"], "o-", color=CLR_BASE, label="Index SARIMA Baseline", lw=2, ms=4)
# SARIMAX scenario with CIs
ax.plot(dates, hormuz["sarimax_scenario"], "o-", color=CLR_HORMUZ, label="SARIMAX Hormuz", lw=2.5, ms=4)
ax.fill_between(dates, hormuz["sarimax_ci80_lower"], hormuz["sarimax_ci80_upper"], color=CLR_HORMUZ, alpha=0.25, label="80% PI")
ax.fill_between(dates, hormuz["sarimax_ci95_lower"], hormuz["sarimax_ci95_upper"], color=CLR_HORMUZ, alpha=0.12, label="95% PI")
# LSTM
ax.plot(dates, hormuz["lstm_scenario"], "s--", color="#2ca02c", label="LSTM Hormuz", lw=1.5, ms=3.5)

peak_month = dates[hormuz["sarimax_scenario"].idxmax()].strftime("%b %Y")
peak_val = hormuz["sarimax_scenario"].max()
ax.annotate(f"Peak: {peak_val:.1f}% ({peak_month})", 
            xy=(dates[hormuz["sarimax_scenario"].idxmax()], peak_val),
            xytext=(10, 10), textcoords="offset points", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CLR_HORMUZ, alpha=0.9),
            arrowprops=dict(arrowstyle="->", color=CLR_HORMUZ))

ax.set_title("Strait of Hormuz Closure Scenario — Food Inflation Forecast", fontsize=12, pad=10)
ax.set_ylabel("Food Inflation (% YoY)", fontsize=10)
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", labelsize=9)
ax.legend(fontsize=8, loc="upper right", ncol=2)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "scenario_report_p2_hormuz.png", dpi=180)
plt.close(fig)

# ============================================================
# PAGE 3: SA Port + El Niño Scenario
# ============================================================
fig, ax = plt.subplots(figsize=(9, 4.8))

ax.plot(dates, sa_el_nino["index_sarima_baseline"], "o-", color=CLR_BASE, label="Index SARIMA Baseline", lw=2, ms=4)
ax.plot(dates, sa_el_nino["sarimax_scenario"], "o-", color=CLR_SA, label="SARIMAX SA Port + El Niño", lw=2.5, ms=4)
ax.fill_between(dates, sa_el_nino["sarimax_ci80_lower"], sa_el_nino["sarimax_ci80_upper"], color=CLR_SA, alpha=0.25, label="80% PI")
ax.fill_between(dates, sa_el_nino["sarimax_ci95_lower"], sa_el_nino["sarimax_ci95_upper"], color=CLR_SA, alpha=0.12, label="95% PI")
ax.plot(dates, sa_el_nino["lstm_scenario"], "s--", color="#2ca02c", label="LSTM SA Port + El Niño", lw=1.5, ms=3.5)

peak_month = dates[sa_el_nino["sarimax_scenario"].idxmax()].strftime("%b %Y")
peak_val = sa_el_nino["sarimax_scenario"].max()
ax.annotate(f"Peak: {peak_val:.1f}% ({peak_month})", 
            xy=(dates[sa_el_nino["sarimax_scenario"].idxmax()], peak_val),
            xytext=(10, 10), textcoords="offset points", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CLR_SA, alpha=0.9),
            arrowprops=dict(arrowstyle="->", color=CLR_SA))

# Regional spillover note
ax.text(0.02, 0.02, 
        "Regional channel: ZAF_FAO_CP_23014 (+40%) → Namibia (β=0.61*, p=0.024) → Botswana\nGranger: Namibia → Botswana (p=0.045), SA → Botswana (p=0.0004)",
        transform=ax.transAxes, fontsize=8, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8e1", edgecolor=CLR_SA, alpha=0.9))

ax.set_title("SA Port Collapse + El Niño Scenario — Food Inflation Forecast", fontsize=12, pad=10)
ax.set_ylabel("Food Inflation (% YoY)", fontsize=10)
ax.tick_params(axis="x", rotation=45, labelsize=9)
ax.tick_params(axis="y", labelsize=9)
ax.legend(fontsize=8, loc="upper right", ncol=2)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "scenario_report_p3_sa_el_nino.png", dpi=180)
plt.close(fig)

# ============================================================
# PAGE 4: Sensitivity Tornado Charts
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(10, 5.5))

for i, (scenario_name, ax) in enumerate([("hormuz", axes[0]), ("sa_el_nino", axes[1])]):
    sub = tornado[tornado["scenario"] == scenario_name]
    if len(sub) == 0:
        continue
    
    # Aggregate by variable (max peak across multipliers)
    var_peaks = sub.groupby("variable")["peak_food_inflation_yoy"].max().sort_values()
    
    # Bar chart
    colors = [CLR_HORMUZ if scenario_name == "hormuz" else CLR_SA] * len(var_peaks)
    bars = ax.barh(range(len(var_peaks)), var_peaks.values, color=colors[0], alpha=0.7, edgecolor="black", height=0.6)
    
    # Add value labels
    for j, (var, val) in enumerate(var_peaks.items()):
        ax.text(val + 0.02, j, f"{val:.2f}%", va="center", fontsize=8)
    
    ax.set_yticks(range(len(var_peaks)))
    ax.set_yticklabels(var_peaks.index, fontsize=8)
    ax.set_xlabel("Peak Food Inflation (% YoY)", fontsize=9)
    ax.set_title(f"{'Hormuz' if scenario_name=='hormuz' else 'SA Port + El Niño'} — Sensitivity (±10%/±20%)", fontsize=10)
    ax.grid(True, axis="x", alpha=0.3)
    ax.set_xlim(var_peaks.min() - 0.2, var_peaks.max() + 0.5)

fig.tight_layout()
fig.savefig(FIG / "scenario_report_p4_tornado.png", dpi=180)
plt.close(fig)

# ============================================================
# PAGE 5: Human Capital Impact + Policy Triggers
# ============================================================
fig, axes = plt.subplots(2, 1, figsize=(9, 9.6), gridspec_kw={"height_ratios": [1.2, 1]})

# Top: HCP translation table
ax = axes[0]
ax.axis("off")

hcp_text = f"""
HUMAN CAPITAL IMPACT TRANSLATION

Methodology: Peak ΔFood Inflation → Namibia Spillover (β=0.608*, p=0.024) → Stunting (elasticity=0.4pp per 1pp food inflation, Ruel et al. 2021) → Children Affected (Botswana U5 pop ≈ 200,000)

┌─────────────────┬──────────────────────┬──────────────────────┐
│ Metric          │ Hormuz Scenario      │ SA Port + El Niño    │
├─────────────────┼──────────────────────┼──────────────────────┤
│ Peak ΔFood Infl │ {hcp.loc[0, 'peak_food_inflation_delta_pp']:.2f} pp            │ {hcp.loc[1, 'peak_food_inflation_delta_pp']:.2f} pp             │
│ Namibia Spill.  │ {hcp.loc[0, 'namibia_spillover_delta_pp']:.2f} pp            │ {hcp.loc[1, 'namibia_spillover_delta_pp']:.2f} pp             │
│ Add'l Stunting  │ {hcp.loc[0, 'additional_stunting_percentage_points']:.3f} pp            │ {hcp.loc[1, 'additional_stunting_percentage_points']:.3f} pp             │
│ Children (U5)   │ {hcp.loc[0, 'additional_stunted_children_u5']:.0f}                  │ {hcp.loc[1, 'additional_stunted_children_u5']:.0f}                   │
└─────────────────┴──────────────────────┴──────────────────────┘

Key: Δ = scenario peak minus baseline peak. Namibia is primary significant channel (Granger p=0.045).
SA coefficient positive but not significant (p=0.51); Kenya significant (β=0.26, p=0.001) but smaller.
"""
ax.text(0.02, 0.98, hcp_text, transform=ax.transAxes, fontsize=9, va="top", fontfamily="monospace")

# Bottom: Policy trigger mapping
ax = axes[1]
ax.axis("off")

policy_text = """
POLICY TRIGGER MAPPING (from Policy Brief §2)

┌─────────────────────────────────────────────────────────────────────────────┐
│ Intervention          │ Trigger Condition              │ Scenario Activation │
├────────────────────────┼────────────────────────────────┼────────────────────┤
│ 1. Early-Warning      │ ΔNAM/SA food inflation >2pp/   │ Hormuz: Month 1-2  │
│    Dashboard          │ month (NAM β=0.61*)            │ SA+ElNiño: Month 1 │
├────────────────────────┼────────────────────────────────┼────────────────────┤
│ 2. Fertilizer         │ WB Fertilizer YoY >30%         │ Hormuz: Month 1-3  │
│    Vouchers           │ (WB_Urea_yoy +55% proxy)       │ (proxy activated)  │
│    BWP 1,000 × 50k    │                                │ SA+ElNiño: Month 2-4│
│    = BWP 50M/activation│                                │ (WB_Urea_yoy +20%) │
├────────────────────────┼────────────────────────────────┼────────────────────┤
│ 3. VGFP Top-Up        │ Forecast Aug-Oct bump >4.5%    │ Hormuz: Months 8-10│
│    BWP 50/mo × 300k   │ YoY (baseline 4.7%)            │ SA+ElNiño: Months  │
│    × 6mo = BWP 90M    │                                │ 8-10 (peak 5.3%)   │
├────────────────────────┼────────────────────────────────┼────────────────────┤
│ AI Governance         │ Human-in-the-loop (MPC authority)│ Both: Continuous   │
│ • Pre-registered model │                                │ monitoring         │
│ • Reproducibility     │                                │                    │
│ • Annual bias review  │                                │                    │
└────────────────────────┴────────────────────────────────┴────────────────────┘

Fiscal Note: VGFP (BWP 255M/yr) and Ipelegeng (BWP 22M) cite 2019-20 sources.
Ministry of Finance to substitute FY2024/25 per-beneficiary costs before Cabinet submission.
"""
ax.text(0.02, 0.98, policy_text, transform=ax.transAxes, fontsize=8.5, va="top", fontfamily="monospace")

fig.tight_layout()
fig.savefig(FIG / "scenario_report_p5_hcp_policy.png", dpi=180)
plt.close(fig)

# ============================================================
# Also generate a combined 5-page PDF summary
# ============================================================
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch

c = canvas.Canvas(str(FIG / "scenario_report_5pages.pdf"), pagesize=A4)
page_w, page_h = A4

pages = [
    FIG / "scenario_report_p1_definitions.png",
    FIG / "scenario_report_p2_hormuz.png",
    FIG / "scenario_report_p3_sa_el_nino.png",
    FIG / "scenario_report_p4_tornado.png",
    FIG / "scenario_report_p5_hcp_policy.png",
]

for i, img_path in enumerate(pages):
    if img_path.exists():
        # Draw image centered on page
        img_w = page_w - 2 * 0.5 * inch
        img_h = img_w * 4.8 / 9  # maintain aspect ratio
        x = 0.5 * inch
        y = (page_h - img_h) / 2
        c.drawImage(str(img_path), x, y, width=img_w, height=img_h)
        # Page number
        c.setFont("Helvetica", 8)
        c.drawCentredString(page_w / 2, 0.4 * inch, f"Page {i+1} of 5")
    c.showPage()

c.save()

print("Scenario report generated:")
for p in pages:
    print(f"  {p}")
print(f"  {FIG / 'scenario_report_5pages.pdf'}")