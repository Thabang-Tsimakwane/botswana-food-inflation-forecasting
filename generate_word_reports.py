"""Create the four project reports as polished Word documents."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).parent
OUT, DOCX, FIG = ROOT / "output", ROOT / "output" / "documents", ROOT / "output" / "figures"
DOCX.mkdir(parents=True, exist_ok=True)
results = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
predictions = pd.read_csv(OUT / "predictions.csv")

BLUE = RGBColor(46, 116, 181)
DARK = RGBColor(31, 77, 120)
GRAY = RGBColor(90, 98, 108)
HEADER_FILL = "F2F4F7"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd"); tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, dxa):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW"); tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(dxa)); tc_w.set(qn("w:type"), "dxa")


def fixed_table(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW"); tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths))); tbl_w.set(qn("w:type"), "dxa")
    grid = table._tbl.tblGrid
    for child in list(grid): grid.remove(child)
    for width in widths:
        col = OxmlElement("w:gridCol"); col.set(qn("w:w"), str(width)); grid.append(col)
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            set_cell_width(cell, width); cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            mar = OxmlElement("w:tcMar")
            for side, value in (("top", 80), ("bottom", 80), ("start", 120), ("end", 120)):
                node = OxmlElement(f"w:{side}"); node.set(qn("w:w"), str(value)); node.set(qn("w:type"), "dxa"); mar.append(node)
            tc_pr.append(mar)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers)); table.style = "Table Grid"
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]; cell.text = str(header); set_cell_shading(cell, HEADER_FILL)
        for run in cell.paragraphs[0].runs: run.bold = True
    for values in rows:
        cells = table.add_row().cells
        for i, value in enumerate(values): cells[i].text = str(value)
    fixed_table(table, widths)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return table


def compact_table(doc, headers, rows, widths, font_size=7.5):
    table = add_table(doc, headers, rows, widths)
    for row_no, row in enumerate(table.rows):
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                for run in paragraph.runs:
                    run.font.name = "Calibri"; run.font.size = Pt(font_size)
                    if row_no == 0: run.bold = True
    return table


def base_doc(title, subtitle):
    doc = Document(); section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = Inches(1)
    section.left_margin = section.right_margin = Inches(1)
    section.header_distance = section.footer_distance = Inches(.492)
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"; normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6); normal.paragraph_format.line_spacing = 1.10
    for name, size, color, before, after in (("Heading 1", 16, BLUE, 16, 8),
                                              ("Heading 2", 13, BLUE, 12, 6),
                                              ("Heading 3", 12, DARK, 8, 4)):
        style = doc.styles[name]; style.font.name = "Calibri"; style.font.size = Pt(size)
        style.font.color.rgb = color; style.font.bold = True
        style.paragraph_format.space_before = Pt(before); style.paragraph_format.space_after = Pt(after)
    header = section.header.paragraphs[0]
    header.text = "IndabaX Botswana 2026 | SARIMA and LSTM"
    header.style = doc.styles["Normal"]; header.runs[0].font.size = Pt(8); header.runs[0].font.color.rgb = GRAY
    footer = section.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = footer.add_run("Reproducible forecasting project"); run.font.size = Pt(8); run.font.color.rgb = GRAY
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(4)
    run = p.add_run(title); run.bold = True; run.font.size = Pt(24); run.font.color.rgb = DARK
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(18)
    run = p.add_run(subtitle); run.italic = True; run.font.size = Pt(12); run.font.color.rgb = GRAY
    return doc


def add_bullets(doc, items):
    for item in items:
        p = doc.add_paragraph(style="List Bullet"); p.paragraph_format.space_after = Pt(6); p.add_run(item)


def model_report():
    doc = base_doc("Model Comparison Report", "Five-page side-by-side evaluation of Index SARIMA and the improved LSTM")
    sec = doc.sections[0]; sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Inches(11), Inches(8.5)
    sec.top_margin = sec.bottom_margin = Inches(.3); sec.left_margin = sec.right_margin = Inches(.5)
    doc.styles["Normal"].font.size = Pt(8); doc.styles["Normal"].paragraph_format.space_after = Pt(2)
    for name in ("Heading 1", "Heading 2"):
        doc.styles[name].paragraph_format.space_before = Pt(3); doc.styles[name].paragraph_format.space_after = Pt(2)
    doc.styles["Heading 1"].font.size = Pt(13); doc.styles["Heading 2"].font.size = Pt(10)
    scores = results["scores_2023"]
    validation = pd.read_csv(OUT / "model_validation_2023.csv")
    sar_bt = pd.read_csv(OUT / "sarima_backtests.csv")
    for model in ("index_sarima", "lstm"):
        validation[f"{model}_residual"] = validation["actual"] - validation[model]

    # PAGE 1 - direct side-by-side overview.
    doc.add_heading("1. Executive side-by-side comparison", level=1)
    doc.add_paragraph("Both declared models forecast the same January-December food-inflation target, but they impose different assumptions. Both first produce a coherent path for FAO food-price index 23013 and then calculate item 23014 exactly as 100 x (predicted index / known index twelve months earlier - 1). This common target construction makes the comparison more meaningful and handles inflation base effects explicitly.")
    compact_table(doc, ["Dimension", "Index SARIMA", "Improved LSTM"], [
        ["Model family", "Classical seasonal statistical model", "Deep recurrent neural network"],
        ["Information used", "FAO_23013 index history", "24 months x 32 integrated variables from six sources"],
        ["Core representation", "Differenced monthly and annual index dynamics plus error terms", "Learned recurrent state with input/forget/output gates"],
        ["Forecast output", "12 future FAO_23013 levels", "12 log-growth values reconstructed into FAO_23013 levels"],
        ["Seasonality", "Explicit annual period of 12", "Implicitly learned from two complete annual input cycles"],
        ["External drivers", "None; effects enter only after appearing in the index", "Freight, oil, policy, domestic/regional prices, global food/fertilizer"],
        ["Parameter burden", "Small and strongly constrained", "Much larger; controlled with compact hidden state and regularization"],
        ["2023 RMSE", f"{scores['index_sarima']['rmse']:.3f}", f"{scores['lstm']['rmse']:.3f}"],
        ["Decision", "Winner and submitted model", "Required deep model; improved substantially but not submitted"],
    ], [2600, 5878, 5878], 8)
    doc.add_heading("Finding", level=2)
    doc.add_paragraph("SARIMA won the common 2023 holdout: RMSE 0.381 versus 0.833 for LSTM, a 54% lower RMSE. It won because the target has strong 12-month structure, the underlying index is smooth, and the sample is small. LSTM narrowed the gap after changing from direct inflation prediction to log index-growth prediction, but it still estimated many more relationships from limited independent history.")

    # PAGE 2 - SARIMA architecture and training.
    doc.add_page_break(); doc.add_heading("2. Index SARIMA: architecture, hyperparameters and training", level=1)
    compact_table(doc, ["Component", "Setting", "Function"], [
        ["Non-seasonal order", "(p,d,q) = (1,1,1)", "One autoregressive lag, first difference, one moving-average shock"],
        ["Seasonal order", "(P,D,Q,s) = (0,1,1,12)", "Annual differencing and one seasonal error term over a 12-month cycle"],
        ["Input series", "FAO_23013 monthly index", "Models the smoother price level rather than volatile inflation directly"],
        ["Estimator", "Statsmodels SARIMAX maximum likelihood", "Jointly estimates coefficients and innovation variance"],
        ["Stationarity enforcement", "False", "Allows optimizer to explore parameters without hard stationarity transformation"],
        ["Invertibility enforcement", "False", "Avoids rejecting useful MA solutions through a hard transformation"],
        ["Optimizer budget", "maxiter = 200; disp = False", "Permits convergence while suppressing console optimization output"],
        ["Forecast horizon", "12 monthly index levels", "Matches the complete competition year"],
        ["Target conversion", "100 x (Index_hat[t] / Index[t-12] - 1)", "Produces exact year-on-year food inflation and automatic base effects"],
    ], [2800, 3300, 8256], 8)
    doc.add_heading("Training procedure", level=2)
    doc.add_paragraph("At each forecast origin, SARIMA receives every FAO_23013 observation available through that December. First differencing removes persistent level growth; annual differencing removes recurring calendar structure. Maximum likelihood estimates the AR and MA effects from the remaining innovations. A single 12-step forecast is then generated. For 2024, the model is fitted through December 2023; the January-December 2023 index values are already known denominators, so no future explanatory path is required.")
    doc.add_heading("Interpretation of the terms", level=2)
    doc.add_paragraph("The AR(1) term carries information from the previous adjusted monthly movement. MA(1) corrects for the most recent unexplained shock. Seasonal differencing compares the index with the same month one year earlier. Seasonal MA(1) lets an unexplained shock from the preceding annual cycle influence the current adjustment. The design is intentionally parsimonious: it encodes the target's known temporal structure instead of estimating many unrelated coefficients.")
    doc.add_heading("Strengths and failure mode", level=2)
    doc.add_paragraph("Strengths are small-sample efficiency, transparent seasonality, coherent index forecasts and automatic base effects. Its main failure mode is an unprecedented external shock: because it is univariate, it reacts only after that shock appears in FAO_23013. The 2021-2022 backtests show this limitation clearly.")

    # PAGE 3 - LSTM architecture and training.
    doc.add_page_break(); doc.add_heading("3. Improved LSTM: architecture, hyperparameters and training", level=1)
    compact_table(doc, ["Component", "Setting", "Function"], [
        ["Input tensor", f"24 months x {len(results['features'])} features", "Two annual cycles of integrated freight, energy, policy, price and regional history"],
        ["Recurrent layer", "One LSTM layer; 24 hidden units", "Compresses the ordered monthly sequence into a learned state"],
        ["Gates", "Input, forget and output gates", "Control which information enters, persists and affects the forecast"],
        ["Dropout", "30% before output head", "Discourages reliance on a small set of hidden activations"],
        ["Output head", "Linear layer with 12 outputs", "Predicts every forecast horizon simultaneously"],
        ["Training target", "log(Index[t+h] / Index[t]), h=1,...,12", "More stable than raw levels; exponentiation guarantees positive reconstructed levels"],
        ["Input/target scaling", "StandardScaler fitted on training only", "Balances units and prevents validation leakage"],
        ["Loss", "Mean squared error in standardized log growth", "Penalizes large horizon errors and aligns with RMSE"],
        ["Optimizer", "AdamW; learning rate 0.004; weight decay 0.01", "Adaptive optimization plus coefficient shrinkage"],
        ["Gradient control", "Global norm clipped at 1.0", "Prevents unstable recurrent updates"],
        ["Epoch selection", f"{results['lstm_epochs']} epochs; patience 35", "Best epoch selected on an earlier chronological validation block"],
        ["Reproducibility", "Python/NumPy/PyTorch seed 42; one Torch thread", "Reduces random run-to-run variation"],
    ], [2600, 4000, 7756], 7.7)
    doc.add_heading("Training procedure", level=2)
    doc.add_paragraph("Sliding windows contain 24 observed months and the next 12 index-growth targets. Inner training origins end in December 2017; origins from January 2018 through December 2020 select the epoch count using early stopping. A new network is then initialized with the fixed seed and refitted for exactly the selected number of epochs on every eligible origin through December 2020. Later 2022-2023 targets are never used to select architecture or epochs. The final 2024 input is January 2022-December 2023.")
    doc.add_heading("Why the index-growth redesign mattered", level=2)
    doc.add_paragraph("The former LSTM predicted inflation directly and had 2023 RMSE 3.826. The improved version predicts smoother log index growth, reconstructs positive levels with exp(growth), and applies the known t-12 denominator. Its 2023 RMSE fell to 0.833. Predicting raw index levels was rejected because non-stationary level scale transferred poorly across chronological periods.")

    # PAGE 4 - validation and metric evidence.
    doc.add_page_break(); doc.add_heading("4. Validation strategy and per-model performance", level=1)
    compact_table(doc, ["Validation element", "Index SARIMA", "Improved LSTM"], [
        ["Primary common holdout", "January-December 2023 forecast from December 2022", "Same January-December 2023 forecast origin and actual observations"],
        ["Broader audit", "Seven non-overlapping annual folds, 2017-2023", "13 later rolling origins spanning targets in 2022-2023"],
        ["Hyperparameter separation", "Fixed order evaluated chronologically", "Epochs selected only on 2018-2020 inner origins"],
        ["Shuffling", "None", "None"],
        ["Future drivers", "Not required", "No actual driver later than each origin"],
        ["Common 2023 RMSE", f"{scores['index_sarima']['rmse']:.3f}", f"{scores['lstm']['rmse']:.3f}"],
        ["Common 2023 MAE", f"{scores['index_sarima']['mae']:.3f}", f"{scores['lstm']['mae']:.3f}"],
        ["Common 2023 sMAPE", f"{scores['index_sarima']['smape']:.2f}%", f"{scores['lstm']['smape']:.2f}%"],
    ], [3000, 6178, 6178], 8)
    doc.add_heading("SARIMA annual-fold RMSE", level=2)
    compact_table(doc, ["2017", "2018", "2019", "2020", "2021", "2022", "2023", "Mean", "Median", "Worst"], [[
        *[f"{v:.3f}" for v in sar_bt.rmse], f"{sar_bt.rmse.mean():.3f}", f"{sar_bt.rmse.median():.3f}", f"{sar_bt.rmse.max():.3f}"
    ]], [1435] * 10, 8)
    doc.add_paragraph(f"The LSTM's untouched 13-origin evaluation RMSE is {results['lstm_validation']['rmse']:.3f} (MAE {results['lstm_validation']['mae']:.3f}, sMAPE {results['lstm_validation']['smape']:.2f}%). This number is not directly interchangeable with SARIMA's annual-fold mean because the origin sets differ; the fair winner decision therefore prioritizes the identical 2023 origin above.")
    doc.add_picture(str(FIG / "comparison_2023_models.png"), width=Inches(4.6), height=Inches(2.45)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("RMSE = square root of mean squared error and emphasizes large misses. MAE is the average absolute miss. sMAPE is scale-relative but can become unstable near zero; it is supporting evidence rather than the selection metric.")

    # PAGE 5 - residual evidence and honest conclusion.
    doc.add_page_break(); doc.add_heading("5. Residual diagnostics, winner and honest interpretation", level=1)
    residual_rows = []
    for model, label in (("index_sarima", "Index SARIMA"), ("lstm", "Improved LSTM")):
        residual = validation[f"{model}_residual"]
        residual_rows.append([label, f"{residual.mean():.3f}", f"{residual.std(ddof=1):.3f}",
                              f"{residual.abs().max():.3f}", str(int((residual > 0).sum())), str(int((residual < 0).sum()))])
    compact_table(doc, ["Model", "Mean residual", "Residual SD", "Maximum |error|", "Underpredicted months", "Overpredicted months"], residual_rows,
                  [2300, 2200, 2200, 2400, 2800, 2456], 8)
    doc.add_picture(str(FIG / "residual_diagnostics.png"), width=Inches(4.3), height=Inches(3.01)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("How to read the diagnostics", level=2)
    doc.add_paragraph("Residual = actual - forecast, so positive values mean underprediction. The left panels show timing and bias; the ACF panels show whether an error tends to be followed by another related error through lag five. With only twelve common-holdout residuals, the 95% ACF reference bands are diagnostic, not definitive hypothesis tests. SARIMA's residuals are smaller and centered closer to zero. LSTM's largest errors occur late in the disinflation path, indicating slower adjustment to the final level and timing.")
    doc.add_heading("Winner: Index SARIMA", level=2)
    doc.add_paragraph("SARIMA wins because its assumptions closely match the data-generating structure: a small monthly sample, a smooth underlying index, explicit annual seasonality, and year-on-year base effects. It estimates few parameters and therefore has less opportunity to fit coincidental relationships. LSTM uses richer information and can represent nonlinear interactions, but 32 correlated variables and heavily overlapping windows provide far less independent evidence than the raw sample count suggests.")
    doc.add_heading("What the result does and does not mean", level=2)
    doc.add_paragraph("The result does not prove that external drivers are economically irrelevant or that SARIMA will always win. SARIMA performed poorly during the exceptional 2021-2022 shock folds and cannot anticipate a new disruption before it appears in the index. LSTM may become more valuable with longer histories, multiple comparable countries, or real-time external forecasts. For this competition horizon, however, the evidence supports submitting SARIMA alone. No ensemble is used, and the known leaderboard RMSE is reported only after model development rather than used as a training label.")
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(0); paragraph.paragraph_format.line_spacing = .95
                    for run in paragraph.runs: run.font.size = Pt(7)
    doc.save(DOCX / "model_comparison_report_final_5_pages.docx")


def feature_report():
    doc = base_doc("Feature Engineering Report", "Four-page production specification: integration, variables, lags, and transformations")
    sec = doc.sections[0]; sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = Inches(11), Inches(8.5)
    sec.top_margin = sec.bottom_margin = Inches(.5); sec.left_margin = sec.right_margin = Inches(.55)
    doc.styles["Normal"].font.size = Pt(9); doc.styles["Normal"].paragraph_format.space_after = Pt(3)
    for name in ("Heading 1", "Heading 2"):
        doc.styles[name].paragraph_format.space_before = Pt(5); doc.styles[name].paragraph_format.space_after = Pt(3)

    # PAGE 1 - architecture, integration, merge, lags.
    doc.add_heading("1. Architecture and cross-dataset integration", level=1)
    doc.add_paragraph("Index SARIMA is the classical model and uses FAO_23013 only. The LSTM is the cross-dataset model: all 32 variables from the five supplied datasets plus the period-valid World Bank snapshot enter a 24-month sequence. Integration pathway: freight + energy + policy + domestic prices + regional inflation + global commodities -> LSTM -> 12 log index-growth forecasts -> reconstructed FAO_23013 -> exact FAO_23014 year-on-year inflation.")
    compact_table(doc, ["Source", "Frequency -> monthly treatment", "Contribution"], [
        ["Baltic Dry Index", "Daily -> seven calendar-month summaries", "Freight level, volatility, disruption, direction, momentum"],
        ["Brent crude", "Monthly value", "Fuel, transport, production and fertilizer costs"],
        ["Botswana policy rate", "Monthly/decision value, forward-filled after announcement", "Finance, demand, expectations and currency transmission"],
        ["Botswana FAO", "Long form -> monthly item-code columns", "Domestic price index, target and persistence"],
        ["Human Capital Project", "Long form -> country-indicator columns", "Regional/import-channel food inflation"],
        ["World Bank Pink Sheet", "YYYYMMM -> month start; levels + 12-month changes", "Global food and fertilizer pressure"],
    ], [2300, 5100, 6956], 8)
    doc.add_heading("Merge strategy", level=2)
    doc.add_paragraph("All sources receive a month-start year_month key and are outer-joined, then sorted chronologically. Forward filling uses earlier observations only; no backward fill or future interpolation is allowed. Coverage is restricted to 2001-01 through 2023-12 and unresolved rows are dropped only after alignment. The Pink Sheet must state 'Updated on December 04, 2023' and end at 2023M11; November is carried forward once to December. The final panel must contain FAO_23014 and end at December 2023.")
    doc.add_heading("Lag and transformation design", level=2)
    doc.add_paragraph("LSTM: 24 complete input months (two annual cycles), 12 simultaneous outputs, no recursive forecast insertion. Target = log(Index[t+h]/Index[t]); level = Index[t] x exp(predicted growth); inflation = 100 x (predicted Index[t+h]/known Index[t+h-12]-1). SARIMA = (1,1,1)(0,1,1)[12]: one AR lag, first difference, one MA shock, annual difference and one seasonal MA shock. Explicit engineered comparisons are BDI 3-month momentum and World Bank 12-month changes; other timing is learned from the sequence.")

    # PAGE 2 - BDI and domestic variables.
    doc.add_page_break(); doc.add_heading("2. Freight, energy, policy and Botswana variables", level=1)
    doc.add_paragraph("BDI is daily. Daily return = Close[t]/Close[t-1]-1; the first return may use the already-known preceding trading day. Seven summaries are retained because a monthly mean alone loses volatility, direction and shock frequency.")
    compact_table(doc, ["Variable", "Construction / treatment", "Justification"], [
        ["BDI_mean", "Mean daily close by calendar month", "Typical freight regime; less sensitive than month-end"],
        ["BDI_std", "Monthly sample SD of daily closes", "Absolute freight instability"],
        ["BDI_extreme_days", "Count |daily return| >3%", "Frequency of severe freight shocks"],
        ["BDI_cv", "BDI_std / BDI_mean", "Scale-adjusted volatility"],
        ["BDI_range", "max daily High - min daily Low", "Full monthly dispersion including intraday extremes"],
        ["BDI_month_return", "last close / first close - 1", "Direction; distinguishes rising from falling months"],
        ["BDI_momentum_3m", "BDI_mean[t]/BDI_mean[t-3]-1", "Medium-term freight acceleration/persistence"],
        ["Brent_USD_per_barrel", "Monthly USD/barrel level; 24-month sequence", "Fuel, transport, packaging, machinery and fertilizer costs"],
        ["policy_rate", "Monthly Botswana rate; forward-fill only after decisions", "Finance, demand, expectations and currency channel"],
        ["FAO_23012", "Monthly related Botswana food-price indicator", "Additional domestic price pressure"],
        ["FAO_23013", "Monthly index; SARIMA level and LSTM log-growth target", "Smooth coherent level for exact inflation conversion"],
        ["FAO_23014", "Monthly food inflation; historical input and final target", "Required outcome and persistence; future values never used"],
    ], [3000, 5200, 6156], 8)
    doc.add_paragraph("All twelve rows above enter each eligible LSTM input window at their observed monthly positions. BDI_momentum_3m is the only explicit three-month lagged transformation in this group; SARIMA uses only FAO_23013.")

    # PAGE 3 - regional and commodity levels.
    doc.add_page_break(); doc.add_heading("3. Regional and international level variables", level=1)
    compact_table(doc, ["Variable", "Treatment", "Justification"], [
        ["KEN_FAO_CP_23014", "Kenya monthly food inflation; training-standardized", "Broader African food-shock signal"],
        ["NAM_FAO_CP_23014", "Namibia monthly food inflation; training-standardized", "Nearby customs-area comparator"],
        ["ZAF_FAO_CP_23014", "South Africa monthly food inflation; training-standardized", "Dominant Botswana import/supply channel"],
        ["ZWE_FAO_CP_23014", "Zimbabwe monthly food inflation; training-standardized", "Nearby extreme inflation/disruption regime; scaling limits dominance"],
        ["WB_Maize", "Monthly level; Nov-2023 carried once to Dec", "Staple and feed costs"],
        ["WB_Sorghum", "Monthly level; Nov-2023 carried once to Dec", "Drought-tolerant regional staple"],
        ["WB_Wheat_US_SRW", "Monthly US soft-red-winter wheat level", "Imported wheat/flour costs"],
        ["WB_Palm_oil", "Monthly level", "Edible-oil and processed-food inputs"],
        ["WB_Soybeans", "Monthly level", "Food oil, feed and livestock costs"],
        ["WB_Sugar_world", "Monthly world price level", "Sweetener and processed-food costs"],
        ["WB_DAP", "Monthly diammonium-phosphate level", "Crop input costs with possible delayed pass-through"],
        ["WB_Potassium_chloride_", "Monthly potash level", "Agricultural production-input pressure"],
    ], [3400, 4850, 6106], 8)
    doc.add_heading("Why levels and standardization are retained", level=2)
    doc.add_paragraph("Commodity levels identify high- and low-cost regimes that percentage changes alone can hide. Regional series retain their supplied inflation form. LSTM feature and target scalers are fitted on training windows only, then applied unchanged; this prevents large-scale series such as Zimbabwe inflation or BDI from dominating merely through units and prevents validation information from affecting training.")

    # PAGE 4 - annual transforms and safeguards.
    doc.add_page_break(); doc.add_heading("4. Annual transformations, controls and reproducibility", level=1)
    doc.add_paragraph("Every _yoy commodity variable is 100 x (level[t]/level[t-12]-1). This aligns external cost movement with the annual-rate target and reduces nominal-scale dependence. Each remains in the 24-month sequence so the LSTM can learn changing pass-through delays.")
    compact_table(doc, ["Variable", "Source level", "Specific signal"], [
        ["WB_Maize_yoy", "WB_Maize", "Annual staple/feed price pressure"],
        ["WB_Sorghum_yoy", "WB_Sorghum", "Annual regional grain pressure"],
        ["WB_Wheat_US_SRW_yoy", "WB_Wheat_US_SRW", "Annual imported wheat pressure"],
        ["WB_Palm_oil_yoy", "WB_Palm_oil", "Annual edible-oil pressure"],
        ["WB_Soybeans_yoy", "WB_Soybeans", "Annual oilseed/feed pressure"],
        ["WB_Sugar_world_yoy", "WB_Sugar_world", "Annual sugar pressure"],
        ["WB_DAP_yoy", "WB_DAP", "Annual phosphate-fertilizer shock"],
        ["WB_Potassium_chloride__yoy", "WB_Potassium_chloride_", "Annual potash-fertilizer shock"],
    ], [4100, 4300, 5956], 8)
    doc.add_heading("Leakage and validity controls", level=2)
    compact_table(doc, ["Risk", "Control"], [
        ["Unknown 2024 drivers", "Every input window stops at its forecast origin; no actual 2024 macro observation is required."],
        ["Scaling/epoch leakage", "Scalers use training only; epochs selected on 2018-2020 and fixed before later evaluation."],
        ["Incomplete targets", "Training window is eligible only when all twelve target months are known."],
        ["Temporal imputation", "Chronological forward fill only; no backward fill, centred rolling statistic or future interpolation."],
        ["External revisions", "Workbook vintage label and 2023M11 endpoint are enforced in code."],
        ["Target consistency", "Both models reconstruct FAO_23013 and apply the exact known t-12 denominator for FAO_23014."],
    ], [3500, 10856], 8)
    doc.add_paragraph("Reproduce with run_pipeline.py (integrated panel, SARIMA/LSTM comparison and forecasts) and evaluate_improvements.py (seven-year SARIMA audit and protected submission). The 32 documented names equal the columns stored in output/results.json. No centred statistic, shuffled split, actual future driver or reported autograder score is used as a training input.")
    doc.save(DOCX / "feature_engineering_report_4_pages.docx")


def hcp_report():
    doc = base_doc("Human-Capital Linkage Memo", "Regional food-price pressure and household capability in Botswana")
    hcp = results["hcp"]
    doc.add_heading("Finding", level=1)
    doc.add_paragraph(f"A HAC-robust regression of Botswana food inflation on one-month-lagged regional food inflation has R-squared = {hcp['r_squared']:.3f}. These are predictive associations, not proof of causality.")
    rows = []
    for country, values in hcp["coefficients"].items():
        rows.append([country[:3], f"{values['coef']:.3f}", f"{values['pvalue']:.4f}", f"{hcp['granger_pvalues'][country]:.4f}"])
    add_table(doc, ["Indicator", "Lag-1 coefficient", "HAC p-value", "Granger p-value"], rows, [2200, 2300, 2200, 2660])
    doc.add_heading("Policy relevance", level=1)
    doc.add_paragraph("Food inflation reduces real disposable income and can force low-income households to reduce diet quality, preventive health expenditure, transport, and school-related spending. Namibia is a useful customs-area comparator, while South Africa is Botswana's dominant import channel. The supplied HCP file contains price indicators rather than direct education or health outcomes, so causal claims about those outcomes would exceed the evidence.")
    doc.add_picture(str(FIG / "hcp_comovement.png"), width=Inches(6.3)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_heading("Recommended monitoring actions", level=1)
    add_bullets(doc, ["Track the submitted monthly inflation path alongside nutrition screening and household food-security indicators.",
                      "Pair national forecasts with district-level attendance and nutrition data before targeting support.",
                      "Re-estimate regional coefficients as new observations arrive.",
                      "Publish forecast revisions and do not interpret Granger precedence as a causal policy effect."])
    doc.add_heading("Statistical note", level=1)
    doc.add_paragraph("OLS includes one-month-lagged Kenya, Namibia, South Africa, and Zimbabwe food inflation plus an intercept. Inference uses Newey-West/HAC covariance with 12 lags. Pairwise Granger F-tests use lags one and two and report the smaller p-value.")
    doc.save(DOCX / "hcp_linkage_memo.docx")


def justification_report():
    doc = base_doc("Variable and Transformation Justification", "Production variables used by SARIMA and the improved LSTM")
    doc.add_heading("Model-variable boundary", level=1)
    doc.add_paragraph("Index SARIMA deliberately uses only FAO item 23013 because its own seasonal index dynamics generalized best. LSTM uses the complete integrated panel to satisfy cross-dataset modelling and to test whether external cost, policy, freight, and regional signals improve index-growth forecasts.")
    groups = [
        ("Food-price variables", "FAO 23013 is the modelled price index; item 23014 is the evaluation target derived with the exact year-on-year identity; item 23012 supplies related domestic food-price information."),
        ("Freight variables", "BDI mean represents the typical monthly freight regime. Volatility, CV, range, return, shock-day count, and momentum distinguish calm, directional, and disrupted months."),
        ("Energy and policy", "Brent represents fuel, transport, packaging, fertilizer, and production pressure. The Botswana policy rate represents financing conditions, demand management, expectations, and possible exchange-rate transmission."),
        ("Regional prices", "Kenya, Namibia, South Africa, and Zimbabwe food inflation represent regional and import-channel shocks. Standardisation prevents high-scale series from dominating numerically."),
        ("International commodities", "Maize, sorghum, wheat, palm oil, soybeans, sugar, DAP, and potassium chloride represent staple, edible-oil, feed, and fertilizer costs. Levels capture regimes; twelve-month changes align with the annual target."),
    ]
    for heading, text in groups:
        doc.add_heading(heading, level=2); doc.add_paragraph(text)
    doc.add_heading("Why log index growth", level=1)
    doc.add_paragraph("Raw index levels are non-stationary and failed to transfer across chronological periods. Direct inflation ignores its exact construction. Log growth is more stable, ensures positive reconstructed index levels after exponentiation, and allows the known t-12 denominator to generate base effects exactly. In untouched testing, this reduced LSTM RMSE from 5.344 to 4.224 and reduced the common 2023 RMSE to 0.833.")
    doc.add_heading("Reproducibility", level=1)
    add_bullets(doc, ["Input coverage ends in December 2023.", "Every merge is monthly and chronological.",
                      "Scaling statistics come from training data only.", "The LSTM epoch count is fixed before later evaluation.",
                      "The official prediction file contains the selected SARIMA forecast only."])
    doc.save(DOCX / "feature_variable_justification.docx")


if __name__ == "__main__":
    import sys
    selected = set(sys.argv[1:])
    if not selected or "model" in selected: model_report()
    if not selected or "feature" in selected: feature_report()
    if not selected or "hcp" in selected: hcp_report()
    if not selected or "justification" in selected: justification_report()
    print("Created:", *sorted(str(p) for p in DOCX.glob("*.docx")), sep="\n")
