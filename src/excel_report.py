"""
excel_report.py
---------------
Builds the formatted Excel workbooks (openpyxl):

  write_training_report()   outputs/model_predictions.xlsx   - what the model predicts
                            for all 812 lab formulations (out-of-fold = honest) and how good it is
  write_new_predictions()   outputs/new_formulation_predictions.xlsx
  write_optimizer_report()  outputs/optimizer_suggestions.xlsx
  write_input_template()    templates/new_formulations_template.xlsx

Every workbook starts with a "Read Me" sheet that explains each column in plain English.
"""

from datetime import datetime

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .config import INGREDIENTS

NAVY = "1F3A5F"
HEADER_FILL = PatternFill("solid", fgColor=NAVY)
BAND_FILL = PatternFill("solid", fgColor="F3F6FA")
GOOD_FILL = PatternFill("solid", fgColor="DDF0E3")
BAD_FILL = PatternFill("solid", fgColor="F8DCD9")
WARN_FILL = PatternFill("solid", fgColor="FFF1CC")
NOTE_FILL = PatternFill("solid", fgColor="EAF1FA")
THIN = Side(style="thin", color="D5DBE3")


# ------------------------------------------------------------- helpers
def _save(wb, path):
    """Landscape, fit-to-page-width so the workbook also prints / exports to PDF cleanly."""
    for ws in wb:
        ws.page_setup.orientation = "landscape"
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
    wb.save(path)


def _title(ws, text, subtitle=None):
    ws["A1"] = text
    ws["A1"].font = Font(size=16, bold=True, color=NAVY)
    if subtitle:
        ws["A2"] = subtitle
        ws["A2"].font = Font(italic=True, color="5A6472")
    ws.sheet_view.showGridLines = False


def _write_table(ws, df, row, col=1, formats=None, widths=None, banded=True, fills=None):
    """Write a DataFrame as a styled table starting at (row, col). Returns the next free row.
    formats: {column: number_format};  fills: {column: callable(value)->PatternFill|None}"""
    formats, fills = formats or {}, fills or {}
    for j, name in enumerate(df.columns):
        c = ws.cell(row=row, column=col + j, value=name)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 32
    for i, rec in enumerate(df.itertuples(index=False), start=1):
        for j, value in enumerate(rec):
            if isinstance(value, float) and pd.isna(value):
                value = None
            c = ws.cell(row=row + i, column=col + j, value=value)
            c.border = Border(bottom=THIN)
            name = df.columns[j]
            if name in formats:
                c.number_format = formats[name]
            if banded and i % 2 == 0:
                c.fill = BAND_FILL
            if name in fills and (f := fills[name](value)) is not None:
                c.fill = f
    for j, name in enumerate(df.columns):
        letter = get_column_letter(col + j)
        if widths and name in widths:
            ws.column_dimensions[letter].width = widths[name]
        else:
            longest = max([len(str(name))] + [len(str(v)) for v in df[name].head(200)])
            ws.column_dimensions[letter].width = min(max(11, longest * 0.95 + 2), 60)
    return row + len(df) + 2


def _text_block(ws, row, lines, width_cols=8, fill=NOTE_FILL):
    for text, bold in lines:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=width_cols)
        c = ws.cell(row=row, column=1, value=text)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.font = Font(bold=bold, color=NAVY if bold else "000000", size=11 if bold else 10)
        if not bold:
            c.fill = fill
            ws.row_dimensions[row].height = max(15, 15 * (len(text) // 110 + 1))
        row += 1
    return row + 1


def _read_me(wb, title, sections):
    ws = wb.active
    ws.title = "Read Me"
    _title(ws, title, f"Generated {datetime.now():%d %b %Y, %H:%M}")
    for k in range(1, 9):
        ws.column_dimensions[get_column_letter(k)].width = 16
    row = 4
    for heading, lines in sections:
        row = _text_block(ws, row, [(heading, True)] + [(t, False) for t in lines])
    return ws


def _yes_no_fill(v):
    return GOOD_FILL if v == "Yes" else BAD_FILL if v == "No" else None


def _add_image(ws, path, anchor, width=None):
    img = Image(str(path))
    if width:
        img.height = img.height * width / img.width
        img.width = width
    ws.add_image(img, anchor)


# ------------------------------------------------------ training report
def write_training_report(path, predictions, summary, benchmark_tables, importance, ingredient_table,
                          figures, metadata):
    wb = Workbook()
    _read_me(wb, "Shampoo formulation model - predictions & performance", [
        ("What is in this workbook", [
            "Model Summary - the chosen model for each property and how accurate it is, in plain words.",
            "All Predictions - one row per lab formulation (812). Every prediction here is OUT-OF-FOLD: "
            "it was made by a model that never saw that formulation's ingredient recipe, so the numbers "
            "reflect how the model behaves on genuinely new ingredient combinations.",
            "Model Comparison - every model we tried, under three validation tests.",
            "Charts - predicted-versus-measured plots.   Feature Importance - what the models rely on.   "
            "Ingredients - the 18 ingredients and their chemistry.",
        ]),
        ("How to read the predictions", [
            "Stability: 'P(stable)' is the model's confidence that the formulation stays phase-stable. "
            "50% or more is called 'stable'.",
            "Viscosity (mPa.s, measured at 10 1/s) and Turbidity (NTU, haziness) are only defined for stable "
            "formulations, so unstable rows are left blank.",
            "Each viscosity / turbidity prediction comes with an 80% range: in about 8 of 10 cases the measured "
            "value falls between 'Low' and 'High'.",
            "'Error factor' = how many times too high or too low the prediction was (1.0 = perfect, 2.0 = off by 2x). "
            "Viscosity spans 1 to 9,000 mPa.s, so a factor is a fairer yardstick than an absolute difference.",
        ]),
        ("Please keep in mind", [
            "Viscosity is genuinely hard to predict from composition alone. Expect predictions to be right "
            "within a factor of ~3 on average. Use them to shortlist candidates, then confirm in the lab.",
            "Models know only the 18 BASF ingredients and the concentration ranges in the dataset.",
        ]),
    ])

    # ---- Model Summary
    ws = wb.create_sheet("Model Summary")
    _title(ws, "Model summary", "Scores are from the 'New recipe' validation - the realistic test.")
    summary_df = pd.DataFrame(summary)
    row = _write_table(ws, summary_df, 4, widths={"What it predicts": 30, "Chosen model": 26,
                                                  "How good is it?": 90, "Baseline (guessing the average)": 40})
    for r in range(5, 5 + len(summary_df)):
        for c in (3, 4):
            ws.cell(row=r, column=c).alignment = Alignment(wrap_text=True, vertical="top")
        ws.row_dimensions[r].height = 62
    meta_rows = pd.DataFrame({"Item": ["Formulations in dataset", "Stable formulations",
                                       "Viscosity measured at shear rate (1/s)", "Model trained on"],
                              "Value": [metadata["n_rows"], metadata["n_stable"],
                                        metadata["shear_rate"], metadata["trained_at"]]})
    _write_table(ws, meta_rows, row + 1, widths={"Item": 38, "Value": 22})

    # ---- All Predictions
    ws = wb.create_sheet("All Predictions")
    _title(ws, "Predictions for every lab formulation (out-of-fold)")
    _write_table(ws, predictions, 3,
                 formats={"P(stable) %": "0", "Measured viscosity (mPa.s)": "#,##0.0",
                          "Predicted viscosity (mPa.s)": "#,##0.0", "Viscosity low": "#,##0.0",
                          "Viscosity high": "#,##0.0", "Viscosity error factor": "0.00",
                          "Measured turbidity (NTU)": "#,##0.0", "Predicted turbidity (NTU)": "#,##0.0",
                          "Turbidity low": "#,##0.0", "Turbidity high": "#,##0.0",
                          "Turbidity error factor": "0.00"},
                 widths={"Formulation": 70, "ID": 7},
                 fills={"Stability correct?": _yes_no_fill, "Viscosity within 2x?": _yes_no_fill,
                        "Turbidity within 2x?": _yes_no_fill})
    ws.freeze_panes = "C4"
    ws.auto_filter.ref = f"A3:{get_column_letter(predictions.shape[1])}{len(predictions) + 3}"

    # ---- Model Comparison
    ws = wb.create_sheet("Model Comparison")
    _title(ws, "Every model we tried",
           "Random 5-fold is optimistic (near-duplicate formulations leak). 'New recipe' picks the winner.")
    row = 4
    for name, df in benchmark_tables.items():
        ws.cell(row=row, column=1, value=name).font = Font(bold=True, size=13, color=NAVY)
        fmt = {c: "0.000" for c in df.columns if c not in ("Model", "Validation")}
        for c in ("Accuracy (%)", "Balanced accuracy (%)", "Within 2x (%)"):
            fmt[c] = "0.0"
        row = _write_table(ws, df, row + 1, formats=fmt, widths={"Model": 26, "Validation": 24})
    ws.column_dimensions["A"].width = 26

    # ---- Charts
    ws = wb.create_sheet("Charts")
    _title(ws, "Predicted vs measured")
    _add_image(ws, figures["viscosity"], "A3", 480)
    _add_image(ws, figures["turbidity"], "J3", 480)
    _add_image(ws, figures["stability"], "A28", 800)
    _add_image(ws, figures["comparison"], "A52", 1100)

    # ---- Feature importance
    ws = wb.create_sheet("Feature Importance")
    _title(ws, "What the models rely on", "Share of decisions attributed to each input (tree-based importance).")
    _write_table(ws, importance, 4, formats={c: "0.0%" for c in importance.columns if c not in ("Feature", "Type")},
                 widths={"Feature": 30, "Type": 22})
    _add_image(ws, figures["importance_viscosity"], "G4", 460)
    _add_image(ws, figures["importance_stability"], "G30", 460)

    # ---- Ingredients
    ws = wb.create_sheet("Ingredients")
    _title(ws, "The 18 ingredients", "Chemistry from the BASF supplier table.")
    ing = ingredient_table.reset_index().rename(columns={
        "index": "Ingredient", "type": "Role", "inci_name": "INCI name", "density_g_ml": "Density (g/mL)",
        "is_sulfate_free": "Sulfate free", "is_ethoxylate_free": "Ethoxylate free",
        "surf_type": "Surfactant class", "active_matter_pct": "Active matter (%)",
        "chain_length": "Mean chain length"})
    _write_table(ws, ing, 4, widths={"Ingredient": 24, "INCI name": 48})
    _save(wb, path)


# ------------------------------------------------------- new predictions
def write_new_predictions(path, table, notes_text):
    wb = Workbook()
    _read_me(wb, "Predictions for new formulations", [
        ("How to read the 'Predictions' sheet", [
            "P(stable) %: the model's confidence the formulation stays phase-stable (50%+ is called stable).",
            "Viscosity (mPa.s, at 10 1/s) and turbidity (NTU): what you would measure IF the formulation is stable. "
            "'Low'/'High' bound an 80% prediction range; typical accuracy is within a factor of ~3 for viscosity.",
            "Check: lists anything unusual about the input - for example an ingredient amount outside the range "
            "the model was trained on. Those predictions are extrapolations; trust them less.",
        ]),
        ("Reminder", [notes_text]),
    ])
    ws = wb.create_sheet("Predictions")
    _title(ws, "Predictions")
    fills = {"Stable?": _yes_no_fill, "Check": lambda v: WARN_FILL if v and v != "OK" else GOOD_FILL}
    _write_table(ws, table, 3,
                 formats={"P(stable) %": "0", "Viscosity (mPa.s)": "#,##0.0", "Viscosity low": "#,##0.0",
                          "Viscosity high": "#,##0.0", "Turbidity (NTU)": "#,##0.0",
                          "Turbidity low": "#,##0.0", "Turbidity high": "#,##0.0"},
                 widths={"Check": 60, "Name": 24}, fills=fills)
    ws.freeze_panes = "B4"
    _save(wb, path)


# ------------------------------------------------------------ optimizer
def write_optimizer_report(path, suggestions, settings, cost_note):
    wb = Workbook()
    _read_me(wb, "Formulation optimizer - suggested recipes", [
        ("What this is", [
            "The optimizer searched thousands of ingredient combinations and concentrations, scored each with the "
            "trained models, and kept the ones that hit your target viscosity, are predicted stable, and cost the least.",
            "Amounts are weight-% of each ingredient AS SUPPLIED; water makes up the rest (100% total).",
        ]),
        ("How to read 'Suggestions'", [
            "Meets target? - 'Yes' means predicted viscosity is within your tolerance AND P(stable) is above your minimum. "
            "If 'No', the 'Why not?' column says which requirement was missed (the closest compromises are shown).",
            "Viscosity low/high - 80% prediction range. Cost is $/kg of finished product.",
            "These are model predictions, not lab results: make the top few in the lab to confirm.",
        ]),
        ("Cost warning", [cost_note]),
    ])
    ws = wb.create_sheet("Suggestions")
    _title(ws, "Suggested formulations (best first)")
    _write_table(ws, suggestions, 3,
                 formats={**{c: "0.00" for c in suggestions.columns if c.endswith("wt%")},
                          "P(stable) %": "0", "Predicted viscosity (mPa.s)": "#,##0.0",
                          "Viscosity low": "#,##0.0", "Viscosity high": "#,##0.0",
                          "Predicted turbidity (NTU)": "#,##0.0", "Cost ($/kg)": "0.000"},
                 widths={"Surfactant 1": 22, "Surfactant 2": 22, "Polymer": 20, "Thickener": 12, "Why not?": 48},
                 fills={"Meets target?": _yes_no_fill})
    ws.freeze_panes = "B4"
    ws = wb.create_sheet("Search Settings")
    _title(ws, "Settings used")
    _write_table(ws, pd.DataFrame(list(settings.items()), columns=["Setting", "Value"]), 3,
                 widths={"Setting": 40, "Value": 40})
    _save(wb, path)


# ------------------------------------------------------------- template
def write_input_template(path, examples: pd.DataFrame):
    wb = Workbook()
    ws = wb.active
    ws.title = "Formulations"
    cols = ["Name"] + INGREDIENTS
    for j, name in enumerate(cols, start=1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(j)].width = 14 if j > 1 else 24
    ws.row_dimensions[1].height = 45
    for i, (_, r) in enumerate(examples.iterrows(), start=2):
        ws.cell(row=i, column=1, value=r["Name"])
        for j, name in enumerate(INGREDIENTS, start=2):
            v = float(r[name])
            if v > 0:
                ws.cell(row=i, column=j, value=round(v, 2))
    ws.freeze_panes = "B2"
    info = wb.create_sheet("Instructions")
    _title(info, "How to use this template")
    info.column_dimensions["A"].width = 120
    steps = [
        "1. One row per formulation. Type the amount of each ingredient in weight-% (as supplied); leave unused cells blank.",
        "2. Use exactly 2 surfactants, 1 polymer and 1 thickener per row - that is what the models were trained on.",
        "3. Do not enter water; it is calculated as the remainder.",
        "4. The first rows are example formulations from the training data - overwrite or delete them.",
        "5. Run:  python predict.py templates/new_formulations_template.xlsx",
        "6. Open outputs/new_formulation_predictions.xlsx.",
    ]
    for i, s in enumerate(steps, start=3):
        info.cell(row=i, column=1, value=s).alignment = Alignment(wrap_text=True)
    _save(wb, path)
