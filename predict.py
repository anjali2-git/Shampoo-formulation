"""
predict.py  -  STEP 2: predict stability, viscosity and turbidity for YOUR formulations.

    python predict.py templates/new_formulations_template.xlsx
    python predict.py my_recipes.csv --output outputs/my_predictions.xlsx

Input: an Excel or CSV file, one row per formulation, with a 'Name' column and one
column per ingredient holding its weight-% (blank = not used). Water is the remainder.
Output: a formatted Excel file (default outputs/new_formulation_predictions.xlsx).
"""

import argparse

import joblib
import numpy as np
import pandas as pd

from src.config import INGREDIENTS, MODEL_BUNDLE, OUTPUT_DIR
from src.excel_report import write_new_predictions

REMINDER = ("Predictions come from models trained on 812 lab formulations. Viscosity is typically predicted "
            "within a factor of ~3 and stability about 4 times in 5. Use them to shortlist, then test in the lab.")


def read_input(path):
    df = pd.read_csv(path) if str(path).lower().endswith(".csv") else pd.read_excel(path, sheet_name=0)
    unknown = [c for c in df.columns if c not in INGREDIENTS and c != "Name"]
    if unknown:
        print(f"Ignoring unrecognised columns: {unknown}")
    if "Name" not in df.columns:
        df.insert(0, "Name", [f"Formulation {i + 1}" for i in range(len(df))])
    df = df.dropna(subset=INGREDIENTS, how="all").reset_index(drop=True)
    comp = df.reindex(columns=INGREDIENTS).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df["Name"].astype(str), comp


def predict_table(predictor, names, comp):
    pred = predictor.predict(comp)
    notes = predictor.check_inputs(comp)
    text = comp.apply(lambda r: " + ".join(f"{n} {r[n]:.1f}%" for n in INGREDIENTS if r[n] > 0), axis=1)
    return pd.DataFrame({
        "Name": names, "Formulation": text, "P(stable) %": 100 * pred["p_stable"],
        "Stable?": np.where(pred["p_stable"] >= 0.5, "Yes", "No"),
        "Viscosity (mPa.s)": pred["viscosity"], "Viscosity low": pred["viscosity_low"],
        "Viscosity high": pred["viscosity_high"], "Turbidity (NTU)": pred["turbidity"],
        "Turbidity low": pred["turbidity_low"], "Turbidity high": pred["turbidity_high"],
        "Check": [n or "OK" for n in notes]})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="Excel (.xlsx) or CSV file of formulations")
    ap.add_argument("--output", default=str(OUTPUT_DIR / "new_formulation_predictions.xlsx"))
    a = ap.parse_args()
    if not MODEL_BUNDLE.exists():
        raise SystemExit("No trained models found. Run:  python train.py")
    predictor = joblib.load(MODEL_BUNDLE)
    names, comp = read_input(a.input)
    table = predict_table(predictor, names, comp)
    OUTPUT_DIR.mkdir(exist_ok=True)
    write_new_predictions(a.output, table, REMINDER)
    print(table[["Name", "P(stable) %", "Viscosity (mPa.s)", "Turbidity (NTU)", "Check"]].round(1).to_string(index=False))
    print(f"\nSaved {a.output}")


if __name__ == "__main__":
    main()
