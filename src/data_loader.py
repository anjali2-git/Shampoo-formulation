"""
data_loader.py
--------------
Reads the real shampoo-formulation dataset (Chitre et al., Scientific Data,
2024; 812 lab-made formulations) and turns it into one tidy table:

    one row  = one formulation
    columns  = wt% of each of the 18 ingredients, plus water, plus the
               measured results (stable?, viscosity, turbidity).

Notes on the raw JSON
  * Ingredient amounts are weight-% of the product *as supplied*, water makes
    up the rest (100 - sum).
  * Only stable formulations have rheology / turbidity measurements; the
    unstable ones are marked "NA".
  * Viscosity is stored as a whole curve (31 shear rates). We pick the value
    closest to VISCOSITY_SHEAR_RATE so every formulation has ONE number.
"""

import json
import numpy as np
import pandas as pd

from .config import (RAW_JSON, INGREDIENTS, SURFACTANTS, POLYMERS, THICKENERS,
                     VISCOSITY_SHEAR_RATE, VISCOSITY_FLOOR)


def _to_float(value):
    """'NA', '', None -> NaN, anything numeric -> float."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _viscosity_at_shear_rate(rheology_data, shear_rate=VISCOSITY_SHEAR_RATE):
    """Pick viscosity (mPa.s) at the measured shear rate closest to `shear_rate`."""
    if not isinstance(rheology_data, list):
        return np.nan
    curves = {}
    for block in rheology_data:
        curves.update(block)
    if "shear_rate" not in curves or "avg_viscosity" not in curves:
        return np.nan
    rates = np.array([_to_float(x) for x in curves["shear_rate"]])
    visc = np.array([_to_float(x) for x in curves["avg_viscosity"]])
    if np.isnan(rates).all() or np.isnan(visc).all():
        return np.nan
    idx = np.nanargmin(np.abs(rates - shear_rate))
    return max(VISCOSITY_FLOOR, visc[idx])


def _describe(row):
    """Readable recipe string, e.g. 'Dehyton ML 8.6% + Texapon SB 3 KC 6.5% + ...'."""
    parts = [f"{n} {row[n]:.1f}%" for n in INGREDIENTS if row[n] > 0]
    return " + ".join(parts)


def load_formulations(path=RAW_JSON) -> pd.DataFrame:
    """Return the tidy formulations table (see module docstring)."""
    with open(path) as f:
        raw = json.load(f)

    rows = []
    for item in raw:
        row = {"id": item["ID"]}
        for name in INGREDIENTS:
            row[name] = float(item.get(name, 0.0) or 0.0)
        row["stable"] = bool(item["Stability_Test"])
        row["viscosity_mpas"] = (_viscosity_at_shear_rate(item.get("Rheology_Data"))
                                 if row["stable"] else np.nan)
        row["turbidity_ntu"] = _to_float(item.get("Turbidity_NTU")) if row["stable"] else np.nan
        row["rheology_type"] = item.get("Rheology_Type", "NA")
        rows.append(row)

    df = pd.DataFrame(rows)
    df["water"] = 100.0 - df[INGREDIENTS].sum(axis=1)

    # Group labels used for *honest* cross-validation (see models.py):
    #   recipe    = exact set of 4 ingredients (concentrations may differ)
    #   subsystem = polymer + thickener pair (the paper's leave-one-out unit)
    def chosen(r, group):
        return "+".join(n for n in group if r[n] > 0)
    df["recipe"] = df.apply(lambda r: chosen(r, INGREDIENTS), axis=1)
    df["subsystem"] = df.apply(lambda r: chosen(r, POLYMERS) + " | " + chosen(r, THICKENERS), axis=1)
    df["formulation"] = df.apply(_describe, axis=1)
    return df


def composition_columns():
    """Names of the 18 ingredient columns, in a fixed order."""
    return list(INGREDIENTS)


if __name__ == "__main__":
    data = load_formulations()
    print(f"{len(data)} formulations, {data['stable'].sum()} stable")
    print(data[["id", "stable", "viscosity_mpas", "turbidity_ntu"]].head())
