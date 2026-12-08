"""
features.py
-----------
Turns a formulation (wt% of each ingredient) into the numbers the models see.

Why not RDKit fingerprints?  There are only 18 ingredients, and the BASF
supplier table already gives *measured* chemistry for every surfactant
(charge type, active matter %, average alkyl-chain length). Those are far more
trustworthy than SMILES guessed for a trade-name mixture, and they need no
extra install. The features are grouped in four families:

  1. Raw amounts        wt% of each of the 18 ingredients
  2. Totals             total surfactant / polymer / thickener / water
  3. Surfactant chemistry  share of each charge type, mean chain length,
                        mean active matter (all weighted by wt%)
  4. Interactions       polymer-to-anionic ratio, thickener-to-surfactant
                        ratio, ... (cationic polymer + anionic surfactant
                        form complexes - the main driver of haze/instability)
"""

import re
import numpy as np
import pandas as pd

from .config import (BASF_CSV, REFERENCE_CSV, INGREDIENTS, SURFACTANTS,
                     POLYMERS, THICKENERS)

SURF_TYPES = ["anionic", "non-ionic", "amphoteric", "amino-acid", "cationic"]


def _midpoint(text):
    """'31-41' -> 36.0, '92.5' -> 92.5"""
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", str(text))]
    return float(np.mean(nums)) if nums else np.nan


def load_ingredient_table() -> pd.DataFrame:
    """One row per ingredient with type, density, and (surfactants) BASF chemistry."""
    ref = pd.read_csv(REFERENCE_CSV).set_index("trade_name")
    basf = pd.read_csv(BASF_CSV, encoding="utf-8-sig")
    basf["trade_name"] = basf["trade_name"].str.replace("®", "", regex=False).str.strip()
    basf = basf.set_index("trade_name")

    table = pd.DataFrame(index=INGREDIENTS)
    table["type"] = ref["type"]
    table["inci_name"] = ref["inci_name"]
    table["density_g_ml"] = ref["density_g_per_ml"]
    table["is_sulfate_free"] = ref["is_sulfate_free"].astype(bool)
    table["is_ethoxylate_free"] = ref["is_ethoxylate_free"].astype(bool)
    table["surf_type"] = basf["surf_type"].str.strip()
    table["active_matter_pct"] = basf["active_matter (%)"].apply(_midpoint)
    table["chain_length"] = basf["(CH2)x"]
    return table


def build_features(comp: pd.DataFrame, table: pd.DataFrame = None) -> pd.DataFrame:
    """Vectorised: `comp` has one row per formulation and (at least) the 18
    ingredient columns in wt%. Missing ingredient columns are treated as 0."""
    if table is None:
        table = load_ingredient_table()
    W = comp.reindex(columns=INGREDIENTS).fillna(0.0).astype(float)
    eps = 1e-6

    X = pd.DataFrame(index=comp.index)

    # 1. raw amounts
    for name in INGREDIENTS:
        X[f"wt_{name}"] = W[name]

    # 2. totals
    surf = W[SURFACTANTS].sum(axis=1)
    X["total_surfactant"] = surf
    X["total_polymer"] = W[POLYMERS].sum(axis=1)
    X["total_thickener"] = W[THICKENERS].sum(axis=1)
    X["water"] = 100.0 - W.sum(axis=1)

    # 3. surfactant chemistry
    for t in SURF_TYPES:
        members = [s for s in SURFACTANTS if table.loc[s, "surf_type"] == t]
        X[f"wt_{t}"] = W[members].sum(axis=1)
        X[f"share_{t}"] = X[f"wt_{t}"] / (surf + eps)
    chain = table.loc[SURFACTANTS, "chain_length"]
    active = table.loc[SURFACTANTS, "active_matter_pct"]
    X["mean_chain_length"] = (W[SURFACTANTS] * chain).sum(axis=1) / (surf + eps)
    X["mean_active_matter"] = (W[SURFACTANTS] * active).sum(axis=1) / (surf + eps)
    X["active_surfactant"] = (W[SURFACTANTS] * active / 100).sum(axis=1)

    # 4. interactions
    anionic_like = X["wt_anionic"] + X["wt_amino-acid"]
    X["polymer_per_anionic"] = X["total_polymer"] / (anionic_like + 1.0)
    X["polymer_per_surfactant"] = X["total_polymer"] / (surf + eps)
    X["thickener_per_surfactant"] = X["total_thickener"] / (surf + eps)
    X["polymer_x_anionic"] = X["total_polymer"] * X["share_anionic"]
    return X


def feature_groups() -> dict:
    """Used to colour the feature-importance plot."""
    return {
        "Raw amounts": [f"wt_{n}" for n in INGREDIENTS],
        "Totals": ["total_surfactant", "total_polymer", "total_thickener", "water"],
        "Surfactant chemistry": ([f"wt_{t}" for t in SURF_TYPES] + [f"share_{t}" for t in SURF_TYPES]
                                 + ["mean_chain_length", "mean_active_matter", "active_surfactant"]),
        "Interactions": ["polymer_per_anionic", "polymer_per_surfactant",
                         "thickener_per_surfactant", "polymer_x_anionic"],
    }


if __name__ == "__main__":
    t = load_ingredient_table()
    print(t)
