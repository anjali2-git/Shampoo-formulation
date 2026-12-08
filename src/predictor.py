"""
predictor.py
------------
`ShampooPredictor` bundles everything needed to score a NEW formulation:
the three trained models, the ingredient table, the typical error of each
model (turned into a prediction range), and the concentration ranges seen in
training (used to warn when a request is an extrapolation).

It is saved with joblib by train.py and loaded by predict.py / optimize.py / app.py.
"""

import numpy as np
import pandas as pd

from .config import INGREDIENTS, SURFACTANTS, POLYMERS, THICKENERS
from .features import build_features


class ShampooPredictor:
    def __init__(self, stability_model, viscosity_model, turbidity_model, ingredient_table,
                 feature_columns, visc_resid_q, turb_resid_q, train_ranges, metadata):
        self.stability_model = stability_model
        self.viscosity_model = viscosity_model
        self.turbidity_model = turbidity_model
        self.ingredient_table = ingredient_table
        self.feature_columns = feature_columns
        self.visc_resid_q = visc_resid_q      # (10th, 90th percentile of log10 out-of-fold residual)
        self.turb_resid_q = turb_resid_q
        self.train_ranges = train_ranges      # {ingredient: (min, max) wt% when present}
        self.metadata = metadata

    # --------------------------------------------------------------- core
    def features(self, comp: pd.DataFrame) -> pd.DataFrame:
        X = build_features(comp, self.ingredient_table)
        return X.reindex(columns=self.feature_columns)

    def predict(self, comp: pd.DataFrame) -> pd.DataFrame:
        """comp: one row per formulation, columns = ingredient wt%.
        Returns a table with predicted stability, viscosity (+80% range) and turbidity."""
        X = self.features(comp)
        out = pd.DataFrame(index=comp.index)
        out["p_stable"] = self.stability_model.predict_proba(X)[:, 1]

        for key, model, q in [("viscosity", self.viscosity_model, self.visc_resid_q),
                              ("turbidity", self.turbidity_model, self.turb_resid_q)]:
            log_pred = model.predict(X)
            out[key] = 10 ** log_pred
            out[f"{key}_low"] = 10 ** (log_pred + q[0])
            out[f"{key}_high"] = 10 ** (log_pred + q[1])
        return out

    # ------------------------------------------------------------ sanity checks
    def check_inputs(self, comp: pd.DataFrame) -> list:
        """One plain-English warning string per row ('' when everything looks fine)."""
        W = comp.reindex(columns=INGREDIENTS).fillna(0.0)
        notes = []
        for _, r in W.iterrows():
            msg = []
            if (r[SURFACTANTS] > 0).sum() != 2:
                msg.append("models were trained on exactly 2 surfactants")
            if (r[POLYMERS] > 0).sum() != 1:
                msg.append("models were trained on exactly 1 polymer")
            if (r[THICKENERS] > 0).sum() != 1:
                msg.append("models were trained on exactly 1 thickener")
            if r.sum() >= 100:
                msg.append("ingredients add up to 100% or more")
            for name in INGREDIENTS:
                lo, hi = self.train_ranges[name]
                if r[name] > 0 and not (lo <= r[name] <= hi):
                    msg.append(f"{name} {r[name]:.1f}% is outside the trained range {lo:.1f}-{hi:.1f}%")
            notes.append("; ".join(msg))
        return notes
