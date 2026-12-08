"""
optimizer.py
------------
Finds formulations that hit a target viscosity, are predicted stable, and are cheap.

The search is deliberately simple and easy to explain:

  Stage 1  SCREEN   For every allowed ingredient combination (2 surfactants x
                    1 polymer x 1 thickener = up to 528 combos) try a few
                    random concentration sets and score them.
  Stage 2  REFINE   Take the most promising combos and zoom in: sample
                    around the best point found so far, three times, with a
                    shrinking search radius.

Scoring (lower = better)
    closeness  = |log10(predicted viscosity / target)| / tolerance
    cost term  = cost per kg / typical cost
    score      = (1 - cost_priority) * closeness + cost_priority * cost term
Candidates that break a hard rule (viscosity outside tolerance, P(stable) too
low, turbidity too high) get a large penalty, so "meets target" candidates
always rank above ones that do not.

Everything is evaluated in batches (thousands of formulations per model call),
which is what keeps this fast enough for an interactive app.
"""

import itertools

import numpy as np
import pandas as pd

from .config import (COSTS_CSV, INGREDIENTS, POLYMERS, SURFACTANTS, THICKENERS)

PENALTY = 100.0


def load_costs(path=COSTS_CSV) -> dict:
    df = pd.read_csv(path)
    return dict(zip(df["trade_name"], df["cost_usd_per_kg"]))


def all_combos(predictor, ethoxylate_free=False):
    """All (surfactant pair, polymer, thickener) choices. `ethoxylate_free` removes ethoxylated
    SURFACTANTS only - both thickeners in the dataset contain Laureth-2, so they cannot be filtered."""
    table = predictor.ingredient_table
    surfactants = [n for n in SURFACTANTS if table.loc[n, "is_ethoxylate_free"] or not ethoxylate_free]
    return list(itertools.product(itertools.combinations(surfactants, 2), POLYMERS, THICKENERS))


class _Sampler:
    """Draws random concentration sets that stay inside what the models were trained on."""

    def __init__(self, predictor, rng):
        self.r = predictor.train_ranges
        self.rng = rng

    def _valid(self, comp):
        tot_s = comp.iloc[:, :2].sum(axis=1)
        tot = comp.sum(axis=1)
        lo_s, hi_s = self.r["_total_surfactant"]
        lo_t, hi_t = self.r["_total_ingredients"]
        return (tot_s.between(lo_s, hi_s)) & (tot.between(lo_t, hi_t))

    def draw(self, combo, n, centre=None, spread=None):
        """Return an (n, 4) DataFrame: amounts of [surf1, surf2, polymer, thickener]."""
        (s1, s2), poly, thick = combo
        names = [s1, s2, poly, thick]
        lo = np.array([self.r[x][0] for x in names]); hi = np.array([self.r[x][1] for x in names])
        out = []
        for _ in range(6):                                    # oversample, keep valid ones
            if centre is None:
                x = self.rng.uniform(lo, hi, size=(n * 3, 4))
            else:
                x = np.clip(self.rng.normal(centre, spread * (hi - lo), size=(n * 3, 4)), lo, hi)
            df = pd.DataFrame(x, columns=names)
            out.append(df[self._valid(df).values])
            if sum(len(o) for o in out) >= n:
                break
        res = pd.concat(out).head(n).reset_index(drop=True)
        if res.empty:                                          # extremely unlikely, keep going gracefully
            res = pd.DataFrame([lo + (hi - lo) / 2], columns=names)
        return res


def _to_comp(parts: pd.DataFrame, combo_ids: pd.Series, combos) -> pd.DataFrame:
    """Turn the (n,4) amounts plus the combo index into a full 18-ingredient table."""
    comp = pd.DataFrame(0.0, index=parts.index, columns=INGREDIENTS)
    for k, combo in enumerate(combos):
        rows = combo_ids.values == k
        if not rows.any():
            continue
        (s1, s2), poly, thick = combo
        sub = parts.loc[rows]
        comp.loc[rows, s1] = sub.iloc[:, 0].values
        comp.loc[rows, s2] = sub.iloc[:, 1].values
        comp.loc[rows, poly] = sub.iloc[:, 2].values
        comp.loc[rows, thick] = sub.iloc[:, 3].values
    return comp


def suggest_formulations(predictor, target_viscosity, tolerance_pct=25.0, min_p_stable=0.7,
                         cost_priority=0.5, max_turbidity=None, ethoxylate_free=False,
                         n_refine=20, n_screen=120, top_k=10, costs=None, seed=42, progress=None):
    """Main entry point. Returns a DataFrame of ranked suggestions (best first)."""
    costs = costs or load_costs()
    rng = np.random.default_rng(seed)
    sampler = _Sampler(predictor, rng)
    combos = all_combos(predictor, ethoxylate_free)
    if not combos:
        raise ValueError("No ingredient combination left after applying the filters.")
    tol_log = np.log10(1 + tolerance_pct / 100.0)
    cost_vec = pd.Series({n: costs.get(n, 0.0) for n in INGREDIENTS})

    def score(comp):
        pred = predictor.predict(comp)
        cost = (comp.mul(cost_vec, axis=1).sum(axis=1) + (100 - comp.sum(axis=1)) * costs.get("water", 0.0)) / 100
        err = np.abs(np.log10(pred["viscosity"] / target_viscosity))
        viol = (np.clip(err - tol_log, 0, None) / tol_log
                + np.clip(min_p_stable - pred["p_stable"], 0, None) / 0.1)
        if max_turbidity is not None:
            viol = viol + np.clip(pred["turbidity"] - max_turbidity, 0, None) / max_turbidity
        pred["cost"], pred["err"], pred["feasible"] = cost, err, viol <= 0
        pred["viol"] = viol
        return pred

    def objective(pred, cost_ref):
        return ((1 - cost_priority) * pred["err"] / tol_log + cost_priority * pred["cost"] / cost_ref
                + PENALTY * pred["viol"])

    # ---------------------------------------------------------- stage 1: screen
    if progress: progress(0.05, "Screening ingredient combinations...")
    parts, ids = [], []
    for k, combo in enumerate(combos):
        d = sampler.draw(combo, n_screen)
        parts.append(d.set_axis(range(4), axis=1)); ids.append(np.full(len(d), k))
    parts = pd.concat(parts, ignore_index=True)
    ids = pd.Series(np.concatenate(ids))
    comp = _to_comp(parts, ids, combos)
    pred = score(comp)
    cost_ref = float(pred["cost"].median())
    pred["obj"] = objective(pred, cost_ref)
    pred["combo"] = ids.values
    best_per_combo = pred.groupby("combo")["obj"].idxmin()
    ranked = pred.loc[best_per_combo].sort_values("obj")
    finalists = ranked.head(n_refine)

    # ---------------------------------------------------------- stage 2: refine
    results = []
    for i, (idx, row) in enumerate(finalists.iterrows()):
        if progress: progress(0.2 + 0.75 * i / len(finalists), f"Refining candidate {i + 1} of {len(finalists)}...")
        k = int(row["combo"]); combo = combos[k]
        best_amounts = parts.loc[idx].values.astype(float)
        best_obj = row["obj"]
        pool = [(comp.loc[[idx]], pred.loc[[idx]])]
        for spread in (0.10, 0.05, 0.025):
            d = sampler.draw(combo, 400, centre=best_amounts, spread=spread).set_axis(range(4), axis=1)
            c = _to_comp(d, pd.Series(np.zeros(len(d), dtype=int)), [combo])
            p = score(c); p["obj"] = objective(p, cost_ref)
            pool.append((c, p))
            j = p["obj"].idxmin()
            if p.loc[j, "obj"] < best_obj:
                best_obj, best_amounts = p.loc[j, "obj"], d.loc[j].values.astype(float)
        comp_all = pd.concat([c for c, _ in pool], ignore_index=True)
        pred_all = pd.concat([p for _, p in pool], ignore_index=True)
        j = pred_all["obj"].idxmin()
        results.append((combo, comp_all.loc[j], pred_all.loc[j]))

    # ---------------------------------------------------------------- tidy up
    def why_not(p):
        """Plain-English reasons a candidate misses the brief (empty when it meets it)."""
        notes = []
        if p["err"] > tol_log:
            notes.append(f"viscosity {100 * (p['viscosity'] / target_viscosity - 1):+.0f}% from target")
        if p["p_stable"] < min_p_stable:
            notes.append(f"stability {100 * p['p_stable']:.0f}% < {100 * min_p_stable:.0f}% minimum")
        if max_turbidity is not None and p["turbidity"] > max_turbidity:
            notes.append(f"turbidity {p['turbidity']:.0f} NTU > {max_turbidity:g}")
        return "; ".join(notes)

    rows = []
    for combo, c, p in results:
        (s1, s2), poly, thick = combo
        rows.append({
            "Surfactant 1": s1, "Surfactant 1 wt%": c[s1], "Surfactant 2": s2, "Surfactant 2 wt%": c[s2],
            "Polymer": poly, "Polymer wt%": c[poly], "Thickener": thick, "Thickener wt%": c[thick],
            "Water wt%": 100 - c.sum(),
            "Predicted viscosity (mPa.s)": p["viscosity"], "Viscosity low": p["viscosity_low"],
            "Viscosity high": p["viscosity_high"], "Off target (%)": 100 * (p["viscosity"] / target_viscosity - 1),
            "P(stable) %": 100 * p["p_stable"], "Predicted turbidity (NTU)": p["turbidity"],
            "Cost ($/kg)": p["cost"], "Meets target?": "Yes" if p["feasible"] else "No",
            "Why not?": why_not(p), "_obj": p["obj"],
        })
    out = pd.DataFrame(rows).sort_values("_obj").drop(columns="_obj").head(top_k).reset_index(drop=True)
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    if progress: progress(1.0, "Done")
    return out


COST_NOTE = ("Ingredient costs in data/ingredient_costs.csv are PLACEHOLDER estimates, not supplier quotes. "
             "Cost rankings are only meaningful once you replace them with real prices.")
