"""
train.py  -  STEP 1: train the models and write the Excel prediction report.

    python train.py

What it does
  1. loads the 812 real formulations and builds features
  2. benchmarks several models for each property under 3 validation schemes
  3. picks the best model per property (using the 'New recipe' test)
  4. saves the final models to models/shampoo_models.joblib
  5. writes outputs/model_predictions.xlsx  (+ PNG charts in outputs/figures/)
  6. writes templates/new_formulations_template.xlsx for your own formulations
"""

import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from src import plots
from src.config import (FIGURE_DIR, INGREDIENTS, MODEL_BUNDLE, MODELS_DIR, OUTPUT_DIR,
                        TEMPLATE_DIR, VISCOSITY_SHEAR_RATE)
from src.data_loader import load_formulations
from src.excel_report import write_input_template, write_training_report
from src.features import build_features, feature_groups, load_ingredient_table
from src.models import SELECTION_SCHEME, benchmark, pick_best
from src.predictor import ShampooPredictor

warnings.filterwarnings("ignore")


def step(msg):
    print(f"\n>> {msg}")


def importance_of(model, X, y):
    """Tree importance if the model has it (or its tree member in a blend); otherwise permutation."""
    candidates = [model] + [m for _, m in getattr(model, "named_estimators_", {}).items()]
    for m in candidates:
        if hasattr(m, "feature_importances_"):
            return pd.Series(m.feature_importances_, index=X.columns)
    r = permutation_importance(model, X, y, n_repeats=5, random_state=0)
    return pd.Series(np.clip(r.importances_mean, 0, None), index=X.columns).pipe(lambda s: s / s.sum())


def error_factor(actual, pred):
    return np.where(pred >= actual, pred / actual, actual / pred)


def main():
    t0 = time.time()
    for d in (MODELS_DIR, OUTPUT_DIR, FIGURE_DIR, TEMPLATE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------ data
    step("Loading data")
    df = load_formulations()
    table = load_ingredient_table()
    X = build_features(df, table)
    stable = df["stable"].values
    print(f"   {len(df)} formulations ({stable.sum()} stable, {(~stable).sum()} unstable), {X.shape[1]} features")

    groups_all = {"recipe": df["recipe"].values, "subsystem": df["subsystem"].values}
    Xs = X[stable].reset_index(drop=True)
    groups_s = {k: v[stable] for k, v in groups_all.items()}
    y_stab = df["stable"].astype(int).values
    y_visc = np.log10(df.loc[stable, "viscosity_mpas"].values)
    y_turb = np.log10(df.loc[stable, "turbidity_ntu"].values)

    # ------------------------------------------------------ benchmarks
    step("Comparing models (validation by held-out ingredient recipes)")
    print("   Stability")
    tab_stab, oof_stab, zoo_c = benchmark("classification", X, y_stab, groups_all)
    print("   Viscosity")
    tab_visc, oof_visc, zoo_r = benchmark("regression", Xs, y_visc, groups_s)
    print("   Turbidity")
    tab_turb, oof_turb, _ = benchmark("regression", Xs, y_turb, groups_s)

    best = {"stability": pick_best(tab_stab, "classification"),
            "viscosity": pick_best(tab_visc, "regression"),
            "turbidity": pick_best(tab_turb, "regression")}
    print(f"\n   Chosen: {best}")

    # -------------------------------------------------- final models
    step("Fitting final models on all data")
    stab_model = clone(zoo_c[best["stability"]]).fit(X, y_stab)
    visc_model = clone(zoo_r[best["viscosity"]]).fit(Xs, y_visc)
    turb_model = clone(zoo_r[best["turbidity"]]).fit(Xs, y_turb)

    p_stab = oof_stab[best["stability"]]
    p_visc = oof_visc[best["viscosity"]]
    p_turb = oof_turb[best["turbidity"]]
    visc_q = tuple(np.percentile(y_visc - p_visc, [10, 90]))      # 80% prediction range
    turb_q = tuple(np.percentile(y_turb - p_turb, [10, 90]))

    ranges = {n: (float(df.loc[df[n] > 0, n].min()), float(df.loc[df[n] > 0, n].max())) for n in INGREDIENTS}
    # overall limits used by the optimizer to stay inside the region the models have seen
    ranges["_total_surfactant"] = (float(X["total_surfactant"].min()), float(X["total_surfactant"].max()))
    ranges["_total_ingredients"] = (float((100 - X["water"]).min()), float((100 - X["water"]).max()))
    metrics = {"stability": tab_stab, "viscosity": tab_visc, "turbidity": tab_turb}
    metadata = {"n_rows": len(df), "n_stable": int(stable.sum()), "shear_rate": VISCOSITY_SHEAR_RATE,
                "trained_at": datetime.now().strftime("%d %b %Y %H:%M"), "chosen": best,
                "metrics": {k: v[v["Validation"] == SELECTION_SCHEME].set_index("Model").loc[best[k]].to_dict()
                            for k, v in metrics.items()}}
    predictor = ShampooPredictor(stab_model, visc_model, turb_model, table, list(X.columns),
                                 visc_q, turb_q, ranges, metadata)
    joblib.dump(predictor, MODEL_BUNDLE)
    print(f"   saved {MODEL_BUNDLE.relative_to(MODEL_BUNDLE.parent.parent)}")

    # ------------------------------------------------- Excel report
    step("Writing Excel report and charts")
    def pick(tab, model):
        return tab[(tab.Model == model) & (tab.Validation == SELECTION_SCHEME)].iloc[0]

    ms, mv, mt = (pick(tab_stab, best["stability"]), pick(tab_visc, best["viscosity"]),
                  pick(tab_turb, best["turbidity"]))
    bv, bt = pick(tab_visc, "Mean (no model)"), pick(tab_turb, "Mean (no model)")
    share_unstable = 100 * (1 - y_stab.mean())
    summary = [
        {"What it predicts": "Phase stability (stable / unstable)", "Chosen model": best["stability"],
         "How good is it?": (f"Calls {ms['Accuracy (%)']:.0f}% of formulations correctly. ROC-AUC {ms['ROC-AUC']:.2f} "
                             "(0.50 = coin flip, 1.00 = perfect). Use P(stable) as a confidence, not a guarantee."),
         "Baseline (guessing the average)": f"Always answering 'unstable' is right {share_unstable:.0f}% of the time."},
        {"What it predicts": f"Viscosity at {VISCOSITY_SHEAR_RATE:g} 1/s (mPa.s)", "Chosen model": best["viscosity"],
         "How good is it?": (f"Typically off by a factor of {mv['Typical error (x factor)']:.1f}x; "
                             f"{mv['Within 2x (%)']:.0f}% of predictions land within 2x of the measured value "
                             f"(R2 {mv['R2 (log10)']:.2f} on the log scale)."),
         "Baseline (guessing the average)": f"Typical error {bv['Typical error (x factor)']:.1f}x; {bv['Within 2x (%)']:.0f}% within 2x."},
        {"What it predicts": "Turbidity (NTU)", "Chosen model": best["turbidity"],
         "How good is it?": (f"Typically off by a factor of {mt['Typical error (x factor)']:.1f}x; "
                             f"{mt['Within 2x (%)']:.0f}% within 2x (R2 {mt['R2 (log10)']:.2f} on the log scale)."),
         "Baseline (guessing the average)": f"Typical error {bt['Typical error (x factor)']:.1f}x; {bt['Within 2x (%)']:.0f}% within 2x."},
    ]

    # one row per formulation
    pred = pd.DataFrame({"ID": df["id"], "Formulation": df["formulation"]})
    pred["Measured stable?"] = np.where(df["stable"], "Yes", "No")
    pred["P(stable) %"] = 100 * p_stab
    pred["Predicted stable?"] = np.where(p_stab >= 0.5, "Yes", "No")
    pred["Stability correct?"] = np.where((p_stab >= 0.5) == df["stable"].values, "Yes", "No")
    for key, col, p, q in [("viscosity", "viscosity_mpas", p_visc, visc_q), ("turbidity", "turbidity_ntu", p_turb, turb_q)]:
        label = "Viscosity" if key == "viscosity" else "Turbidity"
        unit = "(mPa.s)" if key == "viscosity" else "(NTU)"
        for c in (f"Measured {key} {unit}", f"Predicted {key} {unit}", f"{label} low", f"{label} high",
                  f"{label} error factor", f"{label} within 2x?"):
            pred[c] = np.nan if "within" not in c else ""
        actual = df.loc[stable, col].values
        idx = np.where(stable)[0]
        pred.loc[idx, f"Measured {key} {unit}"] = actual
        pred.loc[idx, f"Predicted {key} {unit}"] = 10 ** p
        pred.loc[idx, f"{label} low"] = 10 ** (p + q[0])
        pred.loc[idx, f"{label} high"] = 10 ** (p + q[1])
        ef = error_factor(actual, 10 ** p)
        pred.loc[idx, f"{label} error factor"] = ef
        pred.loc[idx, f"{label} within 2x?"] = np.where(ef <= 2, "Yes", "No")
    pred = pred.rename(columns={"Measured viscosity (mPa.s)": "Measured viscosity (mPa.s)",
                                "Measured turbidity (NTU)": "Measured turbidity (NTU)",
                                "Predicted viscosity (mPa.s)": "Predicted viscosity (mPa.s)",
                                "Predicted turbidity (NTU)": "Predicted turbidity (NTU)"})
    pred = pred[["ID", "Formulation", "Measured stable?", "P(stable) %", "Predicted stable?", "Stability correct?",
                 "Measured viscosity (mPa.s)", "Predicted viscosity (mPa.s)", "Viscosity low", "Viscosity high",
                 "Viscosity error factor", "Viscosity within 2x?",
                 "Measured turbidity (NTU)", "Predicted turbidity (NTU)", "Turbidity low", "Turbidity high",
                 "Turbidity error factor", "Turbidity within 2x?"]]

    # feature importance
    fam = {f: k for k, fs in feature_groups().items() for f in fs}
    imp = pd.DataFrame({"Feature": X.columns, "Type": [fam.get(f, "") for f in X.columns]})
    imp["Stability"] = importance_of(stab_model, X, y_stab).values
    imp["Viscosity"] = importance_of(visc_model, Xs, y_visc).values
    imp["Turbidity"] = importance_of(turb_model, Xs, y_turb).values
    imp = imp.sort_values("Viscosity", ascending=False).reset_index(drop=True)

    # figures
    F = {k: FIGURE_DIR / f"{k}.png" for k in ["viscosity", "turbidity", "stability", "comparison",
                                              "importance_viscosity", "importance_stability"]}
    av, at = 10 ** y_visc, 10 ** y_turb
    plots.parity_plot(av, 10 ** p_visc,
                      f"Viscosity: predicted vs measured\n({best['viscosity']}, new-recipe validation)", "mPa.s", F["viscosity"])
    plots.parity_plot(at, 10 ** p_turb,
                      f"Turbidity: predicted vs measured\n({best['turbidity']}, new-recipe validation)", "NTU", F["turbidity"])
    plots.stability_plot(y_stab, p_stab, f"Stability ROC ({best['stability']})", F["stability"])
    plots.comparison_plot({"Stability": (tab_stab, "ROC-AUC"), "Viscosity": (tab_visc, "R2 (log10)"),
                           "Turbidity": (tab_turb, "R2 (log10)")}, F["comparison"])
    plots.importance_plot(imp.set_index("Feature")["Viscosity"], fam, "What drives viscosity predictions", F["importance_viscosity"])
    plots.importance_plot(imp.set_index("Feature")["Stability"], fam, "What drives stability predictions", F["importance_stability"])

    out = OUTPUT_DIR / "model_predictions.xlsx"
    write_training_report(out, pred, summary,
                          {"Stability (classification)": tab_stab.round(3), "Viscosity (regression)": tab_visc.round(3),
                           "Turbidity (regression)": tab_turb.round(3)},
                          imp, table, F, metadata)
    print(f"   saved outputs/{out.name}")

    # ---------------------------------------------------- template
    examples = df.loc[df["stable"]].sample(3, random_state=1).copy()
    examples["Name"] = [f"Example {i} (from dataset)" for i in range(1, 4)]
    write_input_template(TEMPLATE_DIR / "new_formulations_template.xlsx", examples)
    print("   saved templates/new_formulations_template.xlsx")

    print(f"\nDone in {time.time() - t0:.0f}s.")
    print(f"  Viscosity: typical error {mv['Typical error (x factor)']:.2f}x, R2 {mv['R2 (log10)']:.2f} "
          f"(mean-guess baseline: {bv['Typical error (x factor)']:.2f}x)")
    print(f"  Stability: accuracy {ms['Accuracy (%)']:.0f}%, AUC {ms['ROC-AUC']:.2f}")


if __name__ == "__main__":
    main()
