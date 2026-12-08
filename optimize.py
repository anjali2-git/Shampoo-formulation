"""
optimize.py  -  STEP 3: suggest formulations for a target viscosity.

    python optimize.py --target 500
    python optimize.py --target 2000 --tolerance 15 --min-stability 0.8 --cost-priority 0.8 --top 15
    python optimize.py --target 300 --ethoxylate-free

Writes outputs/optimizer_suggestions.xlsx
"""

import argparse
import time

import joblib

from src.config import MODEL_BUNDLE, OUTPUT_DIR
from src.excel_report import write_optimizer_report
from src.optimizer import COST_NOTE, suggest_formulations


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=float, required=True, help="target viscosity in mPa.s (at 10 1/s)")
    ap.add_argument("--tolerance", type=float, default=25, help="allowed +/- %% around the target (default 25)")
    ap.add_argument("--min-stability", type=float, default=0.7, help="minimum P(stable), 0-1 (default 0.7)")
    ap.add_argument("--cost-priority", type=float, default=0.5, help="0 = closest to target, 1 = cheapest (default 0.5)")
    ap.add_argument("--max-turbidity", type=float, default=None, help="optional turbidity cap in NTU")
    ap.add_argument("--ethoxylate-free", action="store_true", help="exclude ethoxylated surfactants (both thickeners are ethoxylated, so they stay)")
    ap.add_argument("--top", type=int, default=10, help="how many suggestions to keep (default 10)")
    ap.add_argument("--output", default=str(OUTPUT_DIR / "optimizer_suggestions.xlsx"))
    a = ap.parse_args()

    if not MODEL_BUNDLE.exists():
        raise SystemExit("No trained models found. Run:  python train.py")
    predictor = joblib.load(MODEL_BUNDLE)

    t = time.time()
    res = suggest_formulations(
        predictor, a.target, tolerance_pct=a.tolerance, min_p_stable=a.min_stability,
        cost_priority=a.cost_priority, max_turbidity=a.max_turbidity, ethoxylate_free=a.ethoxylate_free,
        top_k=a.top, progress=lambda f, m: print(f"  [{f:4.0%}] {m}", end="\r"))
    print(" " * 60, end="\r")

    settings = {"Target viscosity (mPa.s)": a.target, "Tolerance (+/- %)": a.tolerance,
                "Minimum P(stable)": a.min_stability, "Cost priority (0-1)": a.cost_priority,
                "Maximum turbidity (NTU)": a.max_turbidity if a.max_turbidity else "none",
                "Ethoxylate-free surfactants only": "yes" if a.ethoxylate_free else "no",
                "Search time (s)": round(time.time() - t, 1)}
    OUTPUT_DIR.mkdir(exist_ok=True)
    write_optimizer_report(a.output, res, settings, COST_NOTE)
    n_ok = int((res["Meets target?"] == "Yes").sum())
    print(f"{n_ok} of {len(res)} suggestions meet the target. Saved {a.output}")
    if n_ok == 0:
        print("Nothing met every requirement - showing the closest compromises (see 'Why not?' in the Excel file).\n"
              "Try a wider --tolerance or a lower --min-stability. Very high viscosities (>1000 mPa.s) are rare in the training data.")
    print(res[["Rank", "Surfactant 1", "Surfactant 2", "Polymer", "Thickener",
               "Predicted viscosity (mPa.s)", "P(stable) %", "Cost ($/kg)", "Meets target?"]]
          .round(2).to_string(index=False))


if __name__ == "__main__":
    main()
