"""
app.py  -  point-and-click interface (Gradio).

    pip install gradio
    python app.py          # then open the printed local URL

Tab 1 "Find a formulation": give a target viscosity, get ranked recipes + an Excel download.
Tab 2 "Check my formulation": enter your own recipe, get predicted stability / viscosity / turbidity.
Run `python train.py` once first so models/ exists.
"""

import tempfile
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd

from predict import REMINDER, predict_table
from src.config import INGREDIENTS, MODEL_BUNDLE, POLYMERS, SURFACTANTS, THICKENERS
from src.excel_report import write_new_predictions, write_optimizer_report
from src.optimizer import COST_NOTE, suggest_formulations

if not MODEL_BUNDLE.exists():
    raise SystemExit("No trained models found. Run:  python train.py")
PREDICTOR = joblib.load(MODEL_BUNDLE)
META = PREDICTOR.metadata
TMP = Path(tempfile.mkdtemp(prefix="shampoo_"))

ACCURACY_TEXT = (
    f"**How reliable are the numbers?**  Trained on {META['n_rows']} lab formulations. "
    f"Stability is called correctly about {META['metrics']['stability']['Accuracy (%)']:.0f}% of the time; "
    f"viscosity is typically off by a factor of {META['metrics']['viscosity']['Typical error (x factor)']:.1f}x. "
    "Treat results as a shortlist to confirm in the lab. Costs are placeholders until you add real prices.")


def find_formulation(target, tolerance, min_stability, cost_priority, ethoxylate_free, progress=gr.Progress()):
    res = suggest_formulations(
        PREDICTOR, float(target), tolerance_pct=float(tolerance), min_p_stable=min_stability / 100,
        cost_priority=float(cost_priority), ethoxylate_free=bool(ethoxylate_free), top_k=10,
        progress=lambda f, m: progress(f, desc=m))
    settings = {"Target viscosity (mPa.s)": target, "Tolerance (+/- %)": tolerance,
                "Minimum P(stable) %": min_stability, "Cost priority (0-1)": cost_priority,
                "Ethoxylate-free surfactants only": "yes" if ethoxylate_free else "no"}
    path = TMP / "optimizer_suggestions.xlsx"
    write_optimizer_report(path, res, settings, COST_NOTE)
    shown = res.round(2)
    return shown, str(path)


def check_formulation(s1, a1, s2, a2, polymer, pa, thickener, ta):
    if s1 == s2:
        raise gr.Error("Choose two different surfactants.")
    comp = pd.DataFrame([{n: 0.0 for n in INGREDIENTS}])
    comp.loc[0, [s1, s2, polymer, thickener]] = [a1, a2, pa, ta]
    table = predict_table(PREDICTOR, pd.Series(["My formulation"]), comp)
    path = TMP / "my_prediction.xlsx"
    write_new_predictions(path, table, REMINDER)
    p = table.iloc[0]
    summary = (f"### {'Likely stable' if p['P(stable) %'] >= 50 else 'Likely UNSTABLE'} "
               f"({p['P(stable) %']:.0f}% confidence)\n"
               f"- **Viscosity:** {p['Viscosity (mPa.s)']:.0f} mPa.s (80% range {p['Viscosity low']:.0f} - {p['Viscosity high']:.0f})\n"
               f"- **Turbidity:** {p['Turbidity (NTU)']:.0f} NTU\n"
               f"- **Check:** {p['Check']}\n\n_Viscosity and turbidity apply only if the formulation is stable._")
    return summary, str(path)


with gr.Blocks(title="Shampoo Formulation Optimizer") as demo:
    gr.Markdown("# Shampoo Formulation Optimizer\nPredict stability, viscosity and turbidity of shampoo "
                "formulations, or search for the cheapest recipe that hits a target viscosity.")
    gr.Markdown(ACCURACY_TEXT)
    with gr.Tab("Find a formulation"):
        with gr.Row():
            with gr.Column():
                target = gr.Slider(2, 5000, value=500, label="Target viscosity (mPa.s, at 10 1/s)")
                tol = gr.Slider(5, 100, value=25, step=5, label="Allowed deviation from target (+/- %)")
                stab = gr.Slider(50, 95, value=70, step=5, label="Minimum stability confidence (%)")
                cost = gr.Slider(0, 1, value=0.5, label="Priority: closest to target (0)  <->  lowest cost (1)")
                eth = gr.Checkbox(label="Ethoxylate-free surfactants only")
                go = gr.Button("Suggest formulations", variant="primary")
            with gr.Column():
                table = gr.Dataframe(label="Top suggestions (amounts are wt% as supplied)")
                dl = gr.File(label="Download as Excel")
        go.click(find_formulation, [target, tol, stab, cost, eth], [table, dl])
    with gr.Tab("Check my formulation"):
        with gr.Row():
            with gr.Column():
                s1 = gr.Dropdown(SURFACTANTS, value=SURFACTANTS[6], label="Surfactant 1")
                a1 = gr.Number(value=9.0, label="Surfactant 1 (wt%)")
                s2 = gr.Dropdown(SURFACTANTS, value=SURFACTANTS[4], label="Surfactant 2")
                a2 = gr.Number(value=9.0, label="Surfactant 2 (wt%)")
                pol = gr.Dropdown(POLYMERS, value=POLYMERS[0], label="Polymer")
                pa = gr.Number(value=1.5, label="Polymer (wt%)")
                thk = gr.Dropdown(THICKENERS, value=THICKENERS[1], label="Thickener")
                ta = gr.Number(value=3.0, label="Thickener (wt%)")
                chk = gr.Button("Predict", variant="primary")
            with gr.Column():
                out = gr.Markdown()
                dl2 = gr.File(label="Download as Excel")
        chk.click(check_formulation, [s1, a1, s2, a2, pol, pa, thk, ta], [out, dl2])

if __name__ == "__main__":
    demo.launch()
