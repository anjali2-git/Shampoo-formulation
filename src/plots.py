"""
plots.py
--------
Small, consistent matplotlib figures. They are saved as PNGs in outputs/figures/
and also embedded in the Excel report.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

BLUE, ORANGE, GREY, GREEN, RED = "#2a6fb0", "#e08a1e", "#8a8f98", "#3a9d5d", "#c8453b"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "figure.dpi": 110})


def parity_plot(actual, pred, title, unit, path):
    """Predicted vs measured on log axes. Dashed lines = off by a factor of 2."""
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    lo, hi = min(actual.min(), pred.min()) * 0.7, max(actual.max(), pred.max()) * 1.4
    grid = np.array([lo, hi])
    ax.plot(grid, grid, color="black", lw=1, label="perfect prediction")
    ax.plot(grid, grid * 2, "--", color=GREY, lw=0.8, label="off by 2x")
    ax.plot(grid, grid / 2, "--", color=GREY, lw=0.8)
    ax.scatter(actual, pred, s=16, color=BLUE, alpha=0.75, zorder=2, label="formulation")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(f"Measured ({unit})"); ax.set_ylabel(f"Predicted ({unit})")
    ax.set_title(title); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def stability_plot(y, p, title, path):
    """ROC curve (left) and confusion matrix (right)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 4.2))
    fpr, tpr, _ = roc_curve(y, p)
    a1.plot(fpr, tpr, color=BLUE, lw=2, label=f"model (AUC = {roc_auc_score(y, p):.2f})")
    a1.plot([0, 1], [0, 1], "--", color=GREY, label="coin flip (AUC = 0.50)")
    a1.set_xlabel("False alarm rate (unstable called stable)")
    a1.set_ylabel("Hit rate (stable correctly found)")
    a1.set_title(title); a1.legend(frameon=False, loc="lower right")

    cm = confusion_matrix(y, p >= 0.5)
    a2.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        a2.text(j, i, str(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else "black")
    a2.set_xticks([0, 1], ["Unstable", "Stable"]); a2.set_yticks([0, 1], ["Unstable", "Stable"])
    a2.set_xlabel("Predicted"); a2.set_ylabel("Measured"); a2.set_title("Confusion matrix")
    a2.spines[:].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def comparison_plot(tables, path):
    """tables = {'Stability': (df, 'ROC-AUC'), 'Viscosity': (df, 'R2 (log10)'), ...}.
    One panel per target, one bar per model, colour = validation scheme."""
    colours = {"Random 5-fold": "#b8c4d6", "New recipe": BLUE, "New polymer+thickener": ORANGE}
    fig, axes = plt.subplots(1, len(tables), figsize=(5.2 * len(tables), 4.6), sharey=False)
    for ax, (name, (df, metric)) in zip(np.atleast_1d(axes), tables.items()):
        models = list(dict.fromkeys(df["Model"]))
        y = np.arange(len(models))
        for k, scheme in enumerate(colours):
            vals = [df[(df.Model == m) & (df.Validation == scheme)][metric].iloc[0] for m in models]
            ax.barh(y + (k - 1) * 0.26, vals, height=0.26, color=colours[scheme], label=scheme)
        ax.set_yticks(y, models); ax.invert_yaxis(); ax.set_xlabel(metric)
        ax.set_title(f"{name}  (higher = better)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    fig.legend(handles, colours.keys(), frameon=False, ncol=3, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(path); plt.close(fig)


def importance_plot(importances, family_of, title, path, top=12):
    """importances: pandas Series (feature -> importance)."""
    palette = {"Raw amounts": BLUE, "Totals": GREEN, "Surfactant chemistry": ORANGE,
               "Interactions": RED}
    s = importances.sort_values(ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.barh(s.index, s.values, color=[palette.get(family_of.get(f, ""), GREY) for f in s.index])
    ax.set_xlabel("Share of model's decisions"); ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    ax.legend(handles, palette.keys(), frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)
