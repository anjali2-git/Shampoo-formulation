"""
models.py
---------
Model zoo + honest cross-validation.

Three things are predicted:
    stability   (classification)  - will the formulation stay phase-stable?
    viscosity   (regression)      - mPa.s at 10 1/s, only for stable samples
    turbidity   (regression)      - NTU (haziness), only for stable samples
Viscosity and turbidity span several orders of magnitude, so the regressors
work on log10(value): an error of 0.3 means "off by a factor of 2".

How we validate (this matters more than the model itself)
  The 812 formulations are NOT independent: many share the same four
  ingredients and differ only in concentration. A plain random split lets
  near-duplicates leak from train to test and makes any model look great.
  So every candidate is scored under three schemes:

    "Random 5-fold"          optimistic - near-duplicates leak (for reference)
    "New recipe"             hold out every formulation with a given set of
                             4 ingredients  <- used to PICK the model, because
                             it matches what the optimizer does (new
                             ingredient combinations, known ingredients)
    "New polymer+thickener"  hold out a whole polymer/thickener pair, the
                             pessimistic test used in the original paper
"""

import warnings
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier, VotingRegressor)
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss,
                             f1_score, mean_absolute_error, r2_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from .config import RANDOM_STATE, N_CV_FOLDS

SCHEMES = ["Random 5-fold", "New recipe", "New polymer+thickener"]
SELECTION_SCHEME = "New recipe"


# ------------------------------------------------------------ model zoo
def regressor_zoo() -> dict:
    rs = RANDOM_STATE

    def et():
        return ExtraTreesRegressor(n_estimators=500, max_features=1.0, min_samples_leaf=2,
                                   random_state=rs, n_jobs=-1)

    def gb():
        return GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3,
                                         subsample=0.8, random_state=rs)

    def svr():
        return make_pipeline(StandardScaler(), SVR(C=3, epsilon=0.1, gamma="scale"))

    def gp():
        kernel = ConstantKernel(1.0) * RBF(length_scale=10.0) + WhiteKernel(0.3)
        return make_pipeline(StandardScaler(),
                             GaussianProcessRegressor(kernel, normalize_y=True, random_state=rs))

    return {
        "Mean (no model)": DummyRegressor(),
        "Ridge (linear)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random Forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2,
                                               max_features=0.5, random_state=rs, n_jobs=-1),
        "Extra Trees": et(),
        "Gradient Boosting": gb(),
        "SVR": svr(),
        "Gaussian Process": gp(),
        "Blend (ET+GB+SVR+GP)": VotingRegressor([("et", et()), ("gb", gb()),
                                                 ("svr", svr()), ("gp", gp())]),
    }


def classifier_zoo() -> dict:
    rs = RANDOM_STATE

    def et():
        return ExtraTreesClassifier(n_estimators=500, max_features=0.7, min_samples_leaf=2,
                                    random_state=rs, n_jobs=-1)

    def gb():
        return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                          subsample=0.8, random_state=rs)

    def svc():
        return make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=rs))

    def lr():
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.5))

    return {
        "Logistic Regression": lr(),
        "Random Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                                max_features=0.5, random_state=rs, n_jobs=-1),
        "Extra Trees": et(),
        "Gradient Boosting": gb(),
        "SVM": svc(),
        "Blend (ET+GB+SVM+LR)": VotingClassifier([("et", et()), ("gb", gb()),
                                                  ("svc", svc()), ("lr", lr())], voting="soft"),
    }


# ----------------------------------------------------------- validation
def _splits(scheme, X, y, groups, task):
    if scheme == "Random 5-fold":
        if task == "classification":
            return StratifiedKFold(N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X, y)
        return KFold(N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X)
    if scheme == "New recipe":
        return GroupKFold(N_CV_FOLDS).split(X, y, groups["recipe"])
    n = pd.Series(groups["subsystem"]).nunique()
    return GroupKFold(n).split(X, y, groups["subsystem"])        # leave-one-subsystem-out


def out_of_fold_predictions(model, X, y, groups, scheme, task):
    """Every row is predicted by a model that never saw its group."""
    pred = np.zeros(len(y))
    for tr, te in _splits(scheme, X, y, groups, task):
        m = clone(model).fit(X.iloc[tr], y[tr])
        pred[te] = m.predict_proba(X.iloc[te])[:, 1] if task == "classification" else m.predict(X.iloc[te])
    return pred


def regression_metrics(y, p) -> dict:
    err = np.abs(y - p)
    return {"R2 (log10)": r2_score(y, p), "MAE (log10)": mean_absolute_error(y, p),
            "Typical error (x factor)": 10 ** mean_absolute_error(y, p),
            "Within 2x (%)": 100 * np.mean(err < np.log10(2))}


def classification_metrics(y, p) -> dict:
    label = p >= 0.5
    return {"ROC-AUC": roc_auc_score(y, p), "Accuracy (%)": 100 * accuracy_score(y, label),
            "Balanced accuracy (%)": 100 * balanced_accuracy_score(y, label),
            "F1": f1_score(y, label), "Brier score": brier_score_loss(y, p)}


def benchmark(task, X, y, groups, zoo=None, verbose=True):
    """Score every model in the zoo under every validation scheme.
    Returns (metrics table, {model: out-of-fold predictions under SELECTION_SCHEME})."""
    zoo = zoo or (classifier_zoo() if task == "classification" else regressor_zoo())
    metric_fn = classification_metrics if task == "classification" else regression_metrics
    rows, oof = [], {}
    for name, model in zoo.items():
        for scheme in SCHEMES:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p = out_of_fold_predictions(model, X, y, groups, scheme, task)
            rows.append({"Model": name, "Validation": scheme, **metric_fn(y, p)})
            if scheme == SELECTION_SCHEME:
                oof[name] = p
        if verbose:
            r = [x for x in rows if x["Model"] == name and x["Validation"] == SELECTION_SCHEME][0]
            key = "ROC-AUC" if task == "classification" else "R2 (log10)"
            print(f"      {name:<24} {key} = {r[key]:.3f}   ({SELECTION_SCHEME})")
    return pd.DataFrame(rows), oof, zoo


def pick_best(table, task):
    """Best model = highest score under the SELECTION_SCHEME."""
    key = "ROC-AUC" if task == "classification" else "R2 (log10)"
    sub = table[table["Validation"] == SELECTION_SCHEME].sort_values(key, ascending=False)
    return sub.iloc[0]["Model"]
