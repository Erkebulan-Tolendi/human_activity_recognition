"""Tune the traditional models with film-grouped cross-validation. The test set is never read here.

Usage:  python -m src.training.train_ml
"""
import argparse
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit, StratifiedKFold, cross_validate

from src.data.dataset import load_metadata
from src.features.feature_extraction import BASE_NAMES, EXTRA_NAMES, load_features
from src.models.traditional_ml import build_models, legacy_models
from src.utils.config import load_config
from src.utils.metrics import load_json, save_json

FEATURE_SETS = {"base": BASE_NAMES, "extended": BASE_NAMES + EXTRA_NAMES}
SCORING = {"macro_f1": "f1_macro", "accuracy": "accuracy"}


def training_data(cfg):
    df, X = load_metadata(cfg), load_features(cfg)
    m = (df["split"] == "train").values
    return X[m].reset_index(drop=True), df.loc[m, "target"].values, df[m].reset_index(drop=True)


def cv_scores(model, X, y, cv) -> dict:
    r = cross_validate(model, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=5)
    return {k: float(np.mean(r[k])) for k in ("train_accuracy", "test_accuracy", "train_macro_f1", "test_macro_f1")}


def tune(cfg, X, y, cv):
    """Pick feature set and hyper-parameters by grouped CV macro-F1; refit on all 350 clips."""
    rows, chosen = [], {}
    for name, (pipe, grid) in build_models(cfg["seed"]).items():
        best = None
        for fs, cols in FEATURE_SETS.items():
            gs = GridSearchCV(pipe, grid, cv=cv, scoring=SCORING, refit=False, n_jobs=8, return_train_score=True)
            gs.fit(X[cols], y)
            res = pd.DataFrame(gs.cv_results_)
            i = res["mean_test_macro_f1"].idxmax()
            row = {"model": name, "features": fs, "cv_macro_f1": res["mean_test_macro_f1"][i],
                   "cv_macro_f1_std": res["std_test_macro_f1"][i], "cv_accuracy": res["mean_test_accuracy"][i],
                   "train_macro_f1": res["mean_train_macro_f1"][i], "n_configs": len(res),
                   "params": res["params"][i]}
            rows.append(row)
            res.drop(columns="params").to_csv(cfg["paths"]["results"] / f"grid_{name}_{fs}.csv", index=False)
            if best is None or row["cv_macro_f1"] > best["cv_macro_f1"]:
                best = row
        cols = FEATURE_SETS[best["features"]]
        model = pipe.set_params(**best["params"])
        start = time.perf_counter()
        model.fit(X[cols], y)
        best = {**best, "columns": cols, "train_seconds": time.perf_counter() - start}
        joblib.dump(model, cfg["paths"]["checkpoints"] / f"{name}.joblib")
        chosen[name] = best
        print(f"{name}: {best['features']} CV macro-F1 {best['cv_macro_f1']:.3f} {best['params']}")
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "ml_tuning.csv", index=False)
    save_json(chosen, cfg["paths"]["results"] / "ml_selected.json")
    return chosen


def overfitting_study(cfg, X, y, cv):
    """How much of the train/CV gap can forest regularisation remove?"""
    pipe, _ = build_models(cfg["seed"])["RandomForest"]
    rows = []
    for depth in (1, 2, 3, 4, 6, 8, 12, None):
        pipe.set_params(model__max_depth=depth)
        rows.append({"max_depth": depth or "none", **cv_scores(pipe, X, y, cv)})
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "ml_overfitting.csv", index=False)

    rows = []       # sample-size curve: train on the first k folds that are not held out
    pipe.set_params(model__max_depth=None)
    folds = cv.test_fold
    for k in range(1, 5):
        tr_s, va_s, n = [], [], []
        for v in range(5):
            use = np.isin(folds, [(v + j) % 5 for j in range(1, k + 1)])
            pipe.fit(X[use], y[use])
            tr_s.append(f1_score(y[use], pipe.predict(X[use]), average="macro"))
            va_s.append(f1_score(y[folds == v], pipe.predict(X[folds == v]), average="macro"))
            n.append(use.sum())
        rows.append({"clips": np.mean(n), "train_macro_f1": np.mean(tr_s), "cv_macro_f1": np.mean(va_s)})
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "ml_sample_size.csv", index=False)


def legacy_cv(cfg, X, y, cv):
    """Original configurations: the notebook's random folds versus film-grouped folds."""
    rows = []
    for name, model in legacy_models(cfg["seed"]).items():
        for kind, split in (("random", StratifiedKFold(5, shuffle=True, random_state=cfg["seed"])), ("grouped", cv)):
            rows.append({"model": name, "folds": kind, **cv_scores(model, X[BASE_NAMES], y, split)})
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "ml_legacy_cv.csv", index=False)


def feature_importance(cfg, X, y, cv, chosen):
    """Permutation importance measured on held-out folds, averaged over folds."""
    out = []
    for name, info in chosen.items():
        pipe = build_models(cfg["seed"])[name][0].set_params(**info["params"])
        for tr, va in cv.split():
            pipe.fit(X.iloc[tr][info["columns"]], y[tr])
            imp = permutation_importance(pipe, X.iloc[va][info["columns"]], y[va], scoring="f1_macro",
                                         n_repeats=5, random_state=cfg["seed"], n_jobs=8)
            out.append(pd.DataFrame({"model": name, "feature": info["columns"], "importance": imp.importances_mean}))
    imp = pd.concat(out).groupby(["model", "feature"])["importance"].agg(["mean", "std"]).reset_index()
    imp.to_csv(cfg["paths"]["results"] / "ml_feature_importance.csv", index=False)


def shortcut_probe(cfg, df, y, cv):
    """Can recording properties alone predict the class? A high score would reveal a dataset bias."""
    probes = {
        "duration": df[["duration"]],
        "resolution": df[["width"]],
        "quality + camera tags": pd.get_dummies(df[["quality", "camera"]]).astype(float),
        "all recording properties": pd.concat(
            [df[["duration", "width"]], pd.get_dummies(df[["quality", "camera"]]).astype(float)], axis=1)}
    pipe, _ = build_models(cfg["seed"])["RandomForest"]
    pipe.set_params(model__max_depth=4)
    rows = [{"inputs": k, **cv_scores(pipe, v, y, cv)} for k, v in probes.items()]
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "shortcut_probe.csv", index=False)


STAGES = ("tune", "legacy", "overfitting", "importance", "shortcut")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, nargs="+", default=STAGES,
                        help="stages are independent (importance needs tune) and may run in parallel shells")
    stages = parser.parse_args().stage
    cfg = load_config()
    X, y, df = training_data(cfg)
    cv = PredefinedSplit(df["fold"].values)
    if "tune" in stages:
        tune(cfg, X, y, cv)
    if "legacy" in stages:
        legacy_cv(cfg, X, y, cv)
    if "overfitting" in stages:
        overfitting_study(cfg, X, y, cv)
    if "importance" in stages:
        feature_importance(cfg, X, y, cv, load_json(cfg["paths"]["results"] / "ml_selected.json"))
    if "shortcut" in stages:
        shortcut_probe(cfg, df, y, cv)


if __name__ == "__main__":
    main()
