"""Random Forest, SVM and XGBoost pipelines with their search spaces.

Imputation, scaling and feature selection live inside the pipeline, so cross-validation refits
them on the training part of each fold and nothing leaks from validation or test clips.
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier


def _pipeline(model, scale: bool) -> Pipeline:
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps + [("select", SelectKBest(f_classif, k="all")), ("model", model)])


def build_models(seed: int) -> dict:
    """name -> (pipeline, hyper-parameter grid)."""
    select = {"select__k": [15, "all"]}
    return {
        "RandomForest": (
            _pipeline(RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1), False),
            {**select, "model__max_depth": [4, 8, None], "model__min_samples_leaf": [1, 3, 8],
             "model__max_features": ["sqrt", 0.5]}),
        "SVM": (
            _pipeline(SVC(random_state=seed), True),
            {**select, "model__kernel": ["rbf"], "model__C": [0.1, 0.3, 1, 3, 10, 30],
             "model__gamma": ["scale", 0.003, 0.01, 0.03, 0.1]}),
        "XGBoost": (
            _pipeline(XGBClassifier(random_state=seed, n_jobs=1, tree_method="hist"), False),
            {**select, "model__n_estimators": [100, 300], "model__max_depth": [2, 4],
             "model__learning_rate": [0.03, 0.1], "model__subsample": [0.7],
             "model__colsample_bytree": [0.5], "model__reg_lambda": [1, 10]}),
    }


def legacy_models(seed: int) -> dict:
    """The exact configurations of the original notebook, kept as the historical baseline."""
    return {
        "RandomForest": Pipeline([("model", RandomForestClassifier(n_estimators=300, random_state=seed))]),
        "SVM": Pipeline([("scale", StandardScaler()), ("model", SVC(C=10, random_state=seed))]),
        "XGBoost": Pipeline([("model", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                                     random_state=seed))]),
    }
