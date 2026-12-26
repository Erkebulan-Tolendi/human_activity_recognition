"""Metrics shared by every model, plus the statistics needed for a 150-clip test set."""
import json

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def compute_metrics(y_true, y_pred, classes, fall_class) -> dict:
    labels = range(len(classes))
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    fall = classes.index(fall_class)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p.mean(), "macro_recall": r.mean(), "macro_f1": f.mean(),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "fall_recall": r[fall], "fall_precision": p[fall],
        "per_class_f1": dict(zip(classes, f.tolist())),
        "per_class_recall": dict(zip(classes, r.tolist())),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "report": classification_report(y_true, y_pred, labels=labels, target_names=classes, zero_division=0),
    }


def bootstrap_ci(y_true, y_pred, metric, n=2000, seed=42, groups=None) -> tuple:
    """95 % percentile interval. With ``groups`` whole source films are resampled, because clips
    of one film are not independent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    if groups is None:
        members = [np.array([i]) for i in range(len(y_true))]
    else:
        groups = np.asarray(groups)
        members = [np.where(groups == g)[0] for g in np.unique(groups)]
    scores = []
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
        scores.append(metric(y_true[idx], y_pred[idx]))
    return tuple(np.percentile(scores, [2.5, 97.5]).tolist())


def mcnemar(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test on the clips where exactly one of the two models is right."""
    a, b = np.asarray(pred_a) == y_true, np.asarray(pred_b) == y_true
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"only_a": only_a, "only_b": only_b,
            "p_value": 1.0 if n == 0 else binomtest(only_a, n, 0.5).pvalue}


def save_json(obj, path) -> None:
    def convert(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=convert), encoding="utf-8")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
