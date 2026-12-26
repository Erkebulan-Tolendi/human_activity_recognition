"""Final evaluation. This is the only module that computes scores on the 150 official test clips,
and it runs after every configuration has been fixed on training/validation data.

Usage:  python -m src.training.evaluate
"""
import time

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score

from src.data.dataset import FeatureSource, load_metadata, split_indices, temporal_indices
from src.data.preprocessing import read_all_frames
from src.features.feature_extraction import BASE_NAMES, EXTRA_NAMES, load_features, video_features
from src.models.cnn3d import KINETICS_MEAN, KINETICS_STD
from src.models.cnn_lstm import CNNLSTM, IMAGENET_MEAN, IMAGENET_STD, TemporalHead
from src.models.traditional_ml import legacy_models
from src.training.train_dl import build_network, clip_source, embedding_path, predict
from src.utils.config import ROOT, load_config
from src.utils.metrics import bootstrap_ci, compute_metrics, load_json, mcnemar, save_json
from src.utils.reproducibility import environment, get_device, synchronize

ML_MODELS = ("RandomForest", "SVM", "XGBoost")


def macro_f1(y, p):
    return f1_score(y, p, average="macro", labels=range(5), zero_division=0)


# ----------------------------------------------------------------------------------- loading models
def load_checkpoint(cfg, run, seed):
    return torch.load(cfg["paths"]["checkpoints"] / f"{run}_seed{seed}.pt", weights_only=True)


def load_network(cfg, run, seed, device):
    """Rebuild a trained network. The frozen model is returned as CNN + head, ready for raw clips."""
    ck = load_checkpoint(cfg, run, seed)
    spec = ck["spec"]
    if spec["model"] == "head":
        net = CNNLSTM(len(cfg["classes"]), spec["backbone"], True, "none", spec["hidden"], spec["dropout"])
        net.head.load_state_dict(ck["state_dict"])
    else:
        net = build_network(cfg, {**spec, "pretrained": False})      # weights come from the checkpoint
        net.load_state_dict(ck["state_dict"])
    return net.to(device).eval(), spec


def network_probabilities(cfg, run, seed, df, indices, device):
    ck = load_checkpoint(cfg, run, seed)
    spec = ck["spec"]
    if spec["model"] == "head":
        x = np.load(embedding_path(cfg, spec["backbone"]), mmap_mode="r")
        head = TemporalHead(x.shape[-1], len(cfg["classes"]), spec["hidden"], spec["dropout"], spec["kind"])
        head.load_state_dict(ck["state_dict"])
        source = FeatureSource(x, df["target"], spec["num_frames"], torch.device("cpu"), order=spec["order"])
        return predict(head, source, indices, 32)[1]
    net, spec = load_network(cfg, run, seed, device)
    return predict(net, clip_source(cfg, spec, df, device), indices, 8)[1]


# ---------------------------------------------------------------------------------------- inference
def clip_frame_indices(n_frames, cfg, spec) -> np.ndarray:
    """Which frames of an ``n_frames`` long clip the network sees (as in the training cache)."""
    c = cfg["clips"]
    cached = np.linspace(0, n_frames - 1, c["cached_frames"]).round().astype(int)
    return cached[temporal_indices(c["cached_frames"], spec.get("num_frames", c["num_frames"]))]


def frames_to_tensor(selected, cfg, spec, device):
    """The chosen BGR frames, in order -> network input of shape (1, T, 3, H, W)."""
    import cv2
    c = cfg["clips"]
    two_d = spec["model"] in ("head", "cnn_lstm")
    (h, w), crop = (c["size_2d"], c["crop_2d"]) if two_d else (c["size_3d"], c["crop_3d"])
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if two_d else (KINETICS_MEAN, KINETICS_STD)
    y, x = (h - crop) // 2, (w - crop) // 2
    clip = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (w, h),
                                interpolation=cv2.INTER_AREA)[y:y + crop, x:x + crop] for f in selected])
    t = torch.from_numpy(clip).to(device).permute(0, 3, 1, 2).contiguous().float() / 255
    m, s = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (mean, std))
    return ((t - m) / s).unsqueeze(0)


def deep_input(frames, cfg, spec, device):
    """Raw decoded frames -> network input, identical to the cached training path."""
    return frames_to_tensor([frames[i] for i in clip_frame_indices(len(frames), cfg, spec)], cfg, spec, device)


def measure_latency(cfg, df, predictor, sync, n=30) -> dict:
    """Milliseconds from video file to prediction, one clip at a time (median of n clips)."""
    paths = [ROOT / p for p in df.loc[df["split"] == "train", "path"].sample(n + 3, random_state=0)]
    times = []
    for p in paths:
        start = time.perf_counter()
        predictor(p)
        sync()
        times.append(1000 * (time.perf_counter() - start))
    return {"latency_ms": float(np.median(times[3:]))}               # first clips warm the caches up


# --------------------------------------------------------------------------------------- experiments
def legacy_baseline(cfg, df, X):
    """The original notebook's three models re-run on the re-extracted 27 features."""
    tr, te = (df["split"] == "train").values, (df["split"] == "test").values
    rows = []
    for name, m in legacy_models(cfg["seed"]).items():
        m.fit(X.loc[tr, BASE_NAMES].values, df.loc[tr, "target"])
        r = compute_metrics(df.loc[te, "target"], m.predict(X.loc[te, BASE_NAMES].values),
                            cfg["classes"], cfg["fall_class"])
        rows.append({"model": name, **{k: r[k] for k in ("accuracy", "macro_f1", "fall_recall")}})
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "legacy_baseline_test.csv", index=False)


def temporal_order_probe(cfg, df, selected, device):
    """Validation macro-F1 of the trained networks when the frames of each clip are shuffled."""
    val = split_indices(df, cfg["validation"]["holdout_fold"])["val"]
    rows = []
    for name, info in selected.items():
        if info["run"] == "cnn_lstm_frozen":
            continue
        for seed in cfg["training"]["final_seeds"]:
            net, spec = load_network(cfg, info["run"], seed, device)
            source, rng = clip_source(cfg, spec, df, device), np.random.default_rng(0)
            row = {"model": name, "seed": seed}
            for order in ("normal", "reversed", "shuffled"):
                preds, ys = [], []
                with torch.no_grad():
                    for x, y in source.batches(val, 8):
                        t = x.shape[1]
                        perm = {"normal": np.arange(t), "reversed": np.arange(t)[::-1].copy(),
                                "shuffled": rng.permutation(t)}[order]
                        preds.append(net(x[:, torch.from_numpy(perm).to(device)]).argmax(1).cpu())
                        ys.append(y.cpu())
                row[order] = macro_f1(torch.cat(ys), torch.cat(preds))
            rows.append(row)
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "temporal_order_probe.csv", index=False)


def main():
    cfg = load_config()
    res, device = cfg["paths"]["results"], get_device()
    df, X = load_metadata(cfg), load_features(cfg)
    y, idx = df["target"].values, split_indices(df, cfg["validation"]["holdout_fold"])
    te, dev = idx["test"], np.concatenate([idx["train"], idx["val"]])
    ml, dl = load_json(res / "ml_selected.json"), load_json(res / "dl_selected.json")
    primary = cfg["training"]["final_seeds"][0]
    pred, results = {}, {}

    for name in ML_MODELS:
        info, model = ml[name], joblib.load(cfg["paths"]["checkpoints"] / f"{name}.joblib")
        cols = info["columns"]
        pred[name] = model.predict(X.loc[te, cols])
        small = clone(model).fit(X.loc[idx["train"], cols], y[idx["train"]])    # same 271 clips as the networks
        seeds = []
        for s in cfg["training"]["final_seeds"]:
            m = clone(model).set_params(model__random_state=s).fit(X.loc[dev, cols], y[dev])
            seeds.append(m.predict(X.loc[te, cols]))
        all_cols = BASE_NAMES + EXTRA_NAMES

        def predictor(path, model=model, cols=cols):
            f = pd.DataFrame([video_features(path, cfg)], columns=all_cols)
            model.predict(f[cols])
        results[name] = {
            "family": "Traditional ML", "seeds": seeds, "train_seconds": info["train_seconds"],
            "val_macro_f1": macro_f1(y[idx["val"]], small.predict(X.loc[idx["val"], cols])),
            "train_accuracy": accuracy_score(y[dev], model.predict(X.loc[dev, cols])),
            "same_data_test_macro_f1": macro_f1(y[te], small.predict(X.loc[te, cols])),
            **measure_latency(cfg, df, predictor, lambda: None)}

    probabilities = {}
    for name, info in dl.items():
        runs = {s: load_json(res / "dl_networks" / f"{info['run']}_seed{s}.json")
                for s in cfg["training"]["final_seeds"]}
        probs = {s: network_probabilities(cfg, info["run"], s, df, te, device) for s in runs}
        probabilities[name] = probs[primary]
        pred[name] = probs[primary].argmax(1)
        net, spec = load_network(cfg, info["run"], primary, device)

        @torch.no_grad()
        def predictor(path, net=net, spec=spec):
            net(deep_input(read_all_frames(path), cfg, spec, device)).argmax(1).cpu()
        results[name] = {
            "family": "3D CNN" if name.startswith("3D") else "CNN + LSTM",
            "seeds": [p.argmax(1) for p in probs.values()],
            "train_seconds": np.mean([r["train_seconds"] for r in runs.values()]),
            "val_macro_f1": runs[primary]["val"]["macro_f1"],
            "val_macro_f1_seed_mean": np.mean([r["val"]["macro_f1"] for r in runs.values()]),
            "train_accuracy": runs[primary]["train_at_best"]["accuracy"],
            "parameters": sum(p.numel() for p in net.parameters()),
            **measure_latency(cfg, df, predictor, lambda: synchronize(device))}

    rows, detail = [], {}
    for name, r in results.items():
        m = compute_metrics(y[te], pred[name], cfg["classes"], cfg["fall_class"])
        seed_m = [compute_metrics(y[te], p, cfg["classes"], cfg["fall_class"]) for p in r.pop("seeds")]
        lo, hi = bootstrap_ci(y[te], pred[name], macro_f1, groups=df.loc[te, "group"].values)
        scalars = {k: v for k, v in m.items() if np.isscalar(v) and not isinstance(v, str)}
        spread = {f"{k}_{s}": f([q[k] for q in seed_m]) for k in ("accuracy", "macro_f1", "fall_recall")
                  for s, f in (("seed_mean", np.mean), ("seed_std", np.std))}
        rows.append({"model": name, **scalars, "macro_f1_ci_low": lo, "macro_f1_ci_high": hi, **spread, **r})
        detail[name] = {**m, "per_class_f1_seed_mean":
                        {c: np.mean([q["per_class_f1"][c] for q in seed_m]) for c in cfg["classes"]}}
    table = pd.DataFrame(rows)
    table.to_csv(res / "final_comparison.csv", index=False)
    save_json(detail, res / "final_details.json")

    # The recommended model is the one with the best VALIDATION score, not the best test score.
    best = table.loc[table["val_macro_f1"].idxmax(), "model"]
    best_ml = table[table["family"] == "Traditional ML"].sort_values("val_macro_f1").iloc[-1]["model"]
    tests = {f"{best} vs {o}": mcnemar(y[te], pred[best], pred[o]) for o in pred if o != best}
    save_json({"selected_by_validation": best, "best_traditional_by_validation": best_ml, "mcnemar": tests},
              res / "significance.json")
    out = df.loc[te, ["path", "label", "group", "quality", "camera", "frames", "duration", "width"]].copy()
    for name, p in pred.items():
        out[name] = [cfg["classes"][k] for k in p]
    for name, p in probabilities.items():
        out[f"{name} confidence"] = p.max(1)
    out.to_csv(res / "test_predictions.csv", index=False)
    legacy_baseline(cfg, df, X)
    temporal_order_probe(cfg, df, dl, device)
    save_json(environment(), res / "environment.json")
    print(table[["model", "accuracy", "macro_f1", "fall_recall", "macro_f1_seed_mean", "macro_f1_seed_std",
                 "val_macro_f1", "train_seconds", "latency_ms"]].round(3).to_string())
    print("selected on validation data:", best)


if __name__ == "__main__":
    main()
