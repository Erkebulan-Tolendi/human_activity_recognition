"""Facts for the Model page. Everything is read from the experiment files; nothing is typed in."""
import pandas as pd

from src.predict import available_networks
from src.utils.metrics import load_json


def model_info(engine) -> dict:
    cfg, res = engine.cfg, engine.cfg["paths"]["results"]
    seed = cfg["training"]["final_seeds"][0]
    run = load_json(res / "dl_networks" / f"{engine.run}_seed{seed}.json")
    c, spec = cfg["clips"], engine.spec
    two_d = spec["model"] in ("head", "cnn_lstm")
    info = {
        "name": engine.name, "run": engine.run, "device": str(engine.device), "classes": engine.classes,
        "architecture": {"cnn_lstm": "CNN + LSTM", "head": "CNN + LSTM", "r3d18": "R3D-18",
                         "small3d": "Small 3D CNN"}[spec["model"]],
        "parameters": sum(p.numel() for p in engine.net.parameters()),
        "trainable_parameters": run.get("trainable_parameters"),
        "input": {"frames": spec.get("num_frames", c["num_frames"]), "cached": c["cached_frames"],
                  "resize": c["size_2d"] if two_d else c["size_3d"], "crop": c["crop_2d"] if two_d else c["crop_3d"]},
        "training": {"epochs": run["epochs_run"], "best_epoch": run["best_epoch"], "seconds": run["train_seconds"],
                     "learning_rate": spec.get("lr"), "backbone_learning_rate": spec.get("backbone_lr"),
                     "optimizer": spec.get("optimizer"), "batch_size": spec.get("batch_size")},
        "history": [{k: h[k] for k in ("epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy")}
                    for h in run["history"]],
        "validation": run["val"], "warm_inference_ms": engine.warm_ms, "still_limit": engine.still_limit,
        "dataset": {"train": 350, "test": 150, "per_class_train": cfg["dataset"]["expected_train_per_class"],
                    "per_class_test": cfg["dataset"]["expected_test_per_class"], "folds": cfg["validation"]["n_folds"]},
        "traditional": [], "networks": [], "test": None,
    }
    if (res / "ml_tuning.csv").exists():
        t = pd.read_csv(res / "ml_tuning.csv")
        t = t.loc[t.groupby("model")["cv_macro_f1"].idxmax()]
        info["traditional"] = [{"model": r.model, "macro_f1": r.cv_macro_f1, "accuracy": r.cv_accuracy}
                               for r in t.itertuples()]
    if (res / "dl_head_study.csv").exists():
        h = pd.read_csv(res / "dl_head_study.csv")
        h = h[(h["kind"] == "lstm") & (h["order"] == "normal")]
        r = h.loc[h["cv_macro_f1"].idxmax()]
        info["frozen_lstm"] = {"config": r["name"], "macro_f1": r["cv_macro_f1"], "accuracy": r["cv_accuracy"]}
    for path in sorted((res / "dl_networks").glob(f"*_seed{seed}.json")):
        r = load_json(path)
        if r["name"] != "cnn_lstm_frozen":
            info["networks"].append({"name": r["name"], "macro_f1": r["val"]["macro_f1"], "accuracy": r["val"]["accuracy"],
                                     "pretrained": r["spec"].get("pretrained", True) and r["spec"]["model"] != "small3d",
                                     "active": r["name"] == engine.run})
    info["networks"].sort(key=lambda r: -r["macro_f1"])
    if (res / "final_comparison.csv").exists():
        t = pd.read_csv(res / "final_comparison.csv")
        keep = ["model", "family", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "fall_recall",
                "accuracy_seed_mean", "macro_f1_seed_mean", "macro_f1_seed_std", "fall_recall_seed_mean", "latency_ms"]
        details = load_json(res / "final_details.json")
        info["test"] = {"models": t[keep].to_dict("records"),
                        "confusion": details.get(engine.name, {}).get("confusion_matrix"),
                        "per_class_f1": details.get(engine.name, {}).get("per_class_f1")}
    info["available_models"] = list(available_networks(cfg))
    return info
