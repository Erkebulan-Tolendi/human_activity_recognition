"""Classify a video file with a trained model.

Usage:  python -m src.predict path/to/video.mp4 [more videos] [--model NAME]

The clip should show one activity and last a few seconds, like the training clips.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
import torch

from src.data.dataset import load_metadata
from src.data.preprocessing import read_all_frames
from src.features.feature_extraction import BASE_NAMES, EXTRA_NAMES, load_features, video_features
from src.training.evaluate import ML_MODELS, deep_input, load_network
from src.utils.config import load_config
from src.utils.metrics import load_json
from src.utils.reproducibility import get_device


def available_networks(cfg) -> dict:
    """name -> training run. Before the final selection exists, every trained run is offered by its own name."""
    selected = cfg["paths"]["results"] / "dl_selected.json"
    if selected.exists():
        return {name: info["run"] for name, info in load_json(selected).items()}
    seed = cfg["training"]["final_seeds"][0]
    return {p.name.removesuffix(f"_seed{seed}.pt"): p.name.removesuffix(f"_seed{seed}.pt")
            for p in sorted(cfg["paths"]["checkpoints"].glob(f"*_seed{seed}.pt"))}


def default_model(cfg) -> str:
    """The model selected by the evaluation, otherwise the network with the best validation macro F1."""
    final = cfg["paths"]["results"] / "significance.json"
    if final.exists():
        return load_json(final)["selected_by_validation"]
    seed, runs = cfg["training"]["final_seeds"][0], available_networks(cfg)
    if not runs:
        raise SystemExit("No trained network found. Run: python -m src.training.train_dl")
    folder = cfg["paths"]["results"] / "dl_networks"
    return max(runs, key=lambda n: load_json(folder / f"{runs[n]}_seed{seed}.json")["val"]["macro_f1"])


def make_predictor(cfg, model_name):
    """Returns a function: path -> {class: score}. SVM gives no probabilities, only its choice."""
    if model_name in ML_MODELS:
        model = joblib.load(cfg["paths"]["checkpoints"] / f"{model_name}.joblib")
        columns = load_json(cfg["paths"]["results"] / "ml_selected.json")[model_name]["columns"]

        def predict(path):
            x = pd.DataFrame([video_features(path, cfg)], columns=BASE_NAMES + EXTRA_NAMES)[columns]
            if hasattr(model, "predict_proba"):
                return dict(zip(cfg["classes"], model.predict_proba(x)[0]))
            return {cfg["classes"][int(model.predict(x)[0])]: 1.0}
        return predict

    device = get_device()
    run = available_networks(cfg)[model_name]
    net, spec = load_network(cfg, run, cfg["training"]["final_seeds"][0], device)

    @torch.no_grad()
    def predict(path):
        return dict(zip(cfg["classes"], net(deep_input(read_all_frames(path), cfg, spec, device)).softmax(1)[0].tolist()))
    return predict


def stillness_limit(cfg) -> float:
    """Actor speed (px per 1/30 s) that 95 % of the training clips exceed."""
    train = (load_metadata(cfg)["split"] == "train").values
    return float(load_features(cfg).loc[train, "actor_speed_mean"].quantile(0.05))


def motion_check(cfg):
    """Returns a function: path -> True if the clip moves less than 95 % of the training clips.
    No class means "standing still", so the prediction for such a video has no useful meaning."""
    limit = stillness_limit(cfg)
    position = BASE_NAMES.index("actor_speed_mean")

    def is_still(path):
        speed = video_features(path, cfg)[position]
        return not speed >= limit                   # also true for NaN, i.e. a single image
    return is_still


def main():
    cfg = load_config()
    names = list(ML_MODELS) + list(available_networks(cfg))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--model", choices=names, help="default: the best model on validation data")
    args = parser.parse_args()
    missing = [v for v in args.videos if not Path(v).is_file()]
    if missing:
        parser.error(f"file not found: {', '.join(missing)}")
    name = args.model or default_model(cfg)
    predictor = make_predictor(cfg, name)
    is_still = motion_check(cfg)
    print(f"model: {name}")
    for video in args.videos:
        scores = sorted(predictor(video).items(), key=lambda kv: -kv[1])
        print(f"{video}\n  -> {scores[0][0]}   " + "  ".join(f"{c}={p:.2f}" for c, p in scores))
        if is_still(video):
            print("  WARNING: almost no movement. The model has no 'standing still' class, so do not trust this answer.")


if __name__ == "__main__":
    main()
