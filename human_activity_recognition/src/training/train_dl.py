"""Train the deep models. Only the 350 official training clips are ever used here.

Three stages (each skips runs that already have a result file):

  python -m src.training.train_dl --stage embed      # cache frame embeddings of the frozen CNNs
  python -m src.training.train_dl --stage heads      # hyper-parameter study, film-grouped 5-fold CV
  python -m src.training.train_dl --stage networks   # end-to-end networks, validated on fold 0
  python -m src.training.train_dl --stage final      # selected configurations, three seeds
"""
import argparse
import copy
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.data.dataset import ActivationSource, ClipSource, FeatureSource, load_metadata, split_indices
from src.data.preprocessing import load_clip_cache
from src.models.cnn3d import KINETICS_MEAN, KINETICS_STD, R3D18, R3D18Tail, Small3DCNN, r3d18_prefix
from src.models.cnn_lstm import (CNNLSTM, IMAGENET_MEAN, IMAGENET_STD, TemporalHead, build_backbone,
                                 embed_frames)
from src.utils.config import load_config
from src.utils.metrics import load_json, save_json
from src.utils.reproducibility import get_device, set_seed, synchronize


# --------------------------------------------------------------------------- generic training loop
def make_optimizer(name, groups, weight_decay):
    if name == "adam":
        return torch.optim.Adam(groups, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(groups, weight_decay=weight_decay)
    raise ValueError(name)


@torch.no_grad()
def predict(model, source, indices, batch_size) -> tuple:
    """Returns (true labels, softmax probabilities) in the order of ``indices``."""
    model.eval()
    ys, ps = [], []
    for x, y in source.batches(indices, batch_size):
        ps.append(model(x).softmax(1).cpu())
        ys.append(y.cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def score(y, p) -> dict:
    p = p.astype(np.float64)
    return {"loss": float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean()),
            "accuracy": accuracy_score(y, p.argmax(1)),
            "macro_f1": f1_score(y, p.argmax(1), average="macro", labels=range(p.shape[1]), zero_division=0)}


def fit(model, source, train_idx, val_idx, opt_cfg, seed) -> dict:
    """Cross-entropy training with LR scheduling on validation loss, early stopping and
    restoration of the epoch with the best validation macro-F1 (ties: lower loss)."""
    rng = np.random.default_rng(seed)
    device = next(model.parameters()).device
    optimizer = make_optimizer(opt_cfg["optimizer"], model.param_groups(opt_cfg["lr"], opt_cfg.get("backbone_lr"))
                               if hasattr(model, "param_groups")
                               else [{"params": model.parameters(), "lr": opt_cfg["lr"]}], opt_cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=opt_cfg["scheduler_factor"], patience=opt_cfg["scheduler_patience"])
    history, best, best_state, since = [], None, None, 0
    start = time.perf_counter()
    for epoch in range(1, opt_cfg["epochs"] + 1):
        model.train()
        loss_sum = correct = 0.0
        for x, y in source.batches(train_idx, opt_cfg["batch_size"], train=True, rng=rng):
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g["params"]], 5.0)
            optimizer.step()
            loss_sum += loss.detach() * len(y)
            correct += (out.detach().argmax(1) == y).sum()
        val = score(*predict(model, source, val_idx, opt_cfg["batch_size"]))
        history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                        # measured during the epoch, with dropout and augmentation active
                        "train_loss": float(loss_sum) / len(train_idx),
                        "train_accuracy": float(correct) / len(train_idx),
                        **{f"val_{k}": v for k, v in val.items()}})
        scheduler.step(val["loss"])
        key = (round(val["macro_f1"], 6), -val["loss"])
        if best is None or key > best[0]:
            best, best_state, since = (key, epoch), copy.deepcopy(model.state_dict()), 0
        else:
            since += 1
            if since >= opt_cfg["patience"]:
                break
    synchronize(device)
    seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    b = history[best[1] - 1]
    train_clean = score(*predict(model, source, train_idx, opt_cfg["batch_size"]))
    return {"best_epoch": best[1], "epochs_run": len(history), "train_seconds": seconds,
            "seconds_per_epoch": seconds / len(history),
            "val": {k: b[f"val_{k}"] for k in ("loss", "accuracy", "macro_f1")},
            "train_at_best": train_clean, "history": history}


def base_opt(cfg) -> dict:
    t = cfg["training"]
    return {k: t[k] for k in ("weight_decay", "scheduler_factor", "scheduler_patience")}


# --------------------------------------------------------------------- frozen CNN: embeddings + heads
def embedding_path(cfg, backbone):
    return cfg["paths"]["processed"] / f"embeddings_{backbone}.npy"


def activation_path(cfg):
    return cfg["paths"]["processed"] / "activations_r3d18_layer3.npy"


def stage_embed(cfg):
    """Run the frozen parts of the networks once. No labels are involved.

    The time spent is stored and later added to the training time of the models that rely on it.
    """
    device, df = get_device(), load_metadata(cfg)
    timing_file = cfg["paths"]["results"] / "embedding_seconds.json"
    timing = load_json(timing_file) if timing_file.exists() else {}
    c, everything = cfg["clips"], np.arange(len(df))
    source = ClipSource(load_clip_cache(cfg, "2d"), df["target"], c["cached_frames"], c["crop_2d"],
                        IMAGENET_MEAN, IMAGENET_STD, device)
    for name in ("resnet18", "mobilenet_v2"):
        if embedding_path(cfg, name).exists():
            continue
        net, start = build_backbone(name)[0].to(device).eval(), time.perf_counter()
        chunks = [torch.stack([embed_frames(net, x), embed_frames(net, x.flip(-1))], 1).cpu()
                  for x, _ in source.batches(everything, 4)]
        np.save(embedding_path(cfg, name), torch.cat(chunks).numpy())
        timing[name] = (time.perf_counter() - start) * (df["split"] == "train").mean()
        print(f"embedded {name}: {timing[name]:.0f}s for the training clips", flush=True)

    if not activation_path(cfg).exists():
        prefix, rng = r3d18_prefix(R3D18(len(cfg["classes"]))).to(device).eval(), np.random.default_rng(cfg["seed"])
        source = ClipSource(load_clip_cache(cfg, "3d"), df["target"], c["num_frames"], c["crop_3d"],
                            KINETICS_MEAN, KINETICS_STD, device)
        train_rows = np.where(df["split"] == "train")[0]
        tmp = activation_path(cfg).with_suffix(".partial.npy")
        out = np.lib.format.open_memmap(tmp, "w+", np.float16,
                                        (len(df), 1 + cfg["training"]["cached_views"], 256, 4, 14, 14))

        @torch.no_grad()
        def run(rows, view, augment):
            done = 0
            for clips, light in ((source._load(rows[i:i + 8], augment, rng)) for i in range(0, len(rows), 8)):
                x = source.normalise(clips, light)
                out[rows[done:done + len(x)], view] = prefix(x.transpose(1, 2)).half().cpu().numpy()
                done += len(x)

        run(everything, 0, False)
        start = time.perf_counter()
        for view in range(1, out.shape[1]):
            run(train_rows, view, True)
        timing["r3d18_views"] = time.perf_counter() - start
        out.flush()
        tmp.replace(activation_path(cfg))
        print(f"R3D-18 activations: {timing['r3d18_views']:.0f}s", flush=True)
    save_json(timing, timing_file)


HEAD_DEFAULT = {"backbone": "resnet18", "kind": "lstm", "order": "normal", "optimizer": "adam", "lr": 1e-3,
                "batch_size": 16, "dropout": 0.5, "hidden": 128, "num_frames": 16, "augment": True}


def head_experiments() -> dict:
    """Optimizer x learning-rate grid, then one-factor-at-a-time changes and the temporal ablation."""
    out = {f"{o}_lr{lr:g}": {"optimizer": o, "lr": lr}
           for o in ("adam", "sgd", "rmsprop") for lr in (1e-2, 1e-3, 1e-4)}
    out.update({"batch8": {"batch_size": 8}, "batch32": {"batch_size": 32},
                "no_dropout": {"dropout": 0.0}, "no_augmentation": {"augment": False},
                "hidden64": {"hidden": 64}, "hidden256": {"hidden": 256},
                "frames8": {"num_frames": 8}, "frames32": {"num_frames": 32}})
    for b, tag in (("resnet18", ""), ("mobilenet_v2", "mobilenet_")):
        if tag:
            out["mobilenet_lstm"] = {"backbone": b}
        out[f"{tag}mean_pooling"] = {"backbone": b, "kind": "mean"}
        out[f"{tag}shuffled_frames"] = {"backbone": b, "order": "shuffled"}
        out[f"{tag}single_frame"] = {"backbone": b, "kind": "mean", "order": "single"}
    return {k: {**HEAD_DEFAULT, **v} for k, v in out.items()}


def train_head(cfg, spec, fold, seed, device=torch.device("cpu")):
    df = load_metadata(cfg)
    x = np.load(embedding_path(cfg, spec["backbone"]), mmap_mode="r")
    set_seed(seed)
    source = FeatureSource(x, df["target"], spec["num_frames"], device, spec["augment"], spec["order"])
    model = TemporalHead(x.shape[-1], len(cfg["classes"]), spec["hidden"], spec["dropout"], spec["kind"]).to(device)
    t, idx = cfg["training"], split_indices(df, fold)
    opt = {**base_opt(cfg), "optimizer": spec["optimizer"], "lr": spec["lr"], "batch_size": spec["batch_size"],
           "epochs": t["max_epochs"], "patience": t["patience"]}
    return model, fit(model, source, idx["train"], idx["val"], opt, seed)


def _head_job(args):
    name, spec, fold = args
    torch.set_num_threads(1)
    cfg = load_config()
    result = train_head(cfg, spec, fold, cfg["seed"])[1]
    save_json({"name": name, "spec": spec, "fold": fold, **result},
              cfg["paths"]["results"] / "dl_heads" / f"{name}_fold{fold}.json")
    return f"{name} fold{fold} F1={result['val']['macro_f1']:.3f} {result['train_seconds']:.0f}s"


def stage_heads(cfg):
    """Heads are tiny, so independent runs share the CPU cores, one thread each."""
    folder = cfg["paths"]["results"] / "dl_heads"
    jobs = [(n, s, f) for n, s in head_experiments().items() for f in range(cfg["validation"]["n_folds"])
            if not (folder / f"{n}_fold{f}.json").exists()]
    with ProcessPoolExecutor(8) as pool:
        for line in pool.map(_head_job, jobs):
            print(line, flush=True)
    rows = []
    for name, spec in head_experiments().items():
        runs = [load_json(folder / f"{name}_fold{f}.json") for f in range(cfg["validation"]["n_folds"])]
        f1 = [r["val"]["macro_f1"] for r in runs]
        rows.append({"name": name, **spec, "cv_macro_f1": np.mean(f1), "cv_macro_f1_std": np.std(f1),
                     "cv_accuracy": np.mean([r["val"]["accuracy"] for r in runs]),
                     "cv_loss": np.mean([r["val"]["loss"] for r in runs]),
                     "train_macro_f1": np.mean([r["train_at_best"]["macro_f1"] for r in runs]),
                     "best_epoch": np.mean([r["best_epoch"] for r in runs])})
    pd.DataFrame(rows).to_csv(cfg["paths"]["results"] / "dl_head_study.csv", index=False)


# ------------------------------------------------------------------------------- end-to-end networks
def network_experiments(cfg) -> dict:
    """family/lr variants. 'lr' is for new layers, 'backbone_lr' for pretrained layers."""
    t = cfg["training"]
    ft = {"optimizer": "adam", "batch_size": t["finetune_batch_size"], "epochs": t["finetune_epochs"],
          "patience": t["finetune_patience"]}
    scratch = {**ft, "epochs": t["scratch_epochs"], "patience": 10}
    return {
        "cnn_lstm_ft_last_lr1e-4": {"model": "cnn_lstm", "trainable": "last", **ft, "lr": 1e-3, "backbone_lr": 1e-4},
        "cnn_lstm_ft_last_lr1e-5": {"model": "cnn_lstm", "trainable": "last", **ft, "lr": 1e-3, "backbone_lr": 1e-5},
        "cnn_lstm_ft_all_lr1e-4": {"model": "cnn_lstm", "trainable": "all", **ft, "lr": 1e-3, "backbone_lr": 1e-4},
        "cnn_lstm_ft_all_lr1e-5": {"model": "cnn_lstm", "trainable": "all", **ft, "lr": 1e-3, "backbone_lr": 1e-5},
        "cnn_lstm_scratch": {"model": "cnn_lstm", "trainable": "all", "pretrained": False, **scratch,
                             "lr": 1e-3, "backbone_lr": 1e-3},
        "small3d_scratch_lr1e-3": {"model": "small3d", **scratch, "lr": 1e-3},
        "small3d_scratch_lr1e-4": {"model": "small3d", **scratch, "lr": 1e-4},
        "r3d18_frozen": {"model": "r3d18", "trainable": "none", **ft, "lr": 1e-3, "backbone_lr": 0.0},
        "r3d18_ft_last_lr1e-4": {"model": "r3d18", "trainable": "last", **ft, "lr": 1e-3, "backbone_lr": 1e-4},
        "r3d18_ft_last_lr1e-5": {"model": "r3d18", "trainable": "last", **ft, "lr": 1e-3, "backbone_lr": 1e-5},
        # 1e-4 for all layers made the CNN+LSTM collapse; at ~2 min per epoch it was not repeated here.
        "r3d18_ft_all_lr1e-5": {"model": "r3d18", "trainable": "all", **ft, "lr": 1e-3, "backbone_lr": 1e-5},
    }


def build_network(cfg, spec) -> nn.Module:
    n, drop, pre = len(cfg["classes"]), cfg["training"]["dropout"], spec.get("pretrained", True)
    if spec["model"] == "cnn_lstm":
        return CNNLSTM(n, spec.get("backbone", "resnet18"), pre, spec["trainable"],
                       cfg["training"]["hidden_size"], drop)
    if spec["model"] == "r3d18":
        return R3D18(n, pre, spec["trainable"], drop)
    return Small3DCNN(n, drop)


def clip_source(cfg, spec, df, device) -> ClipSource:
    c = cfg["clips"]
    if spec["model"] == "cnn_lstm":
        return ClipSource(load_clip_cache(cfg, "2d"), df["target"], c["num_frames"], c["crop_2d"],
                          IMAGENET_MEAN, IMAGENET_STD, device)
    return ClipSource(load_clip_cache(cfg, "3d"), df["target"], c["num_frames"], c["crop_3d"],
                      KINETICS_MEAN, KINETICS_STD, device)


def train_network(cfg, spec, seed):
    df = load_metadata(cfg)
    idx = split_indices(df, cfg["validation"]["holdout_fold"])
    set_seed(seed)
    model = build_network(cfg, spec)
    if spec["model"] == "r3d18" and spec["trainable"] != "all":
        # Small enough for the CPU, so it can run next to a GPU job.
        torch.set_num_threads(4)
        source = ActivationSource(np.load(activation_path(cfg), mmap_mode="r"), df["target"], torch.device("cpu"))
        result = fit(R3D18Tail(model), source, idx["train"], idx["val"], {**base_opt(cfg), **spec}, seed)
        result["train_seconds"] += load_json(cfg["paths"]["results"] / "embedding_seconds.json")["r3d18_views"]
        return model, result
    device = get_device()
    model = model.to(device)
    result = fit(model, clip_source(cfg, spec, df, device), idx["train"], idx["val"], {**base_opt(cfg), **spec}, seed)
    return model, result


def save_run(cfg, name, spec, seed, model, result):
    """Weights + everything needed to rebuild the model; the JSON holds the learning curves."""
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()}, "spec": spec, "seed": seed},
               cfg["paths"]["checkpoints"] / f"{name}_seed{seed}.pt")
    save_json({"name": name, "spec": spec, "seed": seed,
               "parameters": sum(p.numel() for p in model.parameters()),
               "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad), **result},
              cfg["paths"]["results"] / "dl_networks" / f"{name}_seed{seed}.json")


def run_network(cfg, name, spec, seed):
    if (cfg["paths"]["results"] / "dl_networks" / f"{name}_seed{seed}.json").exists():
        return
    model, result = train_network(cfg, spec, seed)
    save_run(cfg, name, spec, seed, model, result)
    print(f"{name} seed{seed} val F1={result['val']['macro_f1']:.3f} acc={result['val']['accuracy']:.3f} "
          f"train F1={result['train_at_best']['macro_f1']:.3f} epoch {result['best_epoch']}/{result['epochs_run']} "
          f"{result['train_seconds']:.0f}s", flush=True)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def stage_networks(cfg, only=None):
    for name, spec in network_experiments(cfg).items():
        if only is None or name in only:
            run_network(cfg, name, spec, cfg["seed"])


# ------------------------------------------------------------------------------------ final training
FAMILIES = {"CNN+LSTM (fine-tuned)": "cnn_lstm_ft", "3D CNN (small, scratch)": "small3d_scratch",
            "3D CNN (R3D-18, fine-tuned)": "r3d18_ft"}


def stage_final(cfg):
    """Choose one configuration per family on validation data only, then train it with three seeds."""
    res = cfg["paths"]["results"]
    study = pd.read_csv(res / "dl_head_study.csv")
    tuned = study[(study["kind"] == "lstm") & (study["order"] == "normal")]
    head_name = tuned.loc[tuned["cv_macro_f1"].idxmax(), "name"]
    selected = {"CNN+LSTM (frozen)": {"run": "cnn_lstm_frozen", "config": head_name,
                                      "criterion": "grouped 5-fold CV macro-F1"}}
    nets, runs = network_experiments(cfg), {}
    for name in nets:
        runs[name] = load_json(res / "dl_networks" / f"{name}_seed{cfg['seed']}.json")
    for family, prefix in FAMILIES.items():
        best = max((n for n in nets if n.startswith(prefix)),
                   key=lambda n: (runs[n]["val"]["macro_f1"], -runs[n]["val"]["loss"]))
        selected[family] = {"run": best, "config": best, "criterion": "fold-0 validation macro-F1"}
    selected["CNN+LSTM (scratch)"] = {"run": "cnn_lstm_scratch", "config": "cnn_lstm_scratch",
                                      "criterion": "ablation: no transfer learning"}
    save_json(selected, res / "dl_selected.json")

    spec = head_experiments()[head_name]
    for seed in cfg["training"]["final_seeds"]:
        if not (res / "dl_networks" / f"cnn_lstm_frozen_seed{seed}.json").exists():
            model, result = train_head(cfg, spec, cfg["validation"]["holdout_fold"], seed)
            result["train_seconds"] += load_json(res / "embedding_seconds.json")[spec["backbone"]]
            save_run(cfg, "cnn_lstm_frozen", {"model": "head", **spec}, seed, model, result)
    for info in selected.values():
        if info["run"] in nets:
            for seed in cfg["training"]["final_seeds"]:
                run_network(cfg, info["run"], nets[info["run"]], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("embed", "heads", "networks", "final"), nargs="+",
                        default=("embed", "heads", "networks", "final"))
    parser.add_argument("--only", nargs="+", help="network experiment names (stage 'networks')")
    args, config = parser.parse_args(), load_config()
    for stage in args.stage:
        if stage == "networks":
            stage_networks(config, args.only)
        else:
            {"embed": stage_embed, "heads": stage_heads, "final": stage_final}[stage](config)
