"""Metadata, leakage-safe splits and the batch sources that feed the networks."""
import re
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

from src.utils.config import ROOT


def source_group(file_name: str, label: str) -> str:
    """HMDB51 names are ``<source>_<class>_<body>_<camera>_...``; clips sharing <source>
    come from the same film/upload and must stay on the same side of a validation split."""
    return re.split(rf"_{label}_[a-z]_", file_name)[0]


def video_info(path) -> tuple:
    cap = cv2.VideoCapture(str(path))
    info = (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS),
            int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def read_official_split(cfg: dict) -> dict:
    """(label, file name) -> train/test/other, from the authors' own split files."""
    tags, out = {"0": "other", "1": "train", "2": "test"}, {}
    for cls in cfg["classes"]:
        f = cfg["paths"]["raw"] / "splits/official" / f"{cls}_test_split{cfg['dataset']['official_split']}.txt"
        for line in f.read_text().splitlines():
            if line.strip():
                name, tag = line.split()
                out[(cls, name)] = tags[tag]
    return out


def build_metadata(cfg: dict) -> pd.DataFrame:
    """One row per clip: path, label, split, source film, tags from the name, stream info, CV fold."""
    raw = cfg["paths"]["raw"]
    parts = [pd.read_csv(raw / "splits" / f"metadata_{s}.csv").assign(split=s) for s in ("train", "test")]
    df = pd.concat(parts, ignore_index=True)
    df = df[df["label"].isin(cfg["classes"])].copy()
    df["name"] = df["file_name"].str.split("/").str[-1]
    df["path"] = [f"{raw.relative_to(ROOT)}/videos/{l}/{n}" for l, n in zip(df["label"], df["name"])]
    missing = [p for p in df["path"] if not (ROOT / p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} clips missing, e.g. {missing[0]}; run src.data.download")
    df["group"] = [source_group(n, l) for n, l in zip(df["name"], df["label"])]
    df["quality"] = df["name"].str.extract(r"_(goo|med|bad)_\d+\.avi$")[0].map(
        {"goo": "good", "med": "medium", "bad": "bad"})
    df["camera"] = df["name"].str.extract(r"_(cm|nm)_np")[0].map({"cm": "moving", "nm": "static"})
    df[["frames", "fps", "width", "height"]] = [video_info(ROOT / p) for p in df["path"]]
    df["duration"] = df["frames"] / df["fps"]
    df["target"] = df["label"].map({c: i for i, c in enumerate(cfg["classes"])})
    df = df.sort_values(["split", "target", "name"], ascending=[False, True, True]).reset_index(drop=True)

    # Folds exist only inside the official training set; test rows keep fold = -1.
    df["fold"] = -1
    train = df.index[df["split"] == "train"]
    skf = StratifiedGroupKFold(cfg["validation"]["n_folds"], shuffle=True, random_state=cfg["seed"])
    for k, (_, val) in enumerate(skf.split(train, df.loc[train, "target"], df.loc[train, "group"])):
        df.loc[train[val], "fold"] = k
    return df.drop(columns="file_name")


def validate_metadata(df: pd.DataFrame, cfg: dict) -> dict:
    """Assert every property the experiments rely on; returns the facts that were checked."""
    ds = cfg["dataset"]
    counts = df.groupby(["label", "split"]).size().unstack()
    assert set(counts.index) == set(cfg["classes"])
    assert (counts["train"] == ds["expected_train_per_class"]).all(), counts
    assert (counts["test"] == ds["expected_test_per_class"]).all(), counts
    official = read_official_split(cfg)
    assert all(official[(l, n)] == s for l, n, s in zip(df["label"], df["name"], df["split"]))
    train, test = df[df["split"] == "train"], df[df["split"] == "test"]
    assert not set(train["name"]) & set(test["name"])
    same_class = set(zip(train["group"], train["label"])) & set(zip(test["group"], test["label"]))
    assert not same_class, same_class
    assert train.groupby("group")["fold"].nunique().max() == 1, "a source film spans two folds"
    assert train.groupby("fold")["label"].nunique().min() == len(cfg["classes"])
    films = set(train["group"]) & set(test["group"])
    return {"clips": len(df), "train": len(train), "test": len(test),
            "matches_official_split": True, "same_film_same_class_overlap": 0,
            "films_in_both_splits_with_different_class": len(films),
            "test_clips_from_those_films": int(test["group"].isin(films).sum())}


def load_metadata(cfg: dict, rebuild: bool = False) -> pd.DataFrame:
    path = cfg["paths"]["processed"] / "metadata.csv"
    if rebuild or not path.exists():
        df = build_metadata(cfg)
        validate_metadata(df, cfg)
        df.to_csv(path, index=False)
    return pd.read_csv(path)


def split_indices(df: pd.DataFrame, val_fold: int) -> dict:
    train = (df["split"] == "train").values
    fold = df["fold"].values
    return {"train": np.where(train & (fold != val_fold))[0],
            "val": np.where(train & (fold == val_fold))[0],
            "test": np.where(~train)[0]}


def temporal_indices(cached: int, wanted: int, rng=None) -> np.ndarray:
    """Pick ``wanted`` frames covering the clip: one per equal segment (random position if ``rng`` is given)."""
    edges = np.linspace(0, cached, wanted + 1)
    if rng is not None:
        pos = rng.uniform(edges[:-1], edges[1:])
    else:
        pos = (edges[:-1] + edges[1:]) / 2
    return np.clip(pos.astype(int), 0, cached - 1)


class ClipSource:
    """Batches of (B, T, 3, H, W) normalised clips from the uint8 memmap cache.

    Training augmentation: temporal jitter, horizontal flip, random crop, brightness/contrast.
    One spatial transform is drawn per clip and applied to all its frames. Cropping runs on a
    background thread and normalisation on the GPU, so data loading does not stall training.
    """

    def __init__(self, cache, targets, num_frames, crop, mean, std, device, augment=True):
        self.cache, self.targets = cache, np.asarray(targets)
        self.num_frames, self.crop, self.device, self.augment = num_frames, crop, device, augment
        self.mean = torch.tensor(mean, device=device).view(1, 1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 1, 3, 1, 1)

    def _load(self, idx, augment, rng):
        _, n, h, w, _ = self.cache.shape
        c, clips = self.crop, []
        for i in idx:
            frames = temporal_indices(n, self.num_frames, rng if augment else None)
            y, x = ((rng.integers(h - c + 1), rng.integers(w - c + 1)) if augment
                    else ((h - c) // 2, (w - c) // 2))
            clip = np.asarray(self.cache[i][frames, y:y + c, x:x + c])
            clips.append(clip[:, :, ::-1] if augment and rng.random() < 0.5 else clip)
        light = (rng.uniform([0.8, -0.1], [1.2, 0.1], (len(idx), 2)) if augment else None)
        return np.stack(clips), light

    def batches(self, indices, batch_size, train=False, rng=None):
        augment = train and self.augment
        order = rng.permutation(indices) if train else np.asarray(indices)
        chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        with ThreadPoolExecutor(1) as pool:          # one worker keeps the random stream ordered
            queue = deque()
            pending = iter(chunks)
            for chunk in pending:
                queue.append((chunk, pool.submit(self._load, chunk, augment, rng)))
                if len(queue) < 3:
                    continue
                yield self._to_device(*queue.popleft())
            while queue:
                yield self._to_device(*queue.popleft())

    def _to_device(self, chunk, future):
        return self.normalise(*future.result()), torch.from_numpy(self.targets[chunk]).long().to(self.device)

    def normalise(self, clips, light):
        # contiguous(): on Apple GPUs, Conv3d is about 7x slower on the strided result of permute().
        x = torch.from_numpy(clips.copy()).to(self.device).permute(0, 1, 4, 2, 3).contiguous().float() / 255
        if light is not None:
            light = torch.tensor(light, dtype=torch.float32, device=self.device).view(-1, 2, 1, 1, 1, 1)
            x = (x * light[:, 0] + light[:, 1]).clamp(0, 1)
        return (x - self.mean) / self.std


class FeatureSource:
    """Batches of (B, T, D) frame embeddings from a frozen CNN.

    ``features`` has shape (videos, 2, cached_frames, D); axis 1 is original / mirrored. Mirroring
    and temporal jitter are therefore still available as augmentation without running the CNN.
    ``order``: 'normal', 'shuffled' (destroys temporal order) or 'single' (middle frame only).
    """

    def __init__(self, features, targets, num_frames, device, augment=True, order="normal"):
        self.x, self.targets = features, np.asarray(targets)
        self.num_frames, self.device, self.augment, self.order = num_frames, device, augment, order
        # A fixed permutation per clip, so that evaluation is deterministic.
        perm = np.random.default_rng(0)
        self.perms = np.stack([perm.permutation(num_frames) for _ in range(len(features))])

    def batches(self, indices, batch_size, train=False, rng=None):
        augment = train and self.augment
        order = rng.permutation(indices) if train else np.asarray(indices)
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            clips = []
            for i in chunk:
                t = temporal_indices(self.x.shape[2], self.num_frames, rng if augment else None)
                if self.order == "shuffled":
                    t = rng.permutation(t) if train else t[self.perms[i]]
                elif self.order == "single":
                    t = t[len(t) // 2: len(t) // 2 + 1]
                clips.append(self.x[i, int(augment and rng.random() < 0.5)][t])
            yield (torch.from_numpy(np.stack(clips)).float().to(self.device),
                   torch.from_numpy(self.targets[chunk]).long().to(self.device))


class ActivationSource:
    """Batches of cached activations. ``views[:, 0]`` is the clean centre view used for evaluation;
    the remaining views are fixed random augmentations, one of which is drawn per epoch."""

    def __init__(self, views, targets, device):
        self.x, self.targets, self.device = views, np.asarray(targets), device

    def batches(self, indices, batch_size, train=False, rng=None):
        order = rng.permutation(indices) if train else np.asarray(indices)
        for s in range(0, len(order), batch_size):
            chunk = order[s:s + batch_size]
            v = rng.integers(1, self.x.shape[1], len(chunk)) if train else np.zeros(len(chunk), int)
            x = np.stack([self.x[i, k] for i, k in zip(chunk, v)]).astype(np.float32)
            yield torch.from_numpy(x).to(self.device), torch.from_numpy(self.targets[chunk]).long().to(self.device)
