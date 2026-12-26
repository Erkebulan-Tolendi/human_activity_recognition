"""Decode every video once and cache a fixed number of resized frames as uint8 memmaps.

Usage:  python -m src.data.preprocessing
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from src.data.dataset import load_metadata
from src.utils.config import ROOT, load_config


def read_all_frames(path) -> list:
    """Sequential decoding: exact, unlike seeking with CAP_PROP_POS_FRAMES in inter-coded video."""
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise IOError(f"could not decode {path}")
    return frames


def cache_path(cfg: dict, kind: str):
    return cfg["paths"]["processed"] / f"clips_{kind}.npy"


def build_clip_cache(cfg: dict, df) -> None:
    """The whole frame is resized to 4:3, so no actor is lost to a crop of wide-screen clips."""
    n = cfg["clips"]["cached_frames"]
    sizes = {k: tuple(cfg["clips"][f"size_{k}"]) for k in ("2d", "3d")}
    tmp = {k: cache_path(cfg, k).with_suffix(".partial.npy") for k in sizes}
    out = {k: np.lib.format.open_memmap(tmp[k], "w+", np.uint8, (len(df), n, *hw, 3))
           for k, hw in sizes.items()}

    def work(i):
        frames = read_all_frames(ROOT / df["path"].iloc[i])
        for j, f in enumerate(np.linspace(0, len(frames) - 1, n).round().astype(int)):
            rgb = cv2.cvtColor(frames[f], cv2.COLOR_BGR2RGB)
            for k, (h, w) in sizes.items():
                out[k][i, j] = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(work, range(len(df))))
    for k in sizes:
        out[k].flush()
        tmp[k].replace(cache_path(cfg, k))    # only a complete cache gets the final name


def load_clip_cache(cfg: dict, kind: str) -> np.ndarray:
    """kind: '2d' (240x320) or '3d' (128x171). Shape (videos, frames, H, W, 3)."""
    if not cache_path(cfg, kind).exists():
        build_clip_cache(cfg, load_metadata(cfg))
    return np.load(cache_path(cfg, kind), mmap_mode="r")


if __name__ == "__main__":
    config = load_config()
    meta = load_metadata(config, rebuild=True)
    build_clip_cache(config, meta)
    print({k: load_clip_cache(config, k).shape for k in ("2d", "3d")})
