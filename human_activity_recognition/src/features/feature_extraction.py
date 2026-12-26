"""Hand-crafted motion features.

* ``base``     - the 27 features of the original notebook, unchanged.
* ``extended`` - base + 24 features describing *where*, *when* and *in which direction* motion occurs.

Usage:  python -m src.features.feature_extraction
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from src.data.dataset import load_metadata, video_info
from src.data.preprocessing import read_all_frames
from src.features.optical_flow import compensate_camera, farneback
from src.utils.config import ROOT, load_config

PAIR_STATS = ["total_speed", "camera_speed", "actor_speed", "moving_area", "vertical_motion", "speed_spread"]
BASE_NAMES = ([f"{s}_{a}" for a in ("mean", "std", "max") for s in PAIR_STATS]
              + [f"grid_{r}_{c}" for r in ("top", "mid", "bottom") for c in ("left", "centre", "right")])
EXTRA_NAMES = ([f"direction_{d}" for d in
                ("right", "down_right", "down", "down_left", "left", "up_left", "up", "up_right")]
               + [f"actor_speed_quarter{q}" for q in range(1, 5)]
               + [f"vertical_motion_quarter{q}" for q in range(1, 5)]
               + ["centroid_y_start", "centroid_y_end", "centroid_y_change", "centroid_x_range",
                  "motion_height", "motion_width", "peak_time", "peak_ratio"])


def pair_descriptors(g1, g2, threshold: float) -> tuple:
    """Statistics of one frame pair: 6 scalars, 3x3 grid, 8-bin direction histogram, motion geometry."""
    flow = farneback(g1, g2)
    camera, res = compensate_camera(flow)
    mag = np.linalg.norm(res, axis=2)
    scalars = [np.linalg.norm(flow, axis=2).mean(), np.linalg.norm(camera), mag.mean(),
               (mag > threshold).mean(), res[..., 1].mean(), mag.std()]
    h, w = mag.shape
    grid = [mag[i * h // 3:(i + 1) * h // 3, j * w // 3:(j + 1) * w // 3].mean()
            for i in range(3) for j in range(3)]
    total = mag.sum() + 1e-6
    # Bin 0 is centred on "right"; image y points down, so bin 2 is "down".
    bins = (np.round(np.arctan2(res[..., 1], res[..., 0]) / (np.pi / 4)).astype(int)) % 8
    hist = np.bincount(bins.ravel(), mag.ravel(), 8) / total
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (yy * mag).sum() / total, (xx * mag).sum() / total
    sy = np.sqrt((((yy - cy) ** 2) * mag).sum() / total)
    sx = np.sqrt((((xx - cx) ** 2) * mag).sum() / total)
    return scalars, grid, hist, [cy / h, cx / w, sy / h, sx / w]


def video_features(path, cfg: dict) -> np.ndarray:
    fc = cfg["features"]
    # Speeds are per frame and every HMDB51 clip has 30 fps, so faster recordings are thinned out to ~30.
    frames = read_all_frames(path)[::max(1, round(video_info(path)[1] / 30))]
    grays = {}

    def gray(i):
        if i not in grays:
            grays[i] = cv2.cvtColor(cv2.resize(frames[i], tuple(fc["flow_size"])), cv2.COLOR_BGR2GRAY)
        return grays[i]

    if len(frames) < 2:                       # imputed later, inside the model pipeline
        return np.full(len(BASE_NAMES) + len(EXTRA_NAMES), np.nan)
    starts = np.linspace(0, len(frames) - 2, fc["n_pairs"]).astype(int)
    pairs = [pair_descriptors(gray(s), gray(s + 1), fc["moving_threshold"]) for s in starts]
    scalars, grid, hist, geom = (np.array(x) for x in zip(*pairs))
    base = [scalars.mean(0), scalars.std(0), scalars.max(0), grid.mean(0)]

    speed = scalars[:, 2]
    quarters = lambda v: [q.mean() for q in np.array_split(v, 4)]
    cy = geom[:, 0]
    k = max(len(cy) // 4, 1)
    start, end = cy[:k].mean(), cy[-k:].mean()
    extra = [hist.mean(0), quarters(speed), quarters(scalars[:, 4]),
             [start, end, end - start, np.ptp(geom[:, 1]), geom[:, 2].mean(), geom[:, 3].mean(),
              speed.argmax() / max(len(speed) - 1, 1), speed.max() / (speed.mean() + 1e-6)]]
    return np.concatenate([np.ravel(x) for x in base + extra])


def extract_all(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda p: video_features(ROOT / p, cfg), df["path"]))
    return pd.DataFrame(rows, columns=BASE_NAMES + EXTRA_NAMES)


def load_features(cfg: dict) -> pd.DataFrame:
    """Rows are aligned with ``load_metadata``."""
    path = cfg["paths"]["processed"] / "flow_features.csv"
    if not path.exists():
        extract_all(cfg, load_metadata(cfg)).to_csv(path, index=False)
    return pd.read_csv(path)


if __name__ == "__main__":
    config = load_config()
    meta = load_metadata(config)
    feats = extract_all(config, meta)
    feats.to_csv(config["paths"]["processed"] / "flow_features.csv", index=False)
    print(feats.shape, "missing values:", int(feats.isna().sum().sum()))
