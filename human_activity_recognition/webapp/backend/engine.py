"""Inference engine of the web application.

It loads the trained network once and feeds it through the project's own preprocessing
(``src.training.evaluate``), so the website and ``python -m src.predict`` give the same scores.
"""
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from src.features.feature_extraction import pair_descriptors
from src.predict import available_networks, default_model, stillness_limit
from src.training.evaluate import clip_frame_indices, frames_to_tensor, load_network
from src.utils.config import load_config
from src.utils.reproducibility import get_device

WINDOW_SECONDS = 2.5          # close to the median length of the training clips (2.1 s)
WHOLE_CLIP_SECONDS = 4.5      # 95 % of the training clips are shorter; such videos are analysed in one piece
MAX_VIDEO_SECONDS = 120
MAX_VIDEO_PIXELS = 3840 * 2160


class VideoError(ValueError):
    """A problem with the user's video, with a message that can be shown to them."""


@dataclass
class VideoInfo:
    frames: int
    fps: float
    width: int
    height: int

    @property
    def duration(self) -> float:
        return self.frames / self.fps


def probe(path) -> VideoInfo:
    """Count frames by decoding, because headers of phone and browser videos are often wrong."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("This file could not be opened as a video. It may be damaged or use an unsupported codec.")
        limit, count, last_ms, size = time.monotonic() + 120, 0, 0.0, None
        while cap.grab():
            count += 1
            last_ms = max(last_ms, cap.get(cv2.CAP_PROP_POS_MSEC))
            if size is None:
                ok, frame = cap.retrieve()
                if not ok:
                    raise VideoError("The video frames could not be decoded.")
                size = frame.shape[1], frame.shape[0]
                if size[0] * size[1] > MAX_VIDEO_PIXELS:
                    raise VideoError("The resolution is higher than 4K. Please export a smaller version.")
            if last_ms > MAX_VIDEO_SECONDS * 1000 or count > MAX_VIDEO_SECONDS * 240:
                raise VideoError(f"The video is longer than {MAX_VIDEO_SECONDS} seconds. Please trim it.")
            if time.monotonic() > limit:
                raise VideoError("Decoding took too long. Please use a shorter or smaller video.")
        if count < 8:
            raise VideoError("The file has fewer than 8 frames. Activity recognition needs a short video, not a photo.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if last_ms > 0:                                       # measured rate; browser recordings report nonsense
            measured = (count - 1) / (last_ms / 1000)
            if not 1 <= fps <= 240 or abs(fps - measured) > .2 * measured:
                fps = measured
        if not 1 <= fps <= 240:
            fps = 30.0
        return VideoInfo(count, fps, *size)
    finally:
        cap.release()


def plan_windows(info: VideoInfo) -> list:
    """[(first frame, frame count)]. Short videos stay whole; long ones get half-overlapping windows."""
    if info.duration <= WHOLE_CLIP_SECONDS:
        return [(0, info.frames)]
    length = min(info.frames, max(16, round(WINDOW_SECONDS * info.fps)))
    starts = list(range(0, info.frames - length + 1, max(1, length // 2)))
    if starts[-1] + length < info.frames:                    # cover the end of the video as well
        starts.append(info.frames - length)
    return [(s, length) for s in starts]


class Engine:
    def __init__(self):
        self.cfg = load_config()
        self.classes = list(self.cfg["classes"])
        self.device = get_device()
        self.name = default_model(self.cfg)
        self.run = available_networks(self.cfg)[self.name]
        self.net, self.spec = load_network(self.cfg, self.run, self.cfg["training"]["final_seeds"][0], self.device)
        self.still_limit = stillness_limit(self.cfg)
        self.lock = threading.Lock()                          # one inference at a time on the device
        blank = [np.zeros((240, 320, 3), np.uint8)] * 16
        self._scores(blank)                                   # compiles GPU kernels before the first user
        start = time.perf_counter()
        self._scores(blank)
        self.warm_ms = 1000 * (time.perf_counter() - start)

    # ------------------------------------------------------------------ building blocks
    def _scores(self, selected) -> np.ndarray:
        with self.lock, torch.inference_mode():
            x = frames_to_tensor(selected, self.cfg, self.spec, self.device)
            return self.net(x).softmax(1)[0].float().cpu().numpy()

    def _small_gray(self, frame):
        return cv2.cvtColor(cv2.resize(frame, tuple(self.cfg["features"]["flow_size"])), cv2.COLOR_BGR2GRAY)

    def _motion(self, pairs, seconds_apart: float) -> float:
        """Mean actor speed in px per 1/30 s, the unit of the training feature."""
        threshold = self.cfg["features"]["moving_threshold"]
        speed = np.mean([pair_descriptors(a, b, threshold)[0][2] for a, b in pairs])
        return float(speed / (seconds_apart * 30))

    def result(self, scores, motion) -> dict:
        best = int(np.argmax(scores))
        return {"activity": self.classes[best], "confidence": float(scores[best]),
                "scores": {c: float(p) for c, p in zip(self.classes, scores)},
                "motion": motion, "still": bool(motion < self.still_limit)}

    # ------------------------------------------------------------------ camera and frame sequences
    def predict_frames(self, frames, times) -> dict:
        """Classify distinct BGR frames captured at ``times`` (seconds, increasing).

        Cameras deliver frames irregularly, so the network's frames are chosen by time, not by
        position. That matches the evenly spaced frames it was trained on.
        """
        start = time.perf_counter()
        times = np.asarray(times, float)
        grid = np.linspace(times[0], times[-1], self.cfg["clips"]["cached_frames"])
        grid = grid[clip_frame_indices(len(grid), self.cfg, self.spec)]
        scores = self._scores([frames[int(np.abs(times - t).argmin())] for t in grid])
        first = np.unique(np.linspace(0, len(frames) - 2, 8).astype(int))
        speeds = [self._motion([(self._small_gray(frames[i]), self._small_gray(frames[i + 1]))],
                               max(times[i + 1] - times[i], 1e-3)) for i in first]
        return {**self.result(scores, float(np.mean(speeds))),
                "inference_ms": 1000 * (time.perf_counter() - start)}

    # ------------------------------------------------------------------ video files
    def analyse_video(self, path):
        """Generator of progress events; the last event has type 'result'.

        Only the frames that are needed are kept in memory. For short videos the network input is
        the same as in ``python -m src.predict``.
        """
        started = time.perf_counter()
        yield {"type": "progress", "stage": "Reading video", "value": 0.05}
        info = probe(path)
        windows = plan_windows(info)
        step = max(1, round(info.fps / 30))
        jobs, wanted_full, wanted_gray = [], {}, {}
        for first, length in windows:
            net_idx = first + clip_frame_indices(length, self.cfg, self.spec)
            thin = np.arange(first, first + length, step)
            s = np.linspace(0, len(thin) - 2, self.cfg["features"]["n_pairs"]).astype(int)
            pairs = [(int(thin[i]), int(thin[i + 1])) for i in s]
            jobs.append((first, length, [int(i) for i in net_idx], pairs))
            end = first + length - 1
            for i in net_idx:
                wanted_full[int(i)] = end
            for i in {f for p in pairs for f in p}:
                wanted_gray[i] = end

        cap, full, gray, segments, position = cv2.VideoCapture(str(path)), {}, {}, [], 0
        try:
            for n, (first, length, net_idx, pairs) in enumerate(jobs):
                while position < first + length and cap.grab():
                    if position in wanted_full or position in wanted_gray:
                        ok, frame = cap.retrieve()
                        if not ok:
                            raise VideoError("A part of the video could not be decoded.")
                        if position in wanted_full:
                            full[position] = frame
                        if position in wanted_gray:
                            gray[position] = self._small_gray(frame)
                    position += 1
                if position < first + length:
                    raise VideoError("The video ended unexpectedly while it was being decoded.")
                scores = self._scores([full[i] for i in net_idx])
                motion = self._motion([(gray[a], gray[b]) for a, b in pairs], step / info.fps)
                segments.append({"start": first / info.fps, "end": (first + length) / info.fps,
                                 **self.result(scores, motion)})
                following = jobs[n + 1][0] if n + 1 < len(jobs) else info.frames
                full = {i: f for i, f in full.items() if i >= following}
                gray = {i: f for i, f in gray.items() if i >= following}
                yield {"type": "progress", "stage": f"Analyzing segment {n + 1} of {len(jobs)}",
                       "value": 0.1 + 0.9 * (n + 1) / len(jobs)}
        finally:
            cap.release()

        # The summary averages the segments with movement; still ones would only add arbitrary votes.
        moving = [s for s in segments if not s["still"]] or segments
        mean = np.mean([[s["scores"][c] for c in self.classes] for s in moving], axis=0)
        summary = self.result(mean, float(np.mean([s["motion"] for s in segments])))
        summary["still"] = all(s["still"] for s in segments)
        yield {"type": "result", **summary, "segments": segments,
               "video": {"duration": info.duration, "fps": info.fps, "width": info.width, "height": info.height,
                         "frames": info.frames},
               "processing_ms": 1000 * (time.perf_counter() - started), "model": self.name}
