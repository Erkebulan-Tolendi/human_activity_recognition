"""One live camera session: a rolling window of frames and a loop that classifies the newest window.

Wire format, browser -> server: 8 bytes little-endian float64 (capture time in ms) + JPEG image.
Server -> browser: JSON messages of type 'ready', 'buffering', 'prediction' or 'error'.
"""
import asyncio
import struct
import time
from collections import deque

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

from webapp.backend.engine import WINDOW_SECONDS, Engine

MIN_FRAMES = 16               # the network looks at 16 frames
MIN_SPAN = 0.8 * WINDOW_SECONDS
MAX_FRAMES = 90
MAX_FRAME_BYTES = 400_000
MIN_INTERVAL = 0.35           # seconds between predictions, even if the model is faster
SMOOTHING = 3                 # the shown scores average this many windows, which prevents flicker


def decode(jpeg: bytes):
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 1280:
        raise ValueError("invalid camera frame")
    return frame


class LiveSession:
    def __init__(self, ws: WebSocket, engine: Engine):
        self.ws, self.engine = ws, engine
        self.buffer: deque = deque(maxlen=MAX_FRAMES)         # (seconds, jpeg bytes)
        self.fresh = asyncio.Event()

    async def run(self) -> None:
        await self.ws.send_json({"type": "ready", "window_seconds": WINDOW_SECONDS, "model": self.engine.name})
        tasks = [asyncio.create_task(self._receive()), asyncio.create_task(self._predict())]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                t.result()
        except WebSocketDisconnect:
            pass
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _receive(self) -> None:
        while True:
            message = await self.ws.receive_bytes()
            if not 8 < len(message) <= MAX_FRAME_BYTES:
                raise ValueError("camera frame has an unexpected size")
            stamp = struct.unpack("<d", message[:8])[0] / 1000
            if self.buffer and not 0 < stamp - self.buffer[-1][0] < 1.5:
                self.buffer.clear()                           # the tab slept or the clock jumped: start again
            self.buffer.append((stamp, message[8:]))
            while stamp - self.buffer[0][0] > WINDOW_SECONDS:
                self.buffer.popleft()
            self.fresh.set()

    def _classify(self, window) -> dict:
        return self.engine.predict_frames([decode(j) for _, j in window], [t for t, _ in window])

    async def _predict(self) -> None:
        """Always takes the newest window, so slow inference lowers the update rate but never builds a queue."""
        recent: deque = deque(maxlen=SMOOTHING)
        while True:
            await self.fresh.wait()
            self.fresh.clear()
            window = list(self.buffer)
            span = window[-1][0] - window[0][0] if window else 0
            if span < MIN_SPAN or len(window) < MIN_FRAMES:
                recent.clear()
                progress = min(span / MIN_SPAN, len(window) / MIN_FRAMES, 1)
                await self.ws.send_json({"type": "buffering", "progress": progress, "frames": len(window)})
                await asyncio.sleep(0.15)
                continue
            start = time.perf_counter()
            raw = await asyncio.to_thread(self._classify, window)
            recent.append([raw["scores"][c] for c in self.engine.classes])
            smooth = self.engine.result(np.mean(recent, axis=0), raw["motion"])
            await self.ws.send_json({"type": "prediction", **smooth, "latest_window": raw["activity"],
                                     "inference_ms": raw["inference_ms"], "frames": len(window), "span": span,
                                     "camera_fps": (len(window) - 1) / span})
            await asyncio.sleep(max(0.0, MIN_INTERVAL - (time.perf_counter() - start)))
