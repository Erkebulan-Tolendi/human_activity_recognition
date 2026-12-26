"""Farneback optical flow and camera-motion compensation (from the original notebook)."""
import cv2
import numpy as np


def farneback(gray1: np.ndarray, gray2: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def compensate_camera(flow: np.ndarray) -> tuple:
    """The median flow vector approximates camera motion; subtracting it leaves the actor's motion.
    This handles translation (pan/tilt) only, not zoom, rotation or parallax."""
    camera = np.median(flow.reshape(-1, 2), axis=0)
    return camera, flow - camera


def flow_to_rgb(flow: np.ndarray) -> np.ndarray:
    """Hue = direction, brightness = speed."""
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0] = (ang * 90 / np.pi).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
