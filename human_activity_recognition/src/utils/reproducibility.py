"""Seeding, device selection and environment capture."""
import os
import platform
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """CUDA, then Apple MPS, then CPU. Set HAR_DEVICE to override."""
    if os.environ.get("HAR_DEVICE"):
        return torch.device(os.environ["HAR_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work, so that wall-clock timings are meaningful."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def environment() -> dict:
    import cv2
    import sklearn
    import torchvision
    import xgboost

    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "python": platform.python_version(), "device": str(get_device()),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "opencv": cv2.__version__, "scikit-learn": sklearn.__version__,
        "xgboost": xgboost.__version__,
    }
