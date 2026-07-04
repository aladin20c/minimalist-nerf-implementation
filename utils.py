"""Small generic helpers that do not belong to NeRF mathematics."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image


# ── Image I/O ────────────────────────────────────────────────────────────────

def load_image(path: str) -> np.ndarray:
    """Load an image as a float32 array in [0, 1], shape (H, W, 3)."""
    return np.array(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_image(image: np.ndarray, path: str) -> None:
    """Save a float32 array in [0, 1] as an image file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


# ── Metrics ───────────────────────────────────────────────────────────────────

def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return ((pred - target) ** 2).mean()


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse(pred, target))


# ── Tensor conversion ────────────────────────────────────────────────────────

def to_tensor(x: np.ndarray, device: str = "cpu") -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x)).float().to(device)


def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()