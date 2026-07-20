import torch
import numpy as np
from PIL import Image

def get_optimal_device() -> str:
    """Return available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"

def load_image(path: str) -> torch.Tensor:
    """
    Loads an image from path and converts it to a PyTorch tensor.
    Returns:
        Tensor of shape (H, W, 3) with float32 values in [0, 1].
    """
    img = Image.open(path).convert("RGB")
    img_np = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(img_np)


def save_image(image: torch.Tensor, path: str) -> None:
    """
    Saves a PyTorch tensor as an image to the given path.
    Args:
        image: Tensor of shape (H, W, 3) with values expected in [0, 1].
    """
    # Ensure tensor is on CPU, detached, and clamped to valid color range
    img_np = image.detach().cpu().numpy()
    img_uint8 = (img_np * 255.0).astype(np.uint8)
    Image.fromarray(img_uint8).save(path)

def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Calculates the Mean Squared Error between predictions and targets.
    """
    return torch.mean((pred - target) ** 2)

def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Calculates the Peak Signal-to-Noise Ratio (PSNR).
    Assumes values are in the range [0, 1].
    """
    mse_val = mse(pred, target)
    if mse_val == 0:
        return torch.tensor(float('inf'), device=pred.device)
    # PSNR = 20 * log10(MAX) - 10 * log10(MSE). Since MAX is 1.0, it simplifies to:
    return -10.0 * torch.log10(mse_val)