from dataclasses import dataclass
from typing import Optional
from utils import get_optimal_device

@dataclass
class Config:

    # Preprocessing
    frame_step: int = 20
    image_max_size: int = 256

    # Positional encoding
    position_encoding_frequencies: int = 10
    direction_encoding_frequencies: int = 4

    # NeRF MLP
    hidden_width: int = 256
    num_layers: int = 8

    # Ray sampling
    coarse_samples: int = 64  # Added back: needed for the coarse network pass
    fine_samples: int = 128
    perturb: bool = True

    # Training
    rays_per_batch: int = 1024
    learning_rate: float = 5e-4
    # Exponential LR decay: lr decays by 10× over this many steps.
    lr_decay_steps: int = 250_000
    iterations: int = 200_000
    checkpoint_dir: str = "checkpoints"
    checkpoint_every: int = 10_000
    validate_every: int = 5_000
    log_every: int = 10

    # Scene bounds (None → inferred from COLMAP data)
    near: Optional[float] = None
    far: Optional[float] = None

    # Rendering
    render_chunk: int = 1024  # rays per forward pass during inference
    
    # Device
    device: str = get_optimal_device()