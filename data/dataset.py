import json
import torch
import numpy as np
from pathlib import Path
from typing import Tuple

from utils import load_image
from camera import get_rays

class NeRFDataset:
    """
    Lightweight container for images, poses, intrinsics, and scene bounds.
    Precomputes all rays at initialization for extremely fast random sampling.
    """
    def __init__(self, data_dir: str, device: str = "cpu"):
        self.data_dir = Path(data_dir)
        self.device = device
        
        # 1. Load manifest (transforms.json)
        manifest_path = self.data_dir / "transforms.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"[NeRFDataset] Manifest not found at {manifest_path}. Run prepare.py first.")
            
        with open(manifest_path, "r") as f:
            manifest = json.load(f)
            
        intrinsics = manifest["intrinsics"]
        bounds = manifest["bounds"]
        image_names = manifest["image_names"]
        
        self.focal = intrinsics["focal"]
        self.height = intrinsics["height"]
        self.width = intrinsics["width"]
        self.near = bounds["near"]
        self.far = bounds["far"]
        
        # Load poses (N, 4, 4)
        poses_np = np.load(self.data_dir / "poses.npy")
        self.poses = torch.from_numpy(poses_np).float().to(device)
        
        # Load images
        print(f"[NeRFDataset] Loading {len(image_names)} images...")
        images = []
        for img_name in image_names:
            img_path = self.data_dir / "images" / img_name
            img = load_image(str(img_path)).to(device)
            images.append(img)
        
        self.images = torch.stack(images, dim=0)  # Shape: (N, H, W, 3)
        
        # Precompute and flatten all rays for fast training sampling
        print("[NeRFDataset] Precomputing rays for all dataset images...")
        rays_o_list = []
        rays_d_list = []
        
        for pose in self.poses:
            ro, rd = get_rays(self.height, self.width, self.focal, pose)
            rays_o_list.append(ro)
            rays_d_list.append(rd)
            
        # Stack and flatten everything into shape (N * H * W, 3)
        self.rays_o = torch.stack(rays_o_list, dim=0).reshape(-1, 3)
        self.rays_d = torch.stack(rays_d_list, dim=0).reshape(-1, 3)
        self.rgbs = self.images.reshape(-1, 3)
        
        self.num_pixels = self.rgbs.shape[0]
        print(f"[NeRFDataset] Dataset loaded successfully. Total training rays: {self.num_pixels}")

    def sample_rays(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Samples a random batch of rays and their corresponding ground truth RGB colors
        from anywhere in the entire dataset.
        
        Args:
            batch_size: Number of rays to sample.
            
        Returns:
            rays_o: Ray origins of shape (batch_size, 3)
            rays_d: Ray directions of shape (batch_size, 3)
            target_rgb: Ground truth colors of shape (batch_size, 3)
        """
        # Generate random indices across the entire flattened pixel pool
        indices = torch.randint(0, self.num_pixels, (batch_size,), device=self.device)
        
        # Gather the corresponding rays and colors
        batch_rays_o = self.rays_o[indices]
        batch_rays_d = self.rays_d[indices]
        batch_rgbs = self.rgbs[indices]
        
        return batch_rays_o, batch_rays_d, batch_rgbs