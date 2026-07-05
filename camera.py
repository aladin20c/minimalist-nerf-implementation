import torch
from typing import Tuple

def get_rays(height: int, width: int, focal: float, c2w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates ray origins and directions for every pixel in an image.
    
    Args:
        height: Image height.
        width: Image width.
        focal: Camera focal length.
        c2w: Camera-to-world transformation matrix of shape (3, 4) or (4, 4).
        
    Returns:
        rays_o: Ray origins of shape (H, W, 3).
        rays_d: Ray directions of shape (H, W, 3).
    """
    # Create meshgrid of pixel coordinates (indexing='xy' ensures i is width, j is height)
    i, j = torch.meshgrid(
        torch.arange(width, dtype=torch.float32, device=c2w.device),
        torch.arange(height, dtype=torch.float32, device=c2w.device),
        indexing='xy'
    )
    
    # Define camera directions in camera coordinate system (OpenGL/NeRF convention)
    # X right, Y up, Z backwards
    dirs = torch.stack([
        (i - width * 0.5) / focal,
        -(j - height * 0.5) / focal,
        -torch.ones_like(i)
    ], dim=-1)
    
    # Rotate ray directions from camera frame to world frame
    # dirs is (H, W, 3), c2w rotation is (3, 3). 
    # Matrix multiplication with transposed rotation matrix handles the transformation.
    rays_d = dirs @ c2w[:3, :3].T
    
    # Ray origins are simply the camera's translation vector, expanded to match rays_d
    rays_o = c2w[:3, 3].expand_as(rays_d)
    
    return rays_o, rays_d


def get_rays_for_pixels(pixels: torch.Tensor, height: int, width: int, focal: float, c2w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Generates ray origins and directions for a specific batch of pixel coordinates.
    Useful during training to sample random batches of rays instead of full images.
    
    Args:
        pixels: Tensor of shape (N, 2) containing (x, y) pixel coordinates.
        height: Image height.
        width: Image width.
        focal: Camera focal length.
        c2w: Camera-to-world transformation matrix of shape (3, 4) or (4, 4).
        
    Returns:
        rays_o: Ray origins of shape (N, 3).
        rays_d: Ray directions of shape (N, 3).
    """
    x = pixels[:, 0]
    y = pixels[:, 1]
    
    # Define camera directions in camera coordinate system
    dirs = torch.stack([
        (x - width * 0.5) / focal,
        -(y - height * 0.5) / focal,
        -torch.ones_like(x)
    ], dim=-1)
    
    # Rotate to world frame
    rays_d = dirs @ c2w[:3, :3].T
    
    # Get origins
    rays_o = c2w[:3, 3].expand_as(rays_d)
    
    return rays_o, rays_d


def normalize_poses(poses: torch.Tensor) -> torch.Tensor:
    """
    Centers the camera poses around the origin and scales them so all cameras
    fall within a unit sphere. This ensures stable training.
    
    Args:
        poses: Camera-to-world matrices of shape (N, 3, 4) or (N, 4, 4).
        
    Returns:
        Normalized poses of the same shape.
    """
    normalized_poses = poses.clone()
    
    # Center the poses by subtracting the mean translation
    center = normalized_poses[:, :3, 3].mean(dim=0)
    normalized_poses[:, :3, 3] -= center
    
    # Scale the poses so the furthest camera is at distance 1.0 from the origin
    scale = torch.max(torch.linalg.norm(normalized_poses[:, :3, 3], dim=-1))
    if scale > 0:
        normalized_poses[:, :3, 3] /= scale
        
    return normalized_poses


def transform_poses(poses: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    """
    Applies a global 4x4 transformation matrix to a batch of camera poses.
    
    Args:
        poses: Camera-to-world matrices of shape (N, 4, 4).
        transform: Transformation matrix of shape (4, 4).
        
    Returns:
        Transformed poses of shape (N, 4, 4).
    """
    # Matrix multiplication: Transform @ C2W
    return transform @ poses