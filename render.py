import torch
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from config import Config
from camera import get_rays
from encoding import positional_encoding
from sampling import sample_stratified, sample_pdf

def volume_render(
    raw: torch.Tensor, 
    z_vals: torch.Tensor, 
    rays_d: torch.Tensor, 
    raw_noise_std: float = 0.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Transforms network raw outputs into RGB colors and depths using 
    differentiable volume rendering.
    """
    # Compute physical distances (deltas) between consecutive sampled points
    dists = z_vals[..., 1:] - z_vals[..., :-1]
    
    # Add a large distance to the last segment to represent "infinity" (background)
    infinity = torch.tensor([1e10], device=z_vals.device).expand(dists[..., :1].shape)
    dists = torch.cat([dists, infinity], dim=-1)  
    
    # Scale deltas by the norm of the ray direction to get actual physical distances
    dists = dists * torch.linalg.norm(rays_d[..., None, :], dim=-1)
    
    # Extract RGB and Density
    rgb = raw[..., :3]  
    
    # Extract density (sigma) and apply ReLU to ensure non-negativity.
    # Noise injection prevents "floaty" artifacts during early training.
    raw_density = raw[..., 3]
    if raw_noise_std > 0.0:
        raw_density = raw_density + torch.randn_like(raw_density) * raw_noise_std
    sigma = F.relu(raw_density)  
    
    # Volume Rendering Equations (Strictly following the NeRF paper)
    # Alpha = 1 - exp(-sigma * delta)
    alpha = 1.0 - torch.exp(-sigma * dists)
    
    # Transmittance = Product of previous (1 - alpha)
    # Epsilon (1e-10) prevents numerical instability
    cumprod = torch.cumprod(1.0 - alpha + 1e-10, dim=-1)
    transmittance = torch.cat([torch.ones_like(cumprod[..., :1]), cumprod[..., :-1]], dim=-1)
    
    # Weights = Transmittance * Alpha
    weights = alpha * transmittance
    
    # RGB = Sum of weights * colors
    rgb_map = torch.sum(weights[..., None] * rgb, dim=-2)
    
    # Expected depth map
    depth_map = torch.sum(weights * z_vals, dim=-1)
    
    return rgb_map, depth_map, weights


def render_rays(
    rays_o: torch.Tensor, 
    rays_d: torch.Tensor, 
    near: float, 
    far: float, 
    coarse_model: torch.nn.Module, 
    fine_model: Optional[torch.nn.Module], 
    config: Config,
    is_train: bool = True
) -> Dict[str, torch.Tensor]:
    """
    Executes the complete NeRF coarse-to-fine rendering pipeline for a batch of rays.
    """
    # View directions must be normalized before positional encoding
    view_dirs = rays_d / torch.linalg.norm(rays_d, dim=-1, keepdim=True)
    
    # ==========================
    # COARSE NETWORK PASS
    # ==========================
    z_vals_coarse = sample_stratified(rays_o, rays_d, near, far, config.coarse_samples, perturb=is_train)
    pts_coarse = rays_o[..., None, :] + rays_d[..., None, :] * z_vals_coarse[..., None, :]
    
    flat_pts_coarse = pts_coarse.reshape(-1, 3)
    flat_dirs_coarse = view_dirs[:, None, :].expand(pts_coarse.shape).reshape(-1, 3)
    
    pts_encoded = positional_encoding(flat_pts_coarse, config.position_encoding_frequencies)
    dirs_encoded = positional_encoding(flat_dirs_coarse, config.direction_encoding_frequencies)
    
    raw_coarse = coarse_model(pts_encoded, dirs_encoded)
    raw_coarse = raw_coarse.reshape(list(pts_coarse.shape[:-1]) + [4])
    
    rgb_coarse, depth_coarse, weights_coarse = volume_render(
        raw_coarse, z_vals_coarse, rays_d, raw_noise_std=1.0 if is_train else 0.0
    )
    
    ret = {'rgb_coarse': rgb_coarse, 'depth_coarse': depth_coarse}
    
    # ==========================
    # FINE NETWORK PASS
    # ==========================
    if fine_model is not None:
        # Get bin midpoints from coarse sampling
        z_vals_mid = 0.5 * (z_vals_coarse[..., 1:] + z_vals_coarse[..., :-1])
        
        # Draw fine samples using the weights from the coarse network
        z_vals_fine = sample_pdf(
            z_vals_mid, weights_coarse[..., 1:-1], config.fine_samples, deterministic=not is_train
        )
        z_vals_fine = z_vals_fine.detach()
        
        # Combine and sort all samples along the ray
        z_vals_combined, _ = torch.sort(torch.cat([z_vals_coarse, z_vals_fine], dim=-1), dim=-1)
        pts_combined = rays_o[..., None, :] + rays_d[..., None, :] * z_vals_combined[..., None, :]
        
        flat_pts_combined = pts_combined.reshape(-1, 3)
        flat_dirs_combined = view_dirs[:, None, :].expand(pts_combined.shape).reshape(-1, 3)
        
        pts_encoded_fine = positional_encoding(flat_pts_combined, config.position_encoding_frequencies)
        dirs_encoded_fine = positional_encoding(flat_dirs_combined, config.direction_encoding_frequencies)
        
        raw_fine = fine_model(pts_encoded_fine, dirs_encoded_fine)
        raw_fine = raw_fine.reshape(list(pts_combined.shape[:-1]) + [4])
        
        rgb_fine, depth_fine, _ = volume_render(
            raw_fine, z_vals_combined, rays_d, raw_noise_std=1.0 if is_train else 0.0
        )
        
        ret['rgb_fine'] = rgb_fine
        ret['depth_fine'] = depth_fine

    return ret


@torch.no_grad()
def render_image(
    pose: torch.Tensor, 
    height: int, 
    width: int, 
    focal: float, 
    coarse_model: torch.nn.Module, 
    fine_model: Optional[torch.nn.Module], 
    config: Config,
    near: float,
    far: float
) -> torch.Tensor:
    """
    Renders a full image iteratively in chunks to avoid GPU out-of-memory errors.
    """
    # Get ray origins and directions for the entire image
    rays_o, rays_d = get_rays(height, width, focal, pose)
    
    # Flatten to [H*W, 3] for batching
    rays_o = rays_o.reshape(-1, 3)
    rays_d = rays_d.reshape(-1, 3)
    
    all_rgbs = []
    
    # Render in memory-safe chunks
    for i in range(0, rays_o.shape[0], config.render_chunk):
        ro_chunk = rays_o[i : i + config.render_chunk]
        rd_chunk = rays_d[i : i + config.render_chunk]
        
        ret = render_rays(
            ro_chunk, rd_chunk, near, far, coarse_model, fine_model, config, is_train=False
        )
        
        # Fall back to coarse RGB if the fine model is not provided
        final_rgb = ret['rgb_fine'] if fine_model is not None else ret['rgb_coarse']
        all_rgbs.append(final_rgb.cpu())
        
    # Reassemble the image tensor
    img_flat = torch.cat(all_rgbs, dim=0)
    img = img_flat.reshape(height, width, 3)
    
    return img