import torch

def sample_stratified(
    rays_o: torch.Tensor, 
    rays_d: torch.Tensor, 
    near: float, 
    far: float, 
    num_samples: int, 
    perturb: bool = True
) -> torch.Tensor:
    """
    Samples depth (z) values along rays using stratified sampling.
    Divides the ray into `num_samples` bins and draws one sample per bin.
    
    Args:
        rays_o: Ray origins of shape (N, 3). Used here to determine batch size.
        rays_d: Ray directions of shape (N, 3).
        near: The near bounding distance.
        far: The far bounding distance.
        num_samples: Number of samples per ray.
        perturb: If True, samples randomly within each bin. If False, takes the bin center.
        
    Returns:
        z_vals: Sampled depth values of shape (N, num_samples).
    """
    batch_size = rays_o.shape[0]
    
    # Create linearly spaced bins between 0 and 1
    t_vals = torch.linspace(0.0, 1.0, steps=num_samples, device=rays_o.device)
    
    # Scale to near and far bounds
    # Shape expands to (N, num_samples)
    z_vals = near * (1.0 - t_vals) + far * t_vals
    z_vals = z_vals.expand(batch_size, num_samples)
    
    if perturb:
        # Get intervals between samples
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], dim=-1)
        lower = torch.cat([z_vals[..., :1], mids], dim=-1)
        
        # Sample uniformly randomly within those intervals
        t_rand = torch.rand(z_vals.shape, device=z_vals.device)
        z_vals = lower + (upper - lower) * t_rand
        
    return z_vals
