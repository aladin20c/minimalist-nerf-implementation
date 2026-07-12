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
    
    # Scale to near and far bounds. Shape expands to (N, num_samples)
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



def sample_pdf(
    bins: torch.Tensor, 
    weights: torch.Tensor, 
    num_samples: int, 
    deterministic: bool = False
) -> torch.Tensor:
    """
    Hierarchical importance sampling. 
    Uses the weights assigned to the coarse samples to sample more heavily 
    in regions of high density (e.g., solid surfaces).
    
    Args:
        bins: Bin edges of shape (N, num_coarse_samples - 1). Often the midpoints of coarse z_vals.
        weights: Weights from the coarse volume rendering of shape (N, num_coarse_samples - 2).
        num_samples: Number of new fine samples to draw.
        deterministic: If True, uses evenly spaced percentiles. If False, samples percentiles randomly.
        
    Returns:
        samples: Fine depth (z) values of shape (N, num_samples).
    """
    # Normalize weights to create a Probability Density Function (PDF)
    weights = weights + 1e-5  # Add a small epsilon to prevent NaNs/division by zero
    pdf = weights / torch.sum(weights, dim=-1, keepdim=True)
    
    # Convert PDF to Cumulative Density Function (CDF)
    cdf = torch.cumsum(pdf, dim=-1)
    # Pad CDF with a leading 0 so it starts from 0 to 1
    cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], dim=-1)
    
    # Draw random uniform samples (or deterministic evenly-spaced ones) to sample the CDF
    if deterministic:
        u = torch.linspace(0.0, 1.0, steps=num_samples, device=bins.device)
        u = u.expand(list(cdf.shape[:-1]) + [num_samples])
    else:
        u = torch.rand(list(cdf.shape[:-1]) + [num_samples], device=bins.device)
        
    u = u.contiguous()
    
    # Invert the CDF: find the indices where the random samples 'u' fall into the CDF bins
    inds = torch.searchsorted(cdf, u, right=True)
    
    # Clamp out-of-bounds indices
    below = torch.max(torch.zeros_like(inds - 1), inds - 1)
    above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
    inds_g = torch.stack([below, above], dim=-1)  # Shape: (N, num_samples, 2)
    
    # Gather the corresponding CDF values and bin edges
    matched_shape = [inds_g.shape[0], inds_g.shape[1], cdf.shape[-1]]
    
    cdf_g = torch.gather(cdf.unsqueeze(1).expand(matched_shape), 2, inds_g)
    bins_g = torch.gather(bins.unsqueeze(1).expand(matched_shape), 2, inds_g)
    
    # Interpolate the actual depth values within the selected bins
    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)  # Prevent division by zero
    
    t = (u - cdf_g[..., 0]) / denom
    samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
    
    return samples
