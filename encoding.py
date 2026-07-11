import torch

def positional_encoding(x: torch.Tensor, num_frequencies: int, include_input: bool = True) -> torch.Tensor:
    """
    Applies the Fourier positional encoding to the input tensor.
    
    This maps continuous inputs (like 3D coordinates or viewing directions)
    into a higher dimensional space to allow the MLP to easily model high-frequency functions.
    
    Args:
        x: Input tensor of shape (..., D). Usually D=3 for positions or directions.
        num_frequencies: Number of frequency bands (L).
        include_input: Whether to include the raw input 'x' in the output. 
                       Original NeRF includes it.
        
    Returns:
        Encoded tensor of shape (..., D + D * 2 * L) if include_input is True,
        otherwise (..., D * 2 * L).
    """
    # Start the list of encoded features with the raw input if requested
    encodings = [x] if include_input else []
    
    # Iterate through the frequency bands: 2^0, 2^1, ..., 2^(L-1)
    for i in range(num_frequencies):
        freq = 2.0 ** i
        
        # Apply sine and cosine at this frequency band
        encodings.append(torch.sin(freq * x))
        encodings.append(torch.cos(freq * x))
        
    # Concatenate all features along the last dimension
    return torch.cat(encodings, dim=-1)