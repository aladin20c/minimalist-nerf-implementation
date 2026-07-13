import torch
import torch.nn as nn
import torch.nn.functional as F

class NeRF(nn.Module):
    """
    The complete original Neural Radiance Field (NeRF) MLP architecture.
    """
    def __init__(
        self, 
        pos_dim: int = 63,
        dir_dim: int = 27,
        hidden_width: int = 256, 
        view_width: int = 128,
        num_layers: int = 8,
        skip_layer: int = 4
    ):
        super().__init__()
        self.skip_layer = skip_layer
        
        # Spatial Branch
        self.pts_linears = nn.ModuleList()
        
        # Input layer
        self.pts_linears.append(nn.Linear(pos_dim, hidden_width))
        
        # Hidden layers
        for i in range(1, num_layers):
            if i == skip_layer:
                # The skip layer expects the concatenated dimensions
                self.pts_linears.append(nn.Linear(hidden_width + pos_dim, hidden_width))
            else:
                self.pts_linears.append(nn.Linear(hidden_width, hidden_width))
                
        # Density Prediction (outputs RAW scalar sigma)
        self.density_layer = nn.Linear(hidden_width, 1)
        
        # View-dependent Color Branch
        self.views_linear = nn.Linear(hidden_width + dir_dim, view_width)
        self.rgb_layer = nn.Linear(view_width, 3)

    def forward(self, x: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the NeRF MLP.
        Returns:
            outputs: Network outputs containing RGB (3) and RAW Density (1). 
                     Shape: (..., 4)
        """
        h = x
        
        # Pass through the spatial network
        for i, layer in enumerate(self.pts_linears):
            # Concatenate the original input BEFORE applying the skip layer
            if i == self.skip_layer:
                h = torch.cat([x, h], dim=-1)
                
            h = layer(h)
            h = F.relu(h)
                
        # Predict Density (sigma). kept RAW for the renderer to process
        sigma = self.density_layer(h)
        
        # Predict RGB color
        h_views = torch.cat([h, d], dim=-1)
        h_views = self.views_linear(h_views)
        h_views = F.relu(h_views)
        
        rgb = self.rgb_layer(h_views)
        rgb = torch.sigmoid(rgb)
        
        # Concatenate RGB and raw Density into a single output tensor
        return torch.cat([rgb, sigma], dim=-1)