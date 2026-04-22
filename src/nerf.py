"""
NeRF MLP — the neural radiance field model.

Maps (encoded position, encoded direction) → (RGB color, volume density σ).

Architecture follows Mildenhall et al. (ECCV 2020):
  • 8 fully-connected ReLU layers, 256 units each
  • Skip connection: encoded position concatenated again at layer 4
  • Density σ predicted from position only (view-independent)
  • Color c predicted from (position features + viewing direction)
  • Two-network hierarchy: coarse NeRF (N_c=64) + fine NeRF (N_f=128)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .encoding import PositionalEncoding


class NeRFMLP(nn.Module):
    """
    Single NeRF MLP.

    Args:
        pos_enc:    PositionalEncoding for xyz positions
        dir_enc:    PositionalEncoding for viewing directions
        hidden_dim: width of hidden layers (256 in paper)
        n_layers:   depth of main trunk (8 in paper)
        skip_layer: index of layer where position is concatenated (4 in paper)
    """

    def __init__(
        self,
        pos_enc:    PositionalEncoding,
        dir_enc:    PositionalEncoding,
        hidden_dim: int = 256,
        n_layers:   int = 8,
        skip_layer: int = 4,
    ):
        super().__init__()
        self.pos_enc    = pos_enc
        self.dir_enc    = dir_enc
        self.skip_layer = skip_layer

        d_pos = pos_enc.d_output
        d_dir = dir_enc.d_output

        # Main trunk: processes position encoding, with skip at layer skip_layer
        self.pts_layers = nn.ModuleList()
        in_dim = d_pos
        for i in range(n_layers):
            if i == skip_layer:
                in_dim += d_pos   # re-inject position features
            self.pts_layers.append(nn.Linear(in_dim, hidden_dim))
            in_dim = hidden_dim

        # Density head: σ ≥ 0 (activated with softplus for smoothness)
        self.sigma_head = nn.Linear(hidden_dim, 1)

        # Feature → direction-conditioned color
        self.feature_proj = nn.Linear(hidden_dim, hidden_dim)
        self.color_layers = nn.Sequential(
            nn.Linear(hidden_dim + d_dir, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 3),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        positions:  torch.Tensor,  # (..., 3)
        directions: torch.Tensor,  # (..., 3) unit viewing direction
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            rgb:   (..., 3)  RGB color ∈ [0,1]
            sigma: (..., 1)  volume density ≥ 0
        """
        pos_enc = self.pos_enc(positions)   # (..., d_pos)
        dir_enc = self.dir_enc(directions)  # (..., d_dir)

        x = pos_enc
        for i, layer in enumerate(self.pts_layers):
            if i == self.skip_layer:
                x = torch.cat([x, pos_enc], dim=-1)
            x = F.relu(layer(x), inplace=True)

        # Density (view-independent)
        sigma = F.softplus(self.sigma_head(x) - 1)  # shift for sparser init

        # Color (view-dependent)
        feat  = self.feature_proj(x)
        feat  = torch.cat([feat, dir_enc], dim=-1)
        rgb   = torch.sigmoid(self.color_layers(feat))

        return rgb, sigma


class HierarchicalNeRF(nn.Module):
    """
    Two-level hierarchical NeRF: coarse + fine networks.
    Coarse samples uniformly, fine importance-samples based on coarse weights.
    Both share the same MLP architecture but are trained jointly.
    """

    def __init__(
        self,
        pos_levels:  int = 10,
        dir_levels:  int = 4,
        hidden_dim:  int = 256,
        n_layers:    int = 8,
    ):
        super().__init__()
        pos_enc = PositionalEncoding(3, pos_levels)
        dir_enc = PositionalEncoding(3, dir_levels)

        self.coarse = NeRFMLP(pos_enc, dir_enc, hidden_dim, n_layers)

        # Fine network: separate parameters
        pos_enc_f = PositionalEncoding(3, pos_levels)
        dir_enc_f = PositionalEncoding(3, dir_levels)
        self.fine   = NeRFMLP(pos_enc_f, dir_enc_f, hidden_dim, n_layers)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_coarse(self, pts, dirs):
        return self.coarse(pts, dirs)

    def forward_fine(self, pts, dirs):
        return self.fine(pts, dirs)
