"""
Positional Encoding for Neural Radiance Fields.

Maps low-dimensional inputs (3D position, 2D direction) to high-frequency
feature vectors, enabling the MLP to represent fine spatial detail.

Reference: NeRF (Mildenhall et al., ECCV 2020) — Eq. 4
    γ(p) = (sin(2^0 π p), cos(2^0 π p), ..., sin(2^{L-1} π p), cos(2^{L-1} π p))

For position  x ∈ ℝ³:  L=10 → output dim = 3 + 3·2·10 = 63
For direction d ∈ ℝ³:  L=4  → output dim = 3 + 3·2·4  = 27
"""
import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    """
    Fourier feature positional encoding.

    Args:
        d_input:   input dimensionality (3 for xyz, 3 for direction)
        n_freqs:   number of frequency octaves L
        log_space: if True, sample frequencies as 2^i (NeRF default)
        include_input: prepend raw input to encoded output
    """

    def __init__(
        self,
        d_input:       int,
        n_freqs:       int,
        log_space:     bool = True,
        include_input: bool = True,
    ):
        super().__init__()
        self.d_input       = d_input
        self.n_freqs       = n_freqs
        self.include_input = include_input

        if log_space:
            freqs = 2.0 ** torch.linspace(0, n_freqs - 1, n_freqs)
        else:
            freqs = torch.linspace(1, 2 ** (n_freqs - 1), n_freqs)
        self.register_buffer("freqs", freqs)

        self.d_output = d_input * (1 + 2 * n_freqs) if include_input else d_input * 2 * n_freqs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., d_input)
        Returns:
            encoded: (..., d_output)
        """
        parts = [x] if self.include_input else []
        for freq in self.freqs:
            parts.append(torch.sin(freq * math.pi * x))
            parts.append(torch.cos(freq * math.pi * x))
        return torch.cat(parts, dim=-1)


class IntegratedPositionalEncoding(nn.Module):
    """
    Integrated Positional Encoding (IPE) — Mip-NeRF (Barron et al., ICCV 2021).

    Instead of encoding a single point, encodes the expected Fourier features
    over a 3D Gaussian cone frustum, suppressing aliasing artifacts at coarse
    sampling scales.

    Args:
        n_freqs: number of frequency octaves
    """

    def __init__(self, n_freqs: int = 16):
        super().__init__()
        self.n_freqs = n_freqs
        freqs = 2.0 ** torch.arange(n_freqs).float()
        self.register_buffer("freqs", freqs)
        self.d_output = 3 * 2 * n_freqs

    def forward(
        self,
        means:       torch.Tensor,  # (..., 3)  cone centre
        covs_diag:   torch.Tensor,  # (..., 3)  diagonal of covariance
    ) -> torch.Tensor:
        """
        Returns expected sin/cos features: E[sin(ω x)] = sin(ω μ) exp(-ω²σ²/2)
        """
        parts = []
        for freq in self.freqs:
            # Expected feature under isotropic Gaussian: attenuate by exp(-ω²σ²/2)
            w2_sigma2 = (freq * math.pi) ** 2 * covs_diag  # (..., 3)
            decay     = torch.exp(-0.5 * w2_sigma2)
            parts.append(decay * torch.sin(freq * math.pi * means))
            parts.append(decay * torch.cos(freq * math.pi * means))
        return torch.cat(parts, dim=-1)
