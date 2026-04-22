"""
Image quality metrics for NeRF evaluation: PSNR and SSIM.
Both are standard benchmarks in the novel view synthesis literature.

PSNR target (NeRF paper, Blender scenes): 31–33 dB
SSIM target: 0.95+
"""
import torch
import torch.nn.functional as F
import math


def psnr(pred: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    """
    Peak Signal-to-Noise Ratio in dB.
    Higher is better. Infinite when pred == target.
    Args:
        pred, target: (H, W, 3) or (N, 3) tensors in [0, max_val]
    """
    mse = F.mse_loss(pred, target).item()
    if mse == 0:
        return float("inf")
    return 20.0 * math.log10(max_val) - 10.0 * math.log10(mse)


def ssim(
    pred:   torch.Tensor,   # (1, 3, H, W)
    target: torch.Tensor,   # (1, 3, H, W)
    window_size: int = 11,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> float:
    """
    Structural Similarity Index (Wang et al., 2004).
    Range: [-1, 1], higher is better (1 = identical).
    """
    assert pred.dim() == 4, "Input must be (1, 3, H, W)"

    # Gaussian window
    kernel = _gaussian_kernel(window_size, 1.5).to(pred.device)
    kernel = kernel.unsqueeze(0).unsqueeze(0)   # (1, 1, k, k)
    kernel = kernel.expand(pred.shape[1], 1, window_size, window_size)

    pad = window_size // 2

    def local_stats(x):
        mu    = F.conv2d(x, kernel, padding=pad, groups=x.shape[1])
        mu_sq = mu ** 2
        sigma_sq = F.conv2d(x ** 2, kernel, padding=pad, groups=x.shape[1]) - mu_sq
        return mu, sigma_sq

    mu_p, sigma_p = local_stats(pred)
    mu_t, sigma_t = local_stats(target)
    sigma_pt = (F.conv2d(pred * target, kernel, padding=pad, groups=pred.shape[1])
                - mu_p * mu_t)

    num   = (2 * mu_p * mu_t + C1) * (2 * sigma_pt + C2)
    denom = (mu_p ** 2 + mu_t ** 2 + C1) * (sigma_p + sigma_t + C2)
    return (num / denom).mean().item()


def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    x     = torch.arange(size, dtype=torch.float32) - size // 2
    gauss = torch.exp(-x ** 2 / (2 * sigma ** 2))
    kernel1d = gauss / gauss.sum()
    return kernel1d.outer(kernel1d)


def lpips_placeholder() -> str:
    """LPIPS requires a separate library (pip install lpips). Reminder message."""
    return "Install 'lpips' and call lpips.LPIPS(net='vgg')(pred, target) for perceptual loss."
