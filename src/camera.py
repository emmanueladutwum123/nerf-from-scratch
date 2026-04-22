"""
Camera ray generation and pose utilities for NeRF.

Supports:
  • Blender synthetic scenes  (colmap / synthetic dataset poses)
  • LLFF real forward-facing  (NDC normalization)
  • Spiral / spherical render paths for novel view synthesis
"""
import torch
import numpy as np


# ---------------------------------------------------------------------------
# Ray generation
# ---------------------------------------------------------------------------

def get_rays(
    H: int, W: int,
    focal: float,
    c2w: torch.Tensor,           # (3, 4) or (4, 4) camera-to-world pose
    cx: float = None, cy: float = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate a ray for every pixel in an H×W image.

    Returns:
        ray_o: (H, W, 3)  ray origins in world space
        ray_d: (H, W, 3)  unit ray directions in world space
    """
    if cx is None: cx = W / 2.0
    if cy is None: cy = H / 2.0

    device = c2w.device
    i, j = torch.meshgrid(
        torch.arange(W, dtype=torch.float32, device=device),
        torch.arange(H, dtype=torch.float32, device=device),
        indexing="xy",
    )
    # Camera-space direction (OpenCV convention: z-forward, y-down, x-right)
    dirs = torch.stack([
        (i - cx) / focal,
        -(j - cy) / focal,    # flip y (image y-down → camera y-up)
        -torch.ones_like(i),  # looking down -z in camera space (Blender/NeRF convention)
    ], dim=-1)  # (H, W, 3)

    # Rotate directions to world space
    ray_d = (dirs.unsqueeze(-2) @ c2w[:3, :3].T).squeeze(-2)   # (H, W, 3)
    # All rays share the camera centre as origin
    ray_o = c2w[:3, 3].expand_as(ray_d)                         # (H, W, 3)
    return ray_o, ray_d


def get_rays_np(H, W, focal, c2w, cx=None, cy=None):
    """NumPy version for dataset preprocessing."""
    if cx is None: cx = W / 2.0
    if cy is None: cy = H / 2.0
    i, j = np.meshgrid(np.arange(W, dtype=np.float32),
                        np.arange(H, dtype=np.float32), indexing="xy")
    dirs = np.stack([(i - cx) / focal, -(j - cy) / focal, -np.ones_like(i)], -1)
    ray_d = np.einsum("hwc,kc->hwk", dirs, c2w[:3, :3])
    ray_o = np.broadcast_to(c2w[:3, 3], ray_d.shape)
    return ray_o, ray_d


# ---------------------------------------------------------------------------
# NDC (Normalized Device Coordinates) for forward-facing LLFF scenes
# ---------------------------------------------------------------------------

def ndc_rays(
    H: int, W: int, focal: float,
    near: float,
    ray_o: torch.Tensor,   # (*, 3)
    ray_d: torch.Tensor,   # (*, 3)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Shift ray origins to near plane, then project to NDC.
    NDC makes the sampling uniform in disparity (closer samples are denser).
    Reference: NeRF supplemental material, Eq. 25–30.
    """
    # Shift to near plane
    t    = -(near + ray_o[..., 2]) / ray_d[..., 2]
    o0   = ray_o + t.unsqueeze(-1) * ray_d

    # NDC projection
    o0x  = -(2 * focal / W) * o0[..., 0] / o0[..., 2]
    o0y  = -(2 * focal / H) * o0[..., 1] / o0[..., 2]
    o0z  =  1.0 + 2.0 * near / o0[..., 2]

    dx   = -(2 * focal / W) * (ray_d[..., 0] / ray_d[..., 2] - o0[..., 0] / o0[..., 2])
    dy   = -(2 * focal / H) * (ray_d[..., 1] / ray_d[..., 2] - o0[..., 1] / o0[..., 2])
    dz   = -2.0 * near / o0[..., 2]

    ray_o_ndc = torch.stack([o0x, o0y, o0z], dim=-1)
    ray_d_ndc = torch.stack([dx,  dy,  dz],  dim=-1)
    return ray_o_ndc, ray_d_ndc


# ---------------------------------------------------------------------------
# Pose generation for novel view synthesis
# ---------------------------------------------------------------------------

def generate_spiral_path(
    poses:      np.ndarray,   # (N, 4, 4) training poses
    n_frames:   int = 120,
    n_rots:     int = 2,
    z_rate:     float = 0.5,
    rads_scale: float = 1.0,
) -> np.ndarray:
    """
    Generate a smooth spiral camera path around the training camera distribution.
    Used to create 360° novel view synthesis videos.
    """
    c2w   = _poses_avg(poses)
    up    = poses[:, :3, 1].mean(0)
    rads  = np.percentile(np.abs(poses[:, :3, 3]), 90, axis=0) * rads_scale
    focal = np.mean(np.linalg.norm(poses[:, :3, 3], axis=-1))

    path = []
    for theta in np.linspace(0, 2 * np.pi * n_rots, n_frames):
        c_offset = np.array([
            np.cos(theta) * rads[0],
            -np.sin(theta) * rads[1],
            -np.sin(theta * z_rate) * rads[2],
        ])
        c    = c2w[:3, 3] + c2w[:3, :3] @ c_offset
        z    = _normalize(c2w[:3, 3] + c2w[:3, 2] * focal - c)
        path.append(_viewmatrix(z, up, c))
    return np.stack(path)


def _normalize(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _viewmatrix(z, up, pos):
    vec2 = _normalize(z)
    vec0 = _normalize(np.cross(up, vec2))
    vec1 = _normalize(np.cross(vec2, vec0))
    m = np.stack([vec0, vec1, vec2, pos], axis=1)
    return np.concatenate([m, np.array([[0, 0, 0, 1]])], axis=0)


def _poses_avg(poses: np.ndarray) -> np.ndarray:
    center = poses[:, :3, 3].mean(0)
    vec2   = _normalize(poses[:, :3, 2].sum(0))
    up     = poses[:, :3, 1].sum(0)
    return _viewmatrix(vec2, up, center)
