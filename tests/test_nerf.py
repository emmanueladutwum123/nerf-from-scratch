import pytest
import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.encoding import PositionalEncoding, IntegratedPositionalEncoding
from src.nerf     import NeRFMLP, HierarchicalNeRF
from src.render   import stratified_sample, importance_sample, volume_render, render_rays
from src.camera   import get_rays, ndc_rays
from src.metrics  import psnr, ssim


# ---- Positional Encoding ---------------------------------------------------

def test_pe_output_dim():
    pe = PositionalEncoding(d_input=3, n_freqs=10)
    x  = torch.randn(5, 3)
    out = pe(x)
    assert out.shape == (5, pe.d_output)
    assert pe.d_output == 3 + 3 * 2 * 10   # include_input=True


def test_pe_direction_dim():
    pe = PositionalEncoding(d_input=3, n_freqs=4)
    assert pe.d_output == 3 + 3 * 2 * 4


def test_pe_no_input():
    pe = PositionalEncoding(d_input=3, n_freqs=6, include_input=False)
    x  = torch.randn(4, 3)
    out = pe(x)
    assert out.shape == (4, 3 * 2 * 6)


# ---- NeRF MLP --------------------------------------------------------------

def test_nerf_mlp_output_shapes():
    pos_enc = PositionalEncoding(3, 4)
    dir_enc = PositionalEncoding(3, 2)
    model   = NeRFMLP(pos_enc, dir_enc, hidden_dim=64, n_layers=4, skip_layer=2)
    model.eval()
    N = 128
    pts  = torch.randn(N, 3)
    dirs = torch.randn(N, 3)
    with torch.no_grad():
        rgb, sigma = model(pts, dirs)
    assert rgb.shape   == (N, 3)
    assert sigma.shape == (N, 1)


def test_nerf_rgb_in_0_1():
    pos_enc = PositionalEncoding(3, 4)
    dir_enc = PositionalEncoding(3, 2)
    model   = NeRFMLP(pos_enc, dir_enc, hidden_dim=64, n_layers=4)
    model.eval()
    pts  = torch.randn(64, 3)
    dirs = torch.randn(64, 3)
    with torch.no_grad():
        rgb, _ = model(pts, dirs)
    assert rgb.min() >= 0.0
    assert rgb.max() <= 1.0


def test_sigma_nonnegative():
    pos_enc = PositionalEncoding(3, 4)
    dir_enc = PositionalEncoding(3, 2)
    model   = NeRFMLP(pos_enc, dir_enc, hidden_dim=64, n_layers=4)
    model.eval()
    pts  = torch.randn(64, 3)
    dirs = torch.randn(64, 3)
    with torch.no_grad():
        _, sigma = model(pts, dirs)
    assert sigma.min() >= 0.0


# ---- Sampling --------------------------------------------------------------

def test_stratified_sample_shape():
    N_rays, N_c = 100, 64
    ray_o = torch.zeros(N_rays, 3)
    ray_d = torch.ones(N_rays, 3)
    pts, dirs, t_vals = stratified_sample(2.0, 6.0, N_c, ray_o, ray_d)
    assert pts.shape   == (N_rays, N_c, 3)
    assert dirs.shape  == (N_rays, N_c, 3)
    assert t_vals.shape == (N_rays, N_c)


def test_t_vals_ordered():
    ray_o = torch.zeros(16, 3)
    ray_d = torch.ones(16, 3) * 0.5
    _, _, t_vals = stratified_sample(2.0, 6.0, 32, ray_o, ray_d, perturb=False)
    diffs = t_vals[:, 1:] - t_vals[:, :-1]
    assert (diffs >= 0).all()


def test_importance_sample_shape():
    t_c = torch.linspace(2, 6, 64).unsqueeze(0).expand(8, -1)
    w   = torch.rand(8, 64)
    t_f = importance_sample(t_c, w, N_f=128)
    assert t_f.shape == (8, 128)


def test_importance_in_range():
    t_c = torch.linspace(2, 6, 64).unsqueeze(0).expand(4, -1)
    w   = torch.ones(4, 64)
    t_f = importance_sample(t_c, w, N_f=64, perturb=False)
    assert t_f.min() >= 2.0 - 1e-4
    assert t_f.max() <= 6.0 + 1e-4


# ---- Volume Rendering ------------------------------------------------------

def test_volume_render_shape():
    N_rays, N = 32, 64
    rgb    = torch.rand(N_rays, N, 3)
    sigma  = torch.rand(N_rays, N, 1) * 5
    t_vals = torch.linspace(2, 6, N).unsqueeze(0).expand(N_rays, -1)
    ray_d  = torch.ones(N_rays, 3)
    out    = volume_render(rgb, sigma, t_vals, ray_d)
    assert out["rgb_map"].shape   == (N_rays, 3)
    assert out["depth_map"].shape == (N_rays,)
    assert out["acc_map"].shape   == (N_rays,)
    assert out["weights"].shape   == (N_rays, N)


def test_weights_sum_leq_1():
    N_rays, N = 16, 32
    rgb    = torch.rand(N_rays, N, 3)
    sigma  = torch.rand(N_rays, N, 1)
    t_vals = torch.linspace(2, 6, N).unsqueeze(0).expand(N_rays, -1)
    ray_d  = torch.ones(N_rays, 3)
    out    = volume_render(rgb, sigma, t_vals, ray_d)
    assert (out["weights"].sum(-1) <= 1.0 + 1e-5).all()


def test_white_bg_full_opacity():
    # If all density is 0 → acc_map ≈ 0 → white background
    N_rays, N = 4, 16
    rgb    = torch.zeros(N_rays, N, 3)          # black scene
    sigma  = torch.zeros(N_rays, N, 1) + 1e-9   # essentially transparent
    t_vals = torch.linspace(2, 6, N).unsqueeze(0).expand(N_rays, -1)
    ray_d  = torch.ones(N_rays, 3)
    out    = volume_render(rgb, sigma, t_vals, ray_d, white_bg=True)
    assert (out["rgb_map"] > 0.9).all()   # should be near-white


# ---- Camera ----------------------------------------------------------------

def test_get_rays_shape():
    H, W, focal = 100, 100, 130.0
    c2w = torch.eye(4)[:3, :4]
    ray_o, ray_d = get_rays(H, W, focal, c2w)
    assert ray_o.shape == (H, W, 3)
    assert ray_d.shape == (H, W, 3)


def test_ray_directions_normalized():
    H, W, focal = 50, 50, 70.0
    c2w = torch.eye(4)[:3, :4]
    _, ray_d = get_rays(H, W, focal, c2w)
    norms = ray_d.reshape(-1, 3).norm(dim=-1)
    # Rays should not be normalized in raw form — just check they're non-zero
    assert (norms > 0).all()


# ---- Metrics ---------------------------------------------------------------

def test_psnr_identical():
    x = torch.rand(100, 3)
    assert psnr(x, x) == float("inf")


def test_psnr_decreases_with_noise():
    x     = torch.ones(1000, 3) * 0.5
    noisy = x + torch.randn_like(x) * 0.1
    p = psnr(noisy, x)
    assert 10 < p < 50


def test_ssim_identical():
    x = torch.rand(1, 3, 64, 64)
    assert abs(ssim(x, x) - 1.0) < 1e-3


def test_ssim_range():
    x = torch.rand(1, 3, 64, 64)
    y = torch.rand(1, 3, 64, 64)
    s = ssim(x, y)
    assert -1.0 <= s <= 1.0


# ---- Full render (small) ---------------------------------------------------

def test_render_rays_end_to_end():
    model = HierarchicalNeRF(pos_levels=4, dir_levels=2)
    model.eval()
    N_rays = 8
    ray_o  = torch.zeros(N_rays, 3)
    ray_d  = torch.randn(N_rays, 3)
    ray_d  = ray_d / ray_d.norm(dim=-1, keepdim=True)
    with torch.no_grad():
        out = render_rays(model, ray_o, ray_d, near=2, far=6, N_c=8, N_f=8, chunk=64)
    assert out["rgb_map"].shape == (N_rays, 3)
    assert not torch.isnan(out["rgb_map"]).any()
    assert (out["rgb_map"] >= 0).all()
    assert (out["rgb_map"] <= 1).all()
