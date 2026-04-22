"""
Volume rendering for Neural Radiance Fields.

Implements the rendering equation (Mildenhall et al., ECCV 2020 — Eq. 3):
    C(r) = ∫ T(t) · σ(r(t)) · c(r(t), d) dt
    T(t) = exp(- ∫₀ᵗ σ(r(s)) ds)   (accumulated transmittance)

Numerically via quadrature:
    C(r) ≈ Σᵢ Tᵢ · (1 − exp(−σᵢ δᵢ)) · cᵢ
    Tᵢ   = exp(−Σⱼ<ᵢ σⱼ δⱼ)

Hierarchical sampling:
  1. Coarse network: N_c = 64 stratified uniform samples
  2. Fine network:   N_f = 128 importance samples guided by coarse density weights
"""
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Ray sampling helpers
# ---------------------------------------------------------------------------

def stratified_sample(
    near:    float,
    far:     float,
    N_c:     int,
    ray_o:   torch.Tensor,   # (*, 3)
    ray_d:   torch.Tensor,   # (*, 3)
    perturb: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Uniform stratified sampling along each ray.

    Returns:
        pts:    (*, N_c, 3) 3D sample positions
        dirs:   (*, N_c, 3) repeated ray directions (for MLP input)
        t_vals: (*, N_c)    depth values
    """
    *prefix, _ = ray_o.shape
    device = ray_o.device

    # N_c evenly-spaced bins in [near, far]
    t_vals = torch.linspace(near, far, N_c, device=device)
    t_vals = t_vals.expand(*prefix, N_c)

    if perturb:
        # Jitter within each bin
        mid    = (t_vals[..., :-1] + t_vals[..., 1:]) / 2
        upper  = torch.cat([mid, t_vals[..., -1:]], dim=-1)
        lower  = torch.cat([t_vals[..., :1], mid],  dim=-1)
        t_vals = lower + (upper - lower) * torch.rand_like(t_vals)

    pts  = ray_o.unsqueeze(-2) + ray_d.unsqueeze(-2) * t_vals.unsqueeze(-1)
    dirs = ray_d.unsqueeze(-2).expand_as(pts)
    return pts, dirs, t_vals


def importance_sample(
    t_vals_c:  torch.Tensor,   # (*, N_c) coarse t values
    weights_c: torch.Tensor,   # (*, N_c) coarse density weights
    N_f:       int,
    perturb:   bool = True,
) -> torch.Tensor:
    """
    Sample N_f new t values guided by the coarse PDF (inverse CDF sampling).

    Returns:
        t_vals_f: (*, N_f) importance-sampled depths
    """
    *prefix, N_c = t_vals_c.shape
    device = t_vals_c.device

    # Build PDF from coarse weights (add ε for numerical stability)
    weights = weights_c + 1e-5
    pdf     = weights / weights.sum(dim=-1, keepdim=True)
    cdf     = torch.cumsum(pdf, dim=-1)
    cdf     = torch.cat([torch.zeros(*prefix, 1, device=device), cdf], dim=-1)

    # Uniform samples → invert CDF
    u = torch.rand(*prefix, N_f, device=device)
    if not perturb:
        u = torch.linspace(0, 1, N_f, device=device).expand(*prefix, N_f)
    u = u.contiguous()

    # Searchsorted
    inds   = torch.searchsorted(cdf, u, right=True)
    below  = torch.clamp(inds - 1, 0, N_c - 1)
    above  = torch.clamp(inds,     0, N_c - 1)
    inds_g = torch.stack([below, above], dim=-1)   # (*, N_f, 2)

    cdf_g   = torch.gather(cdf.unsqueeze(-2).expand(*prefix, N_f, N_c + 1),
                            -1, inds_g)
    t_vals_g = torch.gather(t_vals_c.unsqueeze(-2).expand(*prefix, N_f, N_c),
                             -1, torch.clamp(inds_g, 0, N_c - 1))

    denom = cdf_g[..., 1] - cdf_g[..., 0]
    denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
    t      = (u - cdf_g[..., 0]) / denom
    t_vals_f = t_vals_g[..., 0] + t * (t_vals_g[..., 1] - t_vals_g[..., 0])

    return t_vals_f


# ---------------------------------------------------------------------------
# Volume rendering
# ---------------------------------------------------------------------------

def volume_render(
    rgb:    torch.Tensor,   # (*, N, 3)   per-sample RGB
    sigma:  torch.Tensor,   # (*, N, 1)   per-sample density
    t_vals: torch.Tensor,   # (*, N)      depth values
    ray_d:  torch.Tensor,   # (*, 3)      ray directions (for delta scaling)
    white_bg: bool = False,
) -> dict[str, torch.Tensor]:
    """
    Compose samples along each ray into a final pixel color.

    Returns:
        dict with:
          rgb_map:    (*, 3)   rendered color
          depth_map:  (*)      expected depth
          acc_map:    (*)      accumulated opacity ∈ [0,1]
          weights:    (*, N)   per-sample contribution weight
    """
    sigma = sigma.squeeze(-1)   # (*, N)

    # Compute δ (distance between adjacent samples)
    dists    = t_vals[..., 1:] - t_vals[..., :-1]          # (*, N-1)
    inf_pad  = torch.full((*t_vals.shape[:-1], 1), 1e10, device=t_vals.device)
    dists    = torch.cat([dists, inf_pad], dim=-1)           # (*, N)

    # Scale by ray direction norm (convert from parameter-space to world-space)
    dists = dists * ray_d.norm(dim=-1, keepdim=True)         # (*, N)

    # Alpha = 1 − exp(−σ δ)
    alpha = 1.0 - torch.exp(-sigma * dists)

    # Transmittance T_i = Π_{j<i} (1 − α_j)
    T_i   = torch.cumprod(
        torch.cat([torch.ones(*alpha.shape[:-1], 1, device=alpha.device),
                   1.0 - alpha + 1e-10], dim=-1),
        dim=-1)[..., :-1]

    weights = T_i * alpha                                     # (*, N)

    rgb_map   = (weights.unsqueeze(-1) * rgb).sum(dim=-2)     # (*, 3)
    depth_map = (weights * t_vals).sum(dim=-1)                # (*)
    acc_map   = weights.sum(dim=-1)                           # (*)

    if white_bg:
        rgb_map = rgb_map + (1.0 - acc_map.unsqueeze(-1))

    return {
        "rgb_map":   rgb_map,
        "depth_map": depth_map,
        "acc_map":   acc_map,
        "weights":   weights,
    }


# ---------------------------------------------------------------------------
# Full hierarchical render pass
# ---------------------------------------------------------------------------

def render_rays(
    model,           # HierarchicalNeRF
    ray_o:    torch.Tensor,  # (N_rays, 3)
    ray_d:    torch.Tensor,  # (N_rays, 3)
    near:     float = 2.0,
    far:      float = 6.0,
    N_c:      int   = 64,
    N_f:      int   = 128,
    perturb:  bool  = True,
    white_bg: bool  = False,
    chunk:    int   = 1024,  # process in chunks to avoid OOM
) -> dict[str, torch.Tensor]:
    """
    Full hierarchical NeRF render for a batch of rays.

    1. Coarse pass: stratified uniform sampling → volume render
    2. Fine pass:   importance sampling from coarse PDF + coarse pts → volume render

    Returns merged fine output dict plus 'rgb_coarse' for auxiliary loss.
    """
    N_rays = ray_o.shape[0]
    device = ray_o.device

    # ------- coarse pass -------
    pts_c, dirs_c, t_c = stratified_sample(near, far, N_c, ray_o, ray_d, perturb)
    # Evaluate in chunks
    rgb_c_all, sigma_c_all = [], []
    pts_flat   = pts_c.reshape(-1, 3)
    dirs_flat  = dirs_c.reshape(-1, 3)
    for i in range(0, pts_flat.shape[0], chunk):
        r, s = model.forward_coarse(pts_flat[i:i+chunk], dirs_flat[i:i+chunk])
        rgb_c_all.append(r); sigma_c_all.append(s)
    rgb_c   = torch.cat(rgb_c_all).reshape(N_rays, N_c, 3)
    sigma_c = torch.cat(sigma_c_all).reshape(N_rays, N_c, 1)

    render_c = volume_render(rgb_c, sigma_c, t_c, ray_d, white_bg)

    # ------- fine pass -------
    with torch.no_grad():
        t_f = importance_sample(t_c, render_c["weights"].detach(), N_f, perturb)
    # Merge coarse + fine samples and sort by depth
    t_all, _    = torch.sort(torch.cat([t_c, t_f], dim=-1), dim=-1)
    pts_f       = ray_o.unsqueeze(1) + ray_d.unsqueeze(1) * t_all.unsqueeze(-1)
    dirs_f      = ray_d.unsqueeze(1).expand_as(pts_f)

    rgb_f_all, sigma_f_all = [], []
    pts_flat2  = pts_f.reshape(-1, 3)
    dirs_flat2 = dirs_f.reshape(-1, 3)
    for i in range(0, pts_flat2.shape[0], chunk):
        r, s = model.forward_fine(pts_flat2[i:i+chunk], dirs_flat2[i:i+chunk])
        rgb_f_all.append(r); sigma_f_all.append(s)
    rgb_f   = torch.cat(rgb_f_all).reshape(N_rays, N_c + N_f, 3)
    sigma_f = torch.cat(sigma_f_all).reshape(N_rays, N_c + N_f, 1)

    render_f = volume_render(rgb_f, sigma_f, t_all, ray_d, white_bg)
    render_f["rgb_coarse"] = render_c["rgb_map"]

    return render_f
