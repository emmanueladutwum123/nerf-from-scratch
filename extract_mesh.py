"""
Extract a 3D triangle mesh from a trained NeRF using Marching Cubes.

Marching Cubes (Lorensen & Cline, 1987) extracts an isosurface from a
3D density field at a given threshold σ_threshold.

Usage:
    python extract_mesh.py --checkpoint checkpoints/nerf_lego_best.pt \
                           --out mesh_lego.obj --resolution 256

Result: a .obj mesh viewable in MeshLab, Blender, or any 3D viewer.
"""
import argparse
import numpy as np
import torch
from src import HierarchicalNeRF

try:
    from skimage import measure as skimage_measure
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False


@torch.no_grad()
def query_density(model, pts: torch.Tensor, chunk: int = 65536) -> torch.Tensor:
    """Query only σ (density) from the fine NeRF — no color needed."""
    sigmas = []
    dirs   = torch.zeros_like(pts)   # direction doesn't affect density
    for i in range(0, len(pts), chunk):
        _, s = model.forward_fine(pts[i:i+chunk], dirs[i:i+chunk])
        sigmas.append(s.squeeze(-1))
    return torch.cat(sigmas)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint",  required=True)
    parser.add_argument("--out",         default="mesh.obj")
    parser.add_argument("--resolution",  type=int, default=256,
                        help="Grid resolution per axis")
    parser.add_argument("--bound",       type=float, default=1.5,
                        help="Scene bound [-bound, bound]^3")
    parser.add_argument("--threshold",   type=float, default=10.0,
                        help="Density isosurface threshold")
    parser.add_argument("--chunk",       type=int, default=65536)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt  = torch.load(args.checkpoint, map_location=device)
    model = HierarchicalNeRF().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint — val PSNR: {ckpt.get('val_psnr', 'N/A'):.2f} dB")

    # Build 3D query grid
    N = args.resolution
    b = args.bound
    lin = torch.linspace(-b, b, N, device=device)
    x, y, z = torch.meshgrid(lin, lin, lin, indexing="ij")  # (N,N,N) each
    pts = torch.stack([x, y, z], dim=-1).reshape(-1, 3)      # (N^3, 3)

    print(f"Querying {N}³ = {N**3:,} points...")
    sigma = query_density(model, pts, args.chunk)
    sigma = sigma.cpu().numpy().reshape(N, N, N)

    print(f"Density range: [{sigma.min():.2f}, {sigma.max():.2f}]")
    print(f"Running Marching Cubes at threshold σ={args.threshold}...")

    if not HAS_SKIMAGE:
        print("Install scikit-image: pip install scikit-image")
        return

    verts, faces, normals, _ = skimage_measure.marching_cubes(
        sigma, level=args.threshold, spacing=(2*b/N,)*3
    )
    verts -= b   # shift from [0, 2b] to [-b, b]

    print(f"Mesh: {len(verts):,} vertices, {len(faces):,} faces")

    if HAS_TRIMESH:
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, vertex_normals=normals)
        mesh.export(args.out)
        print(f"Saved: {args.out}")
    else:
        # Fallback: save as simple OBJ manually
        with open(args.out, "w") as f:
            f.write("# NeRF mesh — extracted by Marching Cubes\n")
            for v in verts:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for vn in normals:
                f.write(f"vn {vn[0]:.6f} {vn[1]:.6f} {vn[2]:.6f}\n")
            for face in faces:
                i0, i1, i2 = face + 1  # OBJ is 1-indexed
                f.write(f"f {i0}//{i0} {i1}//{i1} {i2}//{i2}\n")
        print(f"Saved OBJ: {args.out}")
        print("Install trimesh for better mesh export: pip install trimesh")


if __name__ == "__main__":
    main()
