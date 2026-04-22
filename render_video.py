"""
Render a 360° novel view synthesis video from a trained NeRF.

Generates a smooth spiral camera path around the scene, renders each frame,
and saves as an MP4 video.

Usage:
    python render_video.py --checkpoint checkpoints/nerf_lego_best.pt \
                           --data data/nerf_synthetic/lego --dataset blender \
                           --out lego_360.mp4 --frames 120
"""
import argparse, os
import numpy as np
import torch
import imageio
from src import HierarchicalNeRF, render_rays, get_rays
from src.camera import generate_spiral_path
from src.dataset import BlenderDataset


@torch.no_grad()
def render_image(model, H, W, focal, c2w, near, far, N_c, N_f, white_bg, device, chunk=4096):
    ray_o, ray_d = get_rays(H, W, focal, c2w.to(device))
    ray_o = ray_o.reshape(-1, 3)
    ray_d = ray_d.reshape(-1, 3)

    rgb_chunks = []
    for i in range(0, len(ray_o), chunk):
        rendered = render_rays(
            model, ray_o[i:i+chunk], ray_d[i:i+chunk],
            near=near, far=far, N_c=N_c, N_f=N_f,
            perturb=False, white_bg=white_bg, chunk=65536,
        )
        rgb_chunks.append(rendered["rgb_map"])
    rgb = torch.cat(rgb_chunks).reshape(H, W, 3)
    return (rgb.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data",       required=True)
    parser.add_argument("--dataset",    default="blender", choices=["blender", "llff"])
    parser.add_argument("--out",        default="nerf_video.mp4")
    parser.add_argument("--frames",     type=int, default=120)
    parser.add_argument("--fps",        type=int, default=24)
    parser.add_argument("--img_wh",     type=int, nargs=2, default=[400, 400])
    parser.add_argument("--N_c",        type=int, default=64)
    parser.add_argument("--N_f",        type=int, default=128)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt   = torch.load(args.checkpoint, map_location=device)
    model  = HierarchicalNeRF().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Model loaded (val PSNR: {ckpt.get('val_psnr', 'N/A'):.2f} dB)")

    import json
    H, W = args.img_wh[1], args.img_wh[0]
    if args.dataset == "blender":
        with open(os.path.join(args.data, "transforms_train.json")) as f:
            meta = json.load(f)
        focal    = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        poses_np = np.array([frame["transform_matrix"] for frame in meta["frames"]], dtype=np.float32)
        near, far = 2.0, 6.0
        white_bg  = True
    else:
        raise NotImplementedError("LLFF video rendering: load poses_bounds.npy")

    path = generate_spiral_path(poses_np, n_frames=args.frames)

    print(f"Rendering {args.frames} frames at {W}×{H}...")
    frames = []
    for i, c2w in enumerate(path):
        c2w_t = torch.from_numpy(c2w[:3, :4]).float()
        img   = render_image(model, H, W, focal, c2w_t, near, far,
                              args.N_c, args.N_f, white_bg, device)
        frames.append(img)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{args.frames}")

    imageio.mimwrite(args.out, frames, fps=args.fps, quality=9)
    print(f"Video saved: {args.out}")


if __name__ == "__main__":
    main()
