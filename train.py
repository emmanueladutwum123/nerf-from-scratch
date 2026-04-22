"""
NeRF training script — learns a scene's radiance field from posed images.

Usage:
    # Blender synthetic scene (e.g. lego)
    python train.py --scene lego --data data/nerf_synthetic/lego --dataset blender

    # LLFF real scene
    python train.py --scene fern --data data/nerf_llff_data/fern --dataset llff

Training details:
  • Adam optimizer, lr=5e-4 with exponential decay to 5e-5
  • 200,000 iterations, 4096 rays per batch
  • Hierarchical sampling: N_c=64 coarse + N_f=128 fine per ray
  • Loss: MSE on coarse + fine rendered colour vs ground truth pixel
  • Logs PSNR every 1000 steps; saves checkpoint every 10K steps
  • Mixed precision on CUDA
"""
import os, argparse, time, math
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

from src import HierarchicalNeRF, render_rays, psnr
from src.dataset import BlenderDataset, LLFFDataset


def get_dataset(args):
    if args.dataset == "blender":
        train_ds = BlenderDataset(args.data, "train", img_wh=args.img_wh, n_rays=args.n_rays)
        val_ds   = BlenderDataset(args.data, "val",   img_wh=args.img_wh, n_rays=-1)
        near, far = 2.0, 6.0
        white_bg  = True
    else:
        train_ds = LLFFDataset(args.data, "train", n_rays=args.n_rays)
        val_ds   = LLFFDataset(args.data, "val",   n_rays=-1)
        near, far = train_ds.near, train_ds.far
        white_bg  = False
    return train_ds, val_ds, near, far, white_bg


def cosine_decay_lr(step, max_steps, lr_init, lr_final):
    """Exponential decay (matches original NeRF paper schedule)."""
    t = step / max_steps
    log_lerp = math.log(lr_init) * (1 - t) + math.log(lr_final) * t
    return math.exp(log_lerp)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     required=True,   help="Dataset root path")
    parser.add_argument("--dataset",  default="blender", choices=["blender", "llff"])
    parser.add_argument("--scene",    default="lego")
    parser.add_argument("--out",      default="checkpoints")
    parser.add_argument("--iters",    type=int,   default=200_000)
    parser.add_argument("--n_rays",   type=int,   default=4096)
    parser.add_argument("--img_wh",   type=int,   nargs=2, default=[400, 400])
    parser.add_argument("--N_c",      type=int,   default=64,  help="Coarse samples")
    parser.add_argument("--N_f",      type=int,   default=128, help="Fine samples")
    parser.add_argument("--lr",       type=float, default=5e-4)
    parser.add_argument("--lr_final", type=float, default=5e-5)
    parser.add_argument("--pos_L",    type=int,   default=10)
    parser.add_argument("--dir_L",    type=int,   default=4)
    parser.add_argument("--chunk",    type=int,   default=32768)
    parser.add_argument("--log_every",type=int,   default=1000)
    parser.add_argument("--save_every",type=int,  default=10000)
    args = parser.parse_args()
    args.img_wh = tuple(args.img_wh)

    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds, val_ds, near, far, white_bg = get_dataset(args)
    print(f"Train rays: {len(train_ds.all_rays):,} | Val images: {len(val_ds)}")

    model  = HierarchicalNeRF(pos_levels=args.pos_L, dir_levels=args.dir_L).to(device)
    print(f"NeRF params: {model.num_params()/1e6:.2f}M")

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    scaler    = GradScaler(enabled=device.type == "cuda")
    os.makedirs(args.out, exist_ok=True)

    # Shuffle all rays once
    idx   = torch.randperm(len(train_ds.all_rays))
    rays  = torch.from_numpy(train_ds.all_rays[idx.numpy()])
    rgbs  = torch.from_numpy(train_ds.all_rgb[idx.numpy()])
    ptr   = 0

    best_psnr = 0.0
    t0 = time.time()

    for step in range(1, args.iters + 1):
        lr = cosine_decay_lr(step, args.iters, args.lr, args.lr_final)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        # Sample a batch of rays
        if ptr + args.n_rays > len(rays):
            perm = torch.randperm(len(rays))
            rays = rays[perm]; rgbs = rgbs[perm]
            ptr  = 0
        batch_rays = rays[ptr: ptr + args.n_rays].to(device)
        batch_rgb  = rgbs[ptr: ptr + args.n_rays].to(device)
        ptr += args.n_rays

        ray_o = batch_rays[:, :3]
        ray_d = batch_rays[:, 3:]

        model.train()
        with autocast(enabled=device.type == "cuda"):
            rendered = render_rays(
                model, ray_o, ray_d,
                near=near, far=far,
                N_c=args.N_c, N_f=args.N_f,
                perturb=True, white_bg=white_bg,
                chunk=args.chunk,
            )
            loss = (F.mse_loss(rendered["rgb_map"],   batch_rgb)
                  + F.mse_loss(rendered["rgb_coarse"], batch_rgb) * 0.5)

        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if step % args.log_every == 0:
            p = psnr(rendered["rgb_map"].detach(), batch_rgb)
            elapsed = time.time() - t0
            print(f"[{step:7d}/{args.iters}] loss={loss.item():.4f} "
                  f"PSNR={p:.2f} dB  lr={lr:.2e}  {elapsed:.0f}s")

        if step % args.save_every == 0:
            # Quick val PSNR on first val image
            model.eval()
            with torch.no_grad():
                val_item = val_ds[0]
                ray_o_v  = val_item["ray_o"].to(device)
                ray_d_v  = val_item["ray_d"].to(device)
                rgb_v    = val_item["rgb"].to(device)

                rendered_v = render_rays(
                    model, ray_o_v, ray_d_v,
                    near=near, far=far,
                    N_c=args.N_c, N_f=args.N_f,
                    perturb=False, white_bg=white_bg,
                    chunk=args.chunk,
                )
            val_p = psnr(rendered_v["rgb_map"], rgb_v)
            print(f"  → Val PSNR: {val_p:.2f} dB")

            ckpt_path = f"{args.out}/nerf_{args.scene}_{step:07d}.pt"
            torch.save({
                "step": step,
                "model": model.state_dict(),
                "val_psnr": val_p,
            }, ckpt_path)
            if val_p > best_psnr:
                best_psnr = val_p
                torch.save({"step": step, "model": model.state_dict(), "val_psnr": val_p},
                           f"{args.out}/nerf_{args.scene}_best.pt")
            model.train()

    print(f"\nTraining complete. Best val PSNR: {best_psnr:.2f} dB")


if __name__ == "__main__":
    main()
