"""
Dataset loaders for NeRF synthetic (Blender) and LLFF real scenes.

Blender synthetic dataset structure:
    scene/
      transforms_train.json   (camera poses + image paths)
      transforms_val.json
      transforms_test.json
      train/r_0.png, r_1.png, ...

LLFF dataset structure:
    scene/
      images/                 (downsampled images)
      poses_bounds.npy        (colmap poses + near/far bounds)
"""
import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF
from .camera import get_rays_np, ndc_rays


class BlenderDataset(Dataset):
    """
    NeRF-Blender synthetic dataset — 100 training views per scene.
    Scenes: chair, drums, ficus, hotdog, lego, materials, mic, ship.
    Download: https://drive.google.com/drive/folders/128yBriW1IG_3NJ5Rp7APSTZsJqdJdfc1
    """

    WHITE_BG = True

    def __init__(
        self,
        root:      str,
        split:     str = "train",
        img_wh:    tuple[int, int] = (400, 400),
        n_rays:    int = 4096,
    ):
        self.root   = root
        self.split  = split
        self.img_wh = img_wh
        self.n_rays = n_rays if split == "train" else -1

        with open(os.path.join(root, f"transforms_{split}.json")) as f:
            meta = json.load(f)

        W, H = img_wh
        focal = 0.5 * W / np.tan(0.5 * meta["camera_angle_x"])
        self.focal = focal
        self.H, self.W = H, W

        self.all_rays = []
        self.all_rgb  = []

        for frame in meta["frames"]:
            img_path = os.path.join(root, frame["file_path"] + ".png")
            img = Image.open(img_path).convert("RGBA").resize((W, H), Image.LANCZOS)
            img_np  = np.array(img) / 255.0
            # Composite onto white background
            rgba    = img_np[..., :4]
            rgb     = rgba[..., :3] * rgba[..., 3:] + (1 - rgba[..., 3:])
            rgb     = rgb.astype(np.float32)

            c2w = np.array(frame["transform_matrix"], dtype=np.float32)
            ray_o, ray_d = get_rays_np(H, W, focal, c2w)

            self.all_rays.append(
                np.concatenate([ray_o, ray_d], axis=-1).reshape(-1, 6)
            )
            self.all_rgb.append(rgb.reshape(-1, 3))

        self.all_rays = np.concatenate(self.all_rays, axis=0)  # (N*H*W, 6)
        self.all_rgb  = np.concatenate(self.all_rgb,  axis=0)  # (N*H*W, 3)

        self.near, self.far = 2.0, 6.0

    def __len__(self):
        if self.n_rays == -1:
            return len(self.all_rays) // (self.H * self.W)
        return len(self.all_rays) // self.n_rays

    def __getitem__(self, idx):
        if self.n_rays == -1:
            # Full image for evaluation
            start = idx * self.H * self.W
            rays  = self.all_rays[start: start + self.H * self.W]
            rgb   = self.all_rgb[start:  start + self.H * self.W]
        else:
            # Random ray batch for training
            start = idx * self.n_rays
            rays  = self.all_rays[start: start + self.n_rays]
            rgb   = self.all_rgb[start:  start + self.n_rays]
        return {
            "ray_o": torch.from_numpy(rays[:, :3]),
            "ray_d": torch.from_numpy(rays[:, 3:]),
            "rgb":   torch.from_numpy(rgb),
        }


class LLFFDataset(Dataset):
    """
    Local Light Field Fusion (LLFF) real scene dataset.
    Loads colmap poses from poses_bounds.npy; uses NDC normalization.
    """

    WHITE_BG = False

    def __init__(
        self,
        root:      str,
        split:     str = "train",
        factor:    int = 4,    # image downscale factor
        n_rays:    int = 4096,
        holdout:   int = 8,    # every-N hold-out for val
    ):
        self.root   = root
        self.split  = split
        self.n_rays = n_rays

        # Load poses_bounds.npy (N, 17): 15 pose values + near + far
        poses_bounds = np.load(os.path.join(root, "poses_bounds.npy"))
        poses  = poses_bounds[:, :15].reshape(-1, 3, 5)  # (N, 3, 5)
        bounds = poses_bounds[:, 15:]                     # (N, 2) near/far

        # LLFF convention: hwf in last column; hwf → [H, W, focal]
        H, W, focal = poses[0, :, 4]
        H, W  = int(H // factor), int(W // factor)
        focal /= factor
        self.H, self.W, self.focal = H, W, focal
        self.near = np.min(bounds) * 0.9
        self.far  = np.max(bounds) * 1.0

        # Correct pose axis convention (LLFF → NeRF)
        poses_np = np.concatenate([poses[:, :, 1:2], -poses[:, :, 0:1],
                                    poses[:, :, 2:]], axis=2)
        # Append [0,0,0,1] row
        bot = np.zeros((len(poses), 1, 4)); bot[:, 0, 3] = 1.0
        c2ws = np.concatenate([poses_np, bot], axis=1)

        # Train/val split
        all_ids = list(range(len(c2ws)))
        val_ids = list(range(0, len(c2ws), holdout))
        train_ids = [i for i in all_ids if i not in val_ids]
        ids = train_ids if split == "train" else val_ids

        img_dir = os.path.join(root, f"images_{factor}")
        img_files = sorted(os.listdir(img_dir))

        self.all_rays, self.all_rgb = [], []
        for i in ids:
            img = Image.open(os.path.join(img_dir, img_files[i])).convert("RGB")
            img = img.resize((W, H), Image.LANCZOS)
            rgb = np.array(img).astype(np.float32) / 255.0

            c2w = c2ws[i].astype(np.float32)
            ray_o, ray_d = get_rays_np(H, W, focal, c2w)
            # Convert to NDC
            ray_o_t = torch.from_numpy(ray_o.reshape(-1, 3))
            ray_d_t = torch.from_numpy(ray_d.reshape(-1, 3))
            ray_o_ndc, ray_d_ndc = ndc_rays(H, W, focal, 1.0, ray_o_t, ray_d_t)

            self.all_rays.append(torch.cat([ray_o_ndc, ray_d_ndc], dim=-1).numpy())
            self.all_rgb.append(rgb.reshape(-1, 3))

        self.all_rays = np.concatenate(self.all_rays, axis=0)
        self.all_rgb  = np.concatenate(self.all_rgb,  axis=0)

    def __len__(self):
        return len(self.all_rays) // self.n_rays

    def __getitem__(self, idx):
        start = idx * self.n_rays
        rays  = self.all_rays[start: start + self.n_rays]
        rgb   = self.all_rgb[start:  start + self.n_rays]
        return {
            "ray_o": torch.from_numpy(rays[:, :3]),
            "ray_d": torch.from_numpy(rays[:, 3:]),
            "rgb":   torch.from_numpy(rgb),
        }
