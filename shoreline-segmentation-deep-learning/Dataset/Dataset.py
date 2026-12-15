import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch
from torchvision import transforms
from scipy.ndimage import distance_transform_edt

# -------------------------
# SDF utility (water=1 positive, land=0 negative)
# -------------------------
def compute_sdf_from_mask(mask_np):
    """
    mask_np: (H,W) uint8/boolean with water=1, land=0
    returns: sdf (H,W) float32 normalized to [-1,1]
             positive inside water, negative inside land, 0 at boundary
    """
    mask_bool = mask_np.astype(bool)  # True where water
    dist_in  = distance_transform_edt(mask_bool).astype(np.float32)    # distance inside water
    dist_out = distance_transform_edt(~mask_bool).astype(np.float32)   # distance inside land
    sdf = dist_in - dist_out
    max_abs = np.max(np.abs(sdf)) if sdf.size > 0 else 0.0
    if max_abs > 0:
        sdf = sdf / max_abs
    return sdf.astype(np.float32)


class SeaLandDataset(Dataset):
    """
    SeaLandDataset for Sentinel-1 (folder structure expected):
      root_path/
        images/
          train/  *.png
          val/    *.png
          test/   *.png
        masks/
          train/  *.png
          val/    *.png
          test/   *.png
    Returns: (img_t, mask_bin_t, sdf_t, basename)
      - img_t:  (3, H, W) float32 in [0,1]
      - mask_bin_t: (1, H, W) float32 binary (0=land, 1=water)
      - sdf_t:  (1, H, W) float32 signed distance (water positive, normalized)
    Parameters:
      root_path: dataset root
      mode: 'train' / 'val' / 'test'
      img_size: tuple (W,H) or int for square
      limit: optional limit on number of samples
      precomputed_sdf_dir: optional path that contains basename.npy SDF files
    """
    def __init__(self, root_path, mode='train', img_size=(512,512), limit=None, precomputed_sdf_dir=None):
        super().__init__()
        self.root = root_path
        self.mode = mode
        self.limit = limit
        self.precomputed_sdf_dir = precomputed_sdf_dir

        # corrected folder layout
        self.image_dir = os.path.join(self.root, "images", mode)
        self.mask_dir  = os.path.join(self.root, "masks", mode)

        assert os.path.isdir(self.image_dir), f"Image dir not found: {self.image_dir}"
        assert os.path.isdir(self.mask_dir), f"Mask dir not found: {self.mask_dir}"

        exts = (".png", ".jpg", ".jpeg", ".tif", ".tiff")
        self.images = sorted([os.path.join(self.image_dir, f) for f in os.listdir(self.image_dir) if f.lower().endswith(exts)])
        self.masks  = sorted([os.path.join(self.mask_dir, f)  for f in os.listdir(self.mask_dir)  if f.lower().endswith(exts)])

        if limit is not None:
            self.images = self.images[:limit]
            self.masks  = self.masks[:limit]

        assert len(self.images) == len(self.masks), f"Number of images ({len(self.images)}) and masks ({len(self.masks)}) must match"

        # normalize input sizes
        if isinstance(img_size, int):
            self.img_size = (img_size, img_size)
        else:
            self.img_size = tuple(img_size)

        # transforms: nearest for masks to preserve binary values
        self.transform_image = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor()   # [0,1], shape (3,H,W)
        ])
        self.transform_mask = transforms.Compose([
            transforms.Resize(self.img_size, interpolation=Image.NEAREST),
            transforms.ToTensor()   # shape (1,H,W)
        ])

        print(f"[SeaLandDataset] mode={mode} | images={len(self.images)} | masks={len(self.masks)} | img_size={self.img_size}")
        if self.precomputed_sdf_dir:
            print(f"[SeaLandDataset] precomputed_sdf_dir={self.precomputed_sdf_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        mask_path = self.masks[idx]
        basename = os.path.splitext(os.path.basename(img_path))[0]

        # load
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # grayscale mask

        # transforms
        img_t = self.transform_image(img)    # (3,H,W) float32
        mask_t = self.transform_mask(mask)   # (1,H,W) float32

        # enforce binary: land=0 (black), water=1 (white)
        mask_bin = (mask_t > 0.5).float()    # (1,H,W)

        # SDF: load precomputed .npy if available else compute on-the-fly
        if self.precomputed_sdf_dir is not None:
            sdf_path = os.path.join(self.precomputed_sdf_dir, basename + ".npy")
            if os.path.exists(sdf_path):
                sdf_np = np.load(sdf_path).astype(np.float32)
                # resize if needed using PIL (bilinear preserves sign)
                if sdf_np.shape != (self.img_size[1], self.img_size[0]):  # (H,W)
                    sdf_img = Image.fromarray(sdf_np)
                    sdf_img = sdf_img.resize((self.img_size[0], self.img_size[1]), resample=Image.BILINEAR)
                    sdf_np = np.array(sdf_img).astype(np.float32)
            else:
                # fallback compute from mask
                mask_np = mask_bin.squeeze(0).numpy().astype(np.uint8)
                sdf_np = compute_sdf_from_mask(mask_np)
        else:
            mask_np = mask_bin.squeeze(0).numpy().astype(np.uint8)
            sdf_np = compute_sdf_from_mask(mask_np)

        sdf_t = torch.from_numpy(sdf_np).unsqueeze(0).float()  # (1,H,W)

        return img_t, mask_bin, sdf_t, basename


# -------------------------
# Optional helper: precompute SDFs for a folder of GT masks
# -------------------------
def precompute_sdfs_for_folder(mask_dir, out_folder, target_size=(512,512), clip_radius=None):
    """
    mask_dir: folder with GT masks (images)
    out_folder: where to save basename.npy for each mask
    """
    os.makedirs(out_folder, exist_ok=True)
    files = sorted([f for f in os.listdir(mask_dir) if f.lower().endswith(('.png','.jpg','.tif','.jpeg'))])
    print(f"Precomputing SDFs: {len(files)} masks -> {out_folder}")
    for fname in files:
        mask = Image.open(os.path.join(mask_dir, fname)).convert('L')
        mask = mask.resize(target_size, resample=Image.NEAREST)
        mask_np = (np.array(mask) > 127).astype(np.uint8)  # water=1
        sdf = compute_sdf_from_mask(mask_np)
        if clip_radius is not None:
            sdf = np.clip(sdf, -clip_radius, clip_radius)
            max_abs = np.max(np.abs(sdf))
            if max_abs > 0:
                sdf = sdf / max_abs
        outp = os.path.join(out_folder, os.path.splitext(fname)[0] + ".npy")
        np.save(outp, sdf)