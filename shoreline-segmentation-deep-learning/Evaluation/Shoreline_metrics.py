# ============================================================
# Shoreline Metrics from Saved Masks
# ============================================================

import os
import numpy as np
import pandas as pd
import cv2
from tqdm import tqdm
from scipy.spatial.distance import cdist

# ---------------- PATHS ----------------
gt_mask_dir = r"G:\Dataset\sea-land segmentation V1.1\split_SAENet\masks\test"
pred_mask_dir = r"output/masks"

# ---------------- CONFIG ----------------
EPS = 1e-8
PIXEL_SIZE_M = 10.0
BOUNDARY_TOL = 1

# ------------------------------------------------
# Utilities
# ------------------------------------------------
def to_bin(x):
    if x.max() <= 1:
        return (x > 0.5).astype(np.uint8)
    return (x > 127).astype(np.uint8)

def extract_1px_boundary(mask):
    kernel = np.ones((3,3), np.uint8)
    eroded = cv2.erode(mask, kernel)
    return (mask - eroded)

def edge_coords(edge):
    return np.column_stack(np.where(edge > 0))

# ------------------------------------------------
# HD95 & ASSD
# ------------------------------------------------
def hd95_assd(pred, gt):

    A = edge_coords(pred)
    B = edge_coords(gt)

    if len(A) == 0 or len(B) == 0:
        return np.nan, np.nan, np.nan, np.nan

    D = cdist(A, B)

    d_ab = D.min(axis=1)
    d_ba = D.min(axis=0)

    hd95_px = np.percentile(np.concatenate([d_ab, d_ba]), 95)
    assd_px = (d_ab.mean() + d_ba.mean()) / 2

    return hd95_px, assd_px, hd95_px * PIXEL_SIZE_M, assd_px * PIXEL_SIZE_M

# ------------------------------------------------
# Boundary IoU
# ------------------------------------------------
def boundary_iou(pred, gt):

    A = edge_coords(pred)
    B = edge_coords(gt)

    if len(A) == 0 or len(B) == 0:
        return np.nan

    D = cdist(A, B)

    match_A = (D.min(axis=1) <= BOUNDARY_TOL).sum()
    match_B = (D.min(axis=0) <= BOUNDARY_TOL).sum()

    return (match_A + match_B) / (len(A) + len(B) + EPS)

# ------------------------------------------------
# Evaluate All Masks
# ------------------------------------------------
rows = []

filenames = sorted(os.listdir(pred_mask_dir))

for fname in tqdm(filenames, desc="Shoreline metrics"):

    pred_path = os.path.join(pred_mask_dir, fname)
    gt_path   = os.path.join(gt_mask_dir, fname)

    if not os.path.exists(gt_path):
        continue

    pred_mask = cv2.imread(pred_path, 0)
    gt_mask   = cv2.imread(gt_path, 0)

    pred_mask = to_bin(pred_mask)
    gt_mask   = to_bin(gt_mask)

    pred_1px = extract_1px_boundary(pred_mask)
    gt_1px   = extract_1px_boundary(gt_mask)

    hd95_px, assd_px, hd95_m, assd_m = hd95_assd(pred_1px, gt_1px)
    biou = boundary_iou(pred_1px, gt_1px)

    rows.append({
        "Image": fname,
        "HD95_px": hd95_px,
        "ASSD_px": assd_px,
        "HD95_m": hd95_m,
        "ASSD_m": assd_m,
        "Boundary_IoU": biou
    })

df = pd.DataFrame(rows)

print("\n=== Shoreline Metrics (Mean) ===")
print(df.mean(numeric_only=True))

os.makedirs("output", exist_ok=True)
df.to_csv("output/shoreline_metrics_from_saved_masks.csv", index=False)
print("✅ Saved shoreline_metrics_from_saved_masks.csv")