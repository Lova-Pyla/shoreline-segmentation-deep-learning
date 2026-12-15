import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# =====================================================
# 1. REPRODUCIBILITY
# =====================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = True  # fast; disable for strict determinism

# =====================================================
# 2. TRAIN CONFIG
# =====================================================
EPOCHS = 175
BATCH_SIZE = 2
LR         = 1e-4

SAVE_EPOCHS = [10, 30, 50, 75, 100, 125, 150, 175]
CKPT_BEST = "best.pth"
CKPT_LAST = "last.pth"
lambda_sdf = 0.5     # weight for SDF regression loss
edge_weight = 1.0     # optional auxiliary edge loss

# =====================================================
# 3. IMPORT MODEL
# =====================================================
# make sure UNet_WithSDF class is defined or imported
#from model_unet_with_sdf import UNet_WithSDF   # adjust path if needed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ProposedShorelineSegmentationNet(in_channels=3, base_ch=32, out_channels=1).to(device)

# =====================================================
# 4. DATA LOADERS
# =====================================================
# Expect your dataset to yield (img, mask, sdf)
# If sdf not precomputed, generate offline once and store .npy files

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0, pin_memory=(device.type == "cuda"), drop_last=True
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0, pin_memory=(device.type == "cuda")
)

# =====================================================
# 5. LOSS FUNCTIONS
# =====================================================
def dice_loss_from_probs(probs, targets, smooth=1.0):
    b = probs.shape[0]
    probs = probs.view(b, -1)
    targets = targets.view(b, -1)
    inter = (probs * targets).sum(dim=1)
    denom = probs.sum(dim=1) + targets.sum(dim=1)
    loss = 1.0 - ((2.0 * inter + smooth) / (denom + smooth))
    return loss.mean()

def sobel_edge_map(x):
    """Sobel edge magnitude for loss regularization."""
    if x.ndim == 4 and x.shape[1] > 1:
        x = x.mean(dim=1, keepdim=True)
    Gx = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    Gy = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=x.dtype, device=x.device).view(1,1,3,3)
    gx = F.conv2d(x, Gx, padding=1)
    gy = F.conv2d(x, Gy, padding=1)
    return torch.sqrt(gx * gx + gy * gy + 1e-6)

bce_loss_fn = nn.BCEWithLogitsLoss()

# =====================================================
# 6. OPTIMIZER + AMP
# =====================================================
optimizer = optim.Adam(model.parameters(), lr=LR)
from torch.amp import autocast, GradScaler
use_amp = (device.type == "cuda")
scaler = GradScaler(enabled=use_amp)

# =====================================================
# 7. DICE METRIC
# =====================================================
@torch.no_grad()
def dice_coefficient(logits, target, threshold=0.5, eps=1e-7):
    prob = torch.sigmoid(logits)
    pred = (prob > threshold).float()
    tgt  = (target > 0.5).float()
    inter = (pred * tgt).sum(dim=(1,2,3))
    denom = pred.sum(dim=(1,2,3)) + tgt.sum(dim=(1,2,3))
    return ((2*inter + eps) / (denom + eps)).mean()

# =====================================================
# 7.5 HELPER: Safe tensor conversion
# =====================================================
def to_tensor_safe(x, device):
    """
    Ensures any input (list, numpy array, or tensor) 
    is converted to a float tensor on the correct device.
    """
    if isinstance(x, list):
        x = torch.tensor(np.array(x))
    elif isinstance(x, np.ndarray):
        x = torch.tensor(x)
    return x.to(device)
# =====================================================
# 8. TRAINING LOOP
# =====================================================
train_losses, val_losses = [], []
train_dcs, val_dcs = [], []
best_val_dice = -1.0

for epoch in range(EPOCHS):
    # ------------------- TRAIN -------------------
    model.train()
    train_loss_sum, train_dice_sum = 0.0, 0.0

    for batch in tqdm(train_loader, desc=f"Train {epoch+1}/{EPOCHS}"):
        # Unpack robustly: dataset may return (img, mask, sdf, *extras)
        img = batch[0]
        mask = batch[1]
        sdf = batch[2] if len(batch) > 2 else None

        # Convert safely to tensors on device
        img = to_tensor_safe(img, device).float()
        mask = to_tensor_safe(mask, device).float()
        if sdf is not None:
            sdf = to_tensor_safe(sdf, device).float()

        # Ensure channel dims
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if sdf is not None and sdf.ndim == 3:
            sdf = sdf.unsqueeze(1)

        with autocast(device_type=device.type, enabled=use_amp):
            seg_logits, sdf_pred = model(img)

            # segmentation losses
            bce_loss = bce_loss_fn(seg_logits, mask)
            probs = torch.sigmoid(seg_logits)
            dice_loss = dice_loss_from_probs(probs, mask)

            # sdf regression (only if sdf provided)
            if sdf is not None:
                sdf_l1 = F.l1_loss(sdf_pred, sdf)
            else:
                sdf_l1 = torch.tensor(0.0, device=device)

            # optional edge regularizer
            edge_gt = sobel_edge_map(mask).detach()
            edge_pred = sobel_edge_map(probs)
            edge_l1 = F.l1_loss(edge_pred, edge_gt)

            total_loss = bce_loss + dice_loss + lambda_sdf * sdf_l1
        # metric in fp32 (no grad)
        with torch.no_grad():
            dc = dice_coefficient(seg_logits, mask)

        # backward + step
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        train_loss_sum += float(total_loss.detach().cpu().item())
        train_dice_sum += float(dc.detach().cpu().item())

    train_loss = train_loss_sum / len(train_loader)
    train_dc = train_dice_sum / len(train_loader)
    train_losses.append(train_loss)
    train_dcs.append(train_dc)

    # ------------------- VALIDATION -------------------
    model.eval()
    val_loss_sum, val_dice_sum = 0.0, 0.0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Val {epoch+1}/{EPOCHS}"):
            img = batch[0]
            mask = batch[1]
            sdf = batch[2] if len(batch) > 2 else None

            img = to_tensor_safe(img, device).float()
            mask = to_tensor_safe(mask, device).float()
            if sdf is not None:
                sdf = to_tensor_safe(sdf, device).float()

            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
            if sdf is not None and sdf.ndim == 3:
                sdf = sdf.unsqueeze(1)

            with autocast(device_type=device.type, enabled=use_amp):
                seg_logits, sdf_pred = model(img)
                bce_loss = bce_loss_fn(seg_logits, mask)
                probs = torch.sigmoid(seg_logits)
                dice_loss = dice_loss_from_probs(probs, mask)
                if sdf is not None:
                    sdf_l1 = F.l1_loss(sdf_pred, sdf)
                else:
                    sdf_l1 = torch.tensor(0.0, device=device)
                edge_gt = sobel_edge_map(mask).detach()
                edge_pred = sobel_edge_map(probs)
                edge_l1 = F.l1_loss(edge_pred, edge_gt)
                total_loss = bce_loss + dice_loss + lambda_sdf * sdf_l1

            dc = dice_coefficient(seg_logits, mask)
            val_loss_sum += float(total_loss.detach().cpu().item())
            val_dice_sum += float(dc.detach().cpu().item())

    val_loss = val_loss_sum / len(val_loader)
    val_dc = val_dice_sum / len(val_loader)
    val_losses.append(val_loss)
    val_dcs.append(val_dc)

    # ------------------- LOGGING -------------------
    print("-" * 65)
    print(f"Epoch {epoch+1}/{EPOCHS}")
    print(f"Train Loss: {train_loss:.4f} | Train Dice: {train_dc:.4f}")
    print(f"Val   Loss: {val_loss:.4f} | Val   Dice: {val_dc:.4f}")
    #print("Beta:", model.beta.item())
    print("-" * 65)

    # ------------------- CHECKPOINTS -------------------
    if val_dc > best_val_dice:
        best_val_dice = val_dc
        torch.save(model.state_dict(), CKPT_BEST)
        print(f"✓ Saved BEST checkpoint (Val Dice={best_val_dice:.4f})")

    # ------------------- MILESTONE CHECKPOINTS -------------------
    if (epoch + 1) in SAVE_EPOCHS:
        ckpt_name = f"STPBNet_epoch_{epoch+1}.pth"
        torch.save(model.state_dict(), ckpt_name)
        print(f"✓ Saved milestone checkpoint → {ckpt_name}")

# Save last epoch
torch.save(model.state_dict(), CKPT_LAST)
print(f"✓ Training complete. Last model saved → {CKPT_LAST}")
