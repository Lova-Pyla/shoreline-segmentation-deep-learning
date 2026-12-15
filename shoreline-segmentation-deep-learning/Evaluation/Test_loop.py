import os
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import save_image  # optional for saving results

# ---- Config ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_PRED_DIR = "test_predictions"
os.makedirs(SAVE_PRED_DIR, exist_ok=True)
EDGE_THRESH = 0.15  # threshold for binarizing normalized sobel edges when computing edge-F1
EPS = 1e-7

# ---- Test Loader ----
test_loader = DataLoader(
    test_dataset,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# ---- Test Loop (robust, with edge-F1) ----
test_running_loss = 0.0
test_running_dc   = 0.0
test_running_edge_f1 = 0.0
count = 0

model.eval()
with torch.no_grad():
    for idx, (img, mask, *_) in enumerate(tqdm(test_loader, desc="[Test]"), start=1):
        img  = img.to(device).float()
        mask = mask.to(device).float()
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)

        # forward - UNet_WithSDF returns (seg_logits, sdf_pred)
        seg_logits, sdf_pred = model(img)

        # If you have a combined criterion that expects seg_logits only,
        # call it accordingly. Otherwise compute loss parts (optional).
        # Example manual loss (matching training):
        bce = nn.BCEWithLogitsLoss()(seg_logits, mask)
        probs = torch.sigmoid(seg_logits)
        dice = dice_loss_from_probs(probs, mask)   # reuse your function if imported
        sdf_gt = None  # you likely don't have sdf in test loader; skip sdf loss if absent
        total_loss = float((bce + dice).detach().cpu().item())

        # accumulate loss
        test_running_loss += total_loss

        # Dice metric
        dc = dice_coefficient(seg_logits, mask)
        test_running_dc += float(dc)

        # Edge-F1 (sobel on probs vs sobel on GT)
        edge_gt = sobel_edge_map(mask)     # (B,1,H,W)
        edge_pred = sobel_edge_map(probs)  # (B,1,H,W)

        # normalize per-sample and binarize
        def norm01(t):
            t = t.clone()
            flat_max = t.view(t.shape[0], -1).max(dim=1)[0].view(-1,1,1,1)
            flat_max = torch.clamp(flat_max, min=1e-6)
            return t / flat_max

        egt_n = norm01(edge_gt)
        epred_n = norm01(edge_pred)

        egt_bin = (egt_n > EDGE_THRESH).float()
        epred_bin = (epred_n > EDGE_THRESH).float()

        tp = (epred_bin * egt_bin).sum(dim=(1,2,3)).cpu().numpy()
        pred_pos = epred_bin.sum(dim=(1,2,3)).cpu().numpy()
        gt_pos   = egt_bin.sum(dim=(1,2,3)).cpu().numpy()

        precision = tp / (pred_pos + EPS)
        recall    = tp / (gt_pos + EPS)
        f1_sample = (2 * precision * recall) / (precision + recall + 1e-8)
        f1_sample = np.nan_to_num(f1_sample, 0.0)
        f1_mean = float(f1_sample.mean())
        test_running_edge_f1 += f1_mean

        count += 1


        # ---- Optional: save predictions (prob and bin) for qualitative check ----
        # Convert to CPU and save (uncomment if you want)
        # pred_prob_cpu = probs.detach().cpu()
        # pred_bin_cpu  = (probs > 0.5).float().detach().cpu()
        # save_image(pred_prob_cpu, os.path.join(SAVE_PRED_DIR, f"pred_prob_{idx:04d}.png"))
        # save_image(pred_bin_cpu,  os.path.join(SAVE_PRED_DIR, f"pred_bin_{idx:04d}.png"))

        # ---- Optional debug: print parts for last few samples ----
    '''if idx <= 3 and parts is not None:
            # small ephemeral logging for first few test samples
        print(f"[sample {idx}] loss parts:", parts)'''

# ---- Final averages ----
test_loss = test_running_loss / max(count, 1)
test_dc   = test_running_dc / max(count, 1)
test_edge_f1 = test_running_edge_f1 / max(count, 1)

print("=" * 40)
print(f"Test Loss: {test_loss:.4f}")
print(f"Test DICE Coefficient: {test_dc:.4f}")
print(f"Test Edge-F1 (sobel-based): {test_edge_f1:.4f}")
print("=" * 40)
