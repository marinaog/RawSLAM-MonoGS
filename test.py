import sys
import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/workspace/MyMonoGS")
from utils.slam_utils import image_gradient
#from gaussian_splatting.utils.loss_utils import compute_local_avg_weights, compute_stat_threshold_weights

IMG_PATH = "datasets/rawslam/candles/raw_linear_sRGB/680.png"

# Load as-is (uint16 for 16-bit linear RAW PNGs)
raw = cv2.imread(IMG_PATH, cv2.IMREAD_UNCHANGED)
assert raw is not None, f"Could not load {IMG_PATH}"

print(f"Loaded: shape={raw.shape}, dtype={raw.dtype}, min={raw.min()}, max={raw.max()}")

# Normalise to [0, 1] float32 in RGB order
if raw.dtype == np.uint16:
    img_np = raw.astype(np.float32) / 65535.0
    print("raw")
elif raw.dtype == np.uint8:
    img_np = raw.astype(np.float32) / 255.0
else:
    img_np = raw.astype(np.float32)

img_np = cv2.cvtColor(img_np, cv2.COLOR_BGR2RGB)  # [H, W, 3]
gt_image = torch.from_numpy(img_np).permute(2, 0, 1).cuda()  # [3, H, W]

# ── Gradient magnitude ────────────────────────────────────────────────────────
grad_v, grad_h = image_gradient(gt_image)
grad_mag = (grad_v.pow(2) + grad_h.pow(2)).sum(dim=0, keepdim=True).sqrt()  # [1, H, W]

grad_np = grad_mag.squeeze().cpu().numpy()  # [H, W]

# ── Local-avg weights (current pipeline) ─────────────────────────────────────
weight_np = grad_mag / (grad_mag.max() + 1e-6) + 0.1
weight_np = weight_np.squeeze().cpu().numpy()

# ── Reference: tonemap for display ───────────────────────────────────────────
display = img_np / (1.0 + img_np)  # Reinhard, still [H, W, 3]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

axes[0].imshow(img_np)
axes[0].set_title("Input (Reinhard tonemapped for display)")
axes[0].axis("off")

im1 = axes[1].imshow(grad_np, cmap="inferno")
axes[1].set_title(f"Gradient magnitude\nmin={grad_np.min():.4f}  max={grad_np.max():.4f}  mean={grad_np.mean():.4f}")
axes[1].axis("off")
plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

im2 = axes[2].imshow(weight_np, cmap="plasma")
axes[2].set_title(f"Local-avg weights (floor=0.1)\nmin={weight_np.min():.4f}  max={weight_np.max():.4f}  mean={weight_np.mean():.4f}")
axes[2].axis("off")
plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

out_path = "grad_heatmap.png"
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"Saved → {out_path}")

# ── Distribution stats ────────────────────────────────────────────────────────
flat = grad_np.flatten()
print("\nGradient magnitude distribution:")
for p in [50, 75, 90, 95, 99, 99.9]:
    print(f"  p{p:5.1f}: {np.percentile(flat, p):.6f}")

flat_w = weight_np.flatten()
print("\nLocal-avg weight distribution:")
for p in [50, 75, 90, 95, 99, 99.9]:
    print(f"  p{p:5.1f}: {np.percentile(flat_w, p):.6f}")
