import cv2
import numpy as np
import os

# ==========================================
# CONFIGURATION
# ==========================================
OUTPUT_DIR = "final_image"
num="00044"
RAW_IMAGE_PATH = f"comparison_results/candles/short_1063_1208candles_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2/raw/{num}.png"
SRGB_IMAGE_PATH = f"comparison_results/candles/short_1063_1208candles_srgb_l1reinhard_logexp_max_grad_weight_3/{num}.png"

LEFT_EXPOSURE = 2.88
RIGHT_EXPOSURE = 1.0
LINE_THICKNESS = 4
# ==========================================


def load_as_float(path):
    """Load exactly like exposure_postmodif.py's load_images(): UNCHANGED read,
    scaled to float32 [0.0, 1.0] based on source bit depth."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not load image from {path}")
    if img.dtype != np.float32:
        img = img.astype(np.float32) / 65535.0 if img.dtype == np.uint16 else img.astype(np.float32) / 255.0
    return img


def apply_exposure(img_float, multiplier):
    """Same transform as run_demo_1_exposure: linear multiply + clip."""
    return np.clip(img_float * multiplier, 0.0, 1.0)


def diagonal_split(left_img, right_img):
    """Combine two same-shaped images along a diagonal from the bottom-left corner
    to the top-right corner. The upper-left triangle (containing the top-left
    corner) comes from `left_img`; the lower-right triangle (containing the
    bottom-right corner) comes from `right_img`."""
    h, w = left_img.shape[:2]
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    # Line from (0, h-1) to (w-1, 0): x/w + y/h < 1 selects the upper-left triangle.
    mask = (xx.astype(np.float32) / w + yy.astype(np.float32) / h) < 1.0
    mask = mask[..., None]
    return np.where(mask, left_img, right_img)


def make_comparison(image_path, out_name):
    img_float = load_as_float(image_path)

    left_exposed = apply_exposure(img_float, LEFT_EXPOSURE)
    right_exposed = apply_exposure(img_float, RIGHT_EXPOSURE)

    combined_float = diagonal_split(left_exposed, right_exposed)
    combined_uint8 = (combined_float * 255.0).round().astype(np.uint8)

    h, w = combined_uint8.shape[:2]
    cv2.line(combined_uint8, (0, h - 1), (w - 1, 0), (255, 255, 255), LINE_THICKNESS, cv2.LINE_AA)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, combined_uint8)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    make_comparison(RAW_IMAGE_PATH, f"raw_{num}_main.png")
    make_comparison(SRGB_IMAGE_PATH, f"srgb_{num}_main.png")
