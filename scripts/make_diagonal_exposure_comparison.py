import cv2
import numpy as np
import os

# ==========================================
# CONFIGURATION
# ==========================================
OUTPUT_DIR = "final_image"
LEFT_IMAGE_PATH = "final_image/raw_0_comparisonresults_cut.png"
RIGHT_IMAGE_PATH = "final_image/rawsrgb_0_comparisonresults_cut.png"
OUT_NAME = "main.png"
OUT_NAME_TL_BR = "main2.png"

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


def diagonal_split_tl_br(left_img, right_img):
    """Combine two same-shaped images along a diagonal from the top-left corner
    to the bottom-right corner. The lower-left triangle (containing the whole
    left edge) comes from `left_img`; the upper-right triangle (containing the
    whole right edge) comes from `right_img`."""
    h, w = left_img.shape[:2]
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    # Line from (0, 0) to (w-1, h-1): x/w < y/h selects the lower-left triangle.
    mask = (xx.astype(np.float32) / w) < (yy.astype(np.float32) / h)
    mask = mask[..., None]
    return np.where(mask, left_img, right_img)


def make_comparison(left_img, right_img, out_name, split_fn, line_points):
    combined_float = split_fn(left_img, right_img)
    combined_uint8 = (combined_float * 255.0).round().astype(np.uint8)

    cv2.line(combined_uint8, *line_points, (255, 255, 255), LINE_THICKNESS, cv2.LINE_AA)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUT_DIR, out_name)
    cv2.imwrite(out_path, combined_uint8)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    left_img = load_as_float(LEFT_IMAGE_PATH)
    right_img = load_as_float(RIGHT_IMAGE_PATH)
    if left_img.shape != right_img.shape:
        raise ValueError(f"Shape mismatch: {LEFT_IMAGE_PATH} is {left_img.shape}, {RIGHT_IMAGE_PATH} is {right_img.shape}")

    h, w = left_img.shape[:2]
    make_comparison(left_img, right_img, OUT_NAME, diagonal_split, ((0, h - 1), (w - 1, 0)))
    make_comparison(left_img, right_img, OUT_NAME_TL_BR, diagonal_split_tl_br, ((0, 0), (w - 1, h - 1)))
