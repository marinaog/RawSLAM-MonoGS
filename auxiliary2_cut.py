import os

import cv2

# ==========================================
# CONFIGURATION - tweak the rectangle until it covers what you want
# ==========================================
INPUT_PATH = "visualizations/candles_00141_uncensored_cut/HDR_0.5.png"

# Rectangle corners in pixel coordinates (x, y) to crop out of INPUT_PATH
RECT_TOP_LEFT = (550, 300)
RECT_BOTTOM_RIGHT = (1450, 1200)
# ==========================================


def main():
    img = cv2.imread(INPUT_PATH)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {INPUT_PATH}")

    x0, y0 = RECT_TOP_LEFT
    x1, y1 = RECT_BOTTOM_RIGHT
    cut = img[y0:y1, x0:x1]

    base, ext = os.path.splitext(INPUT_PATH)
    out_path = f"{base}_cut{ext}"
    cv2.imwrite(out_path, cut)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
