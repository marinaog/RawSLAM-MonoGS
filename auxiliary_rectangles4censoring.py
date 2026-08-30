import cv2
import glob
import numpy as np
import os

# ==========================================
# CONFIGURATION - tweak the rectangle until it covers what you want
# ==========================================
INPUT_DIR = "paper_images/small_city/"
OUTPUT_DIR = "paper_images/small_city/gt_censored"

# Rectangle corners in pixel coordinates (x, y), same box applied to every image
RECT_TOP_LEFT = (210, 20)
RECT_BOTTOM_RIGHT = (290, 35)

#RECT_TOP_LEFT = (300, 50)
#RECT_BOTTOM_RIGHT = (240, 65)

# Degrees to rotate the rectangle about its own center; positive = counter-clockwise
ANGLE_DEGREES = 0 #-8

RECT_COLOR = (0, 0, 255)  # BGR red
# ==========================================


def censor_image(img):
    img = img.copy()

    rect_w = RECT_BOTTOM_RIGHT[0] - RECT_TOP_LEFT[0]
    rect_h = RECT_BOTTOM_RIGHT[1] - RECT_TOP_LEFT[1]
    center = (RECT_TOP_LEFT[0] + rect_w / 2, RECT_TOP_LEFT[1] + rect_h / 2)

    corners = np.array([
        [RECT_TOP_LEFT[0], RECT_TOP_LEFT[1]],
        [RECT_BOTTOM_RIGHT[0], RECT_TOP_LEFT[1]],
        [RECT_BOTTOM_RIGHT[0], RECT_BOTTOM_RIGHT[1]],
        [RECT_TOP_LEFT[0], RECT_BOTTOM_RIGHT[1]],
    ], dtype=np.float32)

    if ANGLE_DEGREES != 0:
        rot_mat = cv2.getRotationMatrix2D(center, ANGLE_DEGREES, 1.0)
        corners = cv2.transform(corners[None, :, :], rot_mat)[0]

    cv2.fillPoly(img, [corners.astype(np.int32)], color=RECT_COLOR, lineType=cv2.LINE_AA)
    return img


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(INPUT_DIR, "*.png")))
    if not paths:
        print(f"No images found in {INPUT_DIR}")
        return

    for path in paths:
        img = cv2.imread(path)
        censored = censor_image(img)
        out_path = os.path.join(OUTPUT_DIR, os.path.basename(path))
        cv2.imwrite(out_path, censored)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
