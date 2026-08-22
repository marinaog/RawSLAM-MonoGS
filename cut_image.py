"""
Interactive square crop tool.

Set IMAGE_PATH below, then run this script. A window opens showing the
image with a square outline that follows the mouse. Press 'n'/'m' to
shrink/grow the square, and press Space to crop the region currently
under the square. The crop is saved next to the source image (or into
OUTPUT_DIR if set) as "<image_name>_x<x>_y<y>_s<size>.png", where
(x, y) is the top-left corner of the square in the original image's
pixel coordinates and <size> is the square's side length -- handy for
pasting the crop back into the original image afterwards.

Press 'q' or Esc to quit.
"""

import os

import cv2

# ----------------------------------------------------------------------
# Edit this path to point at the image you want to crop from.
IMAGE_PATH = "final_image/00059_exp0.91.png"

# Where crops are saved. If None, they are saved next to IMAGE_PATH.
OUTPUT_DIR = None

# Initial square side length, in pixels, and how much 'n'/'m' change it
# per key press.
INITIAL_SIZE = 100
SIZE_STEP = 10
MIN_SIZE = 10
# ----------------------------------------------------------------------

WINDOW_NAME = "cut_image"


class SquareCropper:
    def __init__(self, image):
        self.image = image
        self.h, self.w = image.shape[:2]
        self.size = INITIAL_SIZE
        self.mouse_x = self.w // 2
        self.mouse_y = self.h // 2

    def clamp_top_left(self, cx, cy):
        half = self.size // 2
        x0 = max(0, min(cx - half, self.w - self.size))
        y0 = max(0, min(cy - half, self.h - self.size))
        return x0, y0

    def on_mouse(self, event, x, y, _flags, _param):
        self.mouse_x, self.mouse_y = x, y

    def resize(self, direction):
        self.size = max(MIN_SIZE, min(self.size + direction * SIZE_STEP,
                                       min(self.w, self.h)))

    def crop_at_mouse(self):
        size = min(self.size, self.w, self.h)
        x0, y0 = self.clamp_top_left(self.mouse_x, self.mouse_y)
        crop = self.image[y0:y0 + size, x0:x0 + size]

        base = os.path.splitext(os.path.basename(IMAGE_PATH))[0]
        out_dir = OUTPUT_DIR if OUTPUT_DIR else os.path.dirname(os.path.abspath(IMAGE_PATH))
        os.makedirs(out_dir, exist_ok=True)
        out_name = f"{base}_x{x0}_y{y0}_s{size}.png"
        out_path = os.path.join(out_dir, out_name)

        cv2.imwrite(out_path, crop)
        print(f"Saved crop: {out_path}")

    def render(self):
        display = self.image.copy()
        size = min(self.size, self.w, self.h)
        x0, y0 = self.clamp_top_left(self.mouse_x, self.mouse_y)
        cv2.rectangle(display, (x0, y0), (x0 + size, y0 + size), (0, 255, 0), 2)
        return display


def main():
    image = cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Could not read image at: {IMAGE_PATH}")

    cropper = SquareCropper(image)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, cropper.on_mouse)

    while True:
        cv2.imshow(WINDOW_NAME, cropper.render())
        key = cv2.waitKey(20) & 0xFF
        if key == ord('q') or key == 27:  # 'q' or Esc
            break
        elif key == ord('m'):  # grow
            cropper.resize(1)
        elif key == ord('n'):  # shrink
            cropper.resize(-1)
        elif key == ord(' '):  # crop under the current square
            cropper.crop_at_mouse()
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
