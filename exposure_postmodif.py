import cv2
import numpy as np
import sys
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ==========================================
# CONFIGURATION - CHANGE THESE TO YOUR PATHS
# ==========================================
scene = "candles" #"nerdy_robot"
num = "00010"
HDR_IMAGE_PATH = f"comparison_results/{scene}/short_1063_1208{scene}_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2/raw/{num}.png"  # Or 16-bit .png
LDR_IMAGE_PATH = f"comparison_results/{scene}/short_1063_1208{scene}_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2/srgb/{num}.png"  # Standard 8-bit image

#HDR_IMAGE_PATH = f"comparison_results/{scene}/{scene}_raw_l1reinhard_logexp_max_grad_weight_ssimTrue/raw/{num}.png"  # Or 16-bit .png
#LDR_IMAGE_PATH = f"comparison_results/{scene}/{scene}_srgb_l1reinhard_logexp_max_grad_weight/{num}.png"  # Standard 8-bit image
# ==========================================

def get_screen_size(default=(1920, 1080)):
    """Best-effort screen resolution lookup; falls back to `default` if unavailable (e.g. no display)."""
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return default

# Cap popup windows to a fraction of the screen so they never overflow it,
# regardless of the source image resolution. Windows are also resizable
# (cv2.WINDOW_NORMAL) so they can be adjusted by hand if needed.
_SCREEN_W, _SCREEN_H = get_screen_size()
MAX_WINDOW_W = int(_SCREEN_W * 0.9)
MAX_WINDOW_H = int(_SCREEN_H * 0.85)

def fit_to_max_size(img, max_w=MAX_WINDOW_W, max_h=MAX_WINDOW_H):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)  # never upscale, only shrink to fit
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img

def load_images():
    # Load HDR image (UNCHANGED reads floating-point or 16-bit data natively)
    hdr_img = cv2.imread(HDR_IMAGE_PATH, cv2.IMREAD_UNCHANGED)
    if hdr_img is None:
        print(f"Error: Could not load HDR image from {HDR_IMAGE_PATH}")
        sys.exit(1)
        
    # Ensure HDR image is a float32 array scaled between 0.0 and 1.0 for processing
    if hdr_img.dtype != np.float32:
        hdr_img = hdr_img.astype(np.float32) / 65535.0 if hdr_img.dtype == np.uint16 else hdr_img.astype(np.float32) / 255.0

    # Load LDR image and convert to float32 [0.0, 1.0] to match math operations
    ldr_img = cv2.imread(LDR_IMAGE_PATH)
    if ldr_img is None:
        print(f"Error: Could not load LDR image from {LDR_IMAGE_PATH}")
        sys.exit(1)
    ldr_img = ldr_img.astype(np.float32) / 255.0

    # Resize LDR to match HDR dimensions for the side-by-side comparison window
    if hdr_img.shape != ldr_img.shape:
        ldr_img = cv2.resize(ldr_img, (hdr_img.shape[1], hdr_img.shape[0]))
        
    return hdr_img, ldr_img

def run_demo_1_exposure(hdr_img, ldr_img):
    window_name = "Exposure Comparison over rendered LDR vs rendered HDR"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Trackbar value of 50 will represent "neutral" exposure (multiplier = 1.0)
    cv2.createTrackbar("Exposure", window_name, 50, 100, lambda x: None)

    print("\n--- Running Demo 1 ---")
    print("Adjust the trackbar to change exposure. Press 'q' or 'ESC' to move to Demo 2.")
    print("The window is resizable, drag its edges to resize it further if needed.")

    window_sized = False

    while True:
        # Get trackbar position and map it to an exponential multiplier (0.1x to 10.0x)
        pos = cv2.getTrackbarPos("Exposure", window_name)
        multiplier = np.power(10.0, (pos - 50) / 50.0)

        # Apply pure linear exposure shifting to both images
        hdr_exposed = hdr_img * multiplier
        ldr_exposed = ldr_img * multiplier

        # Clip arrays to [0.0, 1.0] so they don't overflow
        hdr_clipped = np.clip(hdr_exposed, 0.0, 1.0)
        ldr_clipped = np.clip(ldr_exposed, 0.0, 1.0)

        # Concatenate horizontally while still in float32
        comparison_canvas_float = np.hstack((ldr_clipped, hdr_clipped))
        
        # FIX: Convert the canvas to 8-bit (0-255) BEFORE using cv2.putText
        comparison_canvas = (comparison_canvas_float * 255.0).astype(np.uint8)
        
        # Now putText will work perfectly without crashing
        h, w, _ = ldr_clipped.shape
        cv2.putText(comparison_canvas, "LDR Pipeline (8-bit)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(comparison_canvas, "Your 16-bit Linear Pipeline", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(comparison_canvas, f"Exp Multiplier: {multiplier:.2f}x", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        comparison_canvas = fit_to_max_size(comparison_canvas)
        if not window_sized:
            disp_h, disp_w = comparison_canvas.shape[:2]
            cv2.resizeWindow(window_name, disp_w, disp_h)
            window_sized = True

        cv2.imshow(window_name, comparison_canvas)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyWindow(window_name)

def save_demo_1_exposure_grid(scene, num, hdr_img, ldr_img, output_dir="visualizations", exposures=(0.5, 1.0, 2.0, 4.0, 6.0)):
    name = f"{scene}_{num}_{len(exposures)}exposures.png"
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, len(exposures), figsize=(5 * len(exposures), 8))

    for col, multiplier in enumerate(exposures):
        # Same exposure transform as run_demo_1_exposure: linear multiply + clip
        ldr_exposed = np.clip(ldr_img * multiplier, 0.0, 1.0)
        hdr_exposed = np.clip(hdr_img * multiplier, 0.0, 1.0)

        axes[0, col].imshow(cv2.cvtColor(ldr_exposed, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"LDR\nExposure: {multiplier:.2f}x", fontsize=22)
        axes[0, col].axis("off")

        axes[1, col].imshow(cv2.cvtColor(hdr_exposed, cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"HDR\nExposure: {multiplier:.2f}x", fontsize=22)
        axes[1, col].axis("off")

    #fig.suptitle("Exposure Variation Comparison (LDR vs HDR)", fontsize=20)
    fig.tight_layout()

    out_path = os.path.join(output_dir, name)
    fig.savefig(out_path, dpi=150)
    print("Saved exposure comparison grid to", out_path)
    plt.close(fig)
    print(f"Saved exposure comparison grid to {out_path}")
    return out_path

def apply_white_balance(img_bgr, shift, strength=0.6):
    """Warm/cool the image by opposing the blue and red channel gains.
    `shift` ranges -1 (cool/blue) .. 0 (neutral) .. +1 (warm/orange)."""
    img = img_bgr.copy()
    img[..., 0] *= (1.0 - strength * shift)  # Blue channel
    img[..., 2] *= (1.0 + strength * shift)  # Red channel
    return img

def run_demo_2_white_balance(hdr_img, ldr_img):
    window_name = "White Balance Comparison over rendered LDR vs rendered HDR"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Trackbar value of 50 will represent "neutral" white balance (no color shift)
    cv2.createTrackbar("White Balance", window_name, 50, 100, lambda x: None)

    print("\n--- Running Demo 2 ---")
    print("Adjust the trackbar to shift white balance from cool (blue) to warm (orange). Press 'q' or 'ESC' to move to Demo 3.")
    print("The window is resizable, drag its edges to resize it further if needed.")

    window_sized = False

    while True:
        # Get trackbar position and map it to a -1.0 (cool) .. +1.0 (warm) shift
        pos = cv2.getTrackbarPos("White Balance", window_name)
        shift = (pos - 50) / 50.0

        # Apply the same white-balance shift to both images
        hdr_wb = apply_white_balance(hdr_img, shift)
        ldr_wb = apply_white_balance(ldr_img, shift)

        # Clip arrays to [0.0, 1.0] so they don't overflow
        hdr_clipped = np.clip(hdr_wb, 0.0, 1.0)
        ldr_clipped = np.clip(ldr_wb, 0.0, 1.0)

        # Concatenate horizontally while still in float32
        comparison_canvas_float = np.hstack((ldr_clipped, hdr_clipped))

        # Convert the canvas to 8-bit (0-255) BEFORE using cv2.putText
        comparison_canvas = (comparison_canvas_float * 255.0).astype(np.uint8)

        h, w, _ = ldr_clipped.shape
        cv2.putText(comparison_canvas, "LDR Pipeline (8-bit)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.putText(comparison_canvas, "Your 16-bit Linear Pipeline", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        label = "Cool" if shift < 0 else ("Warm" if shift > 0 else "Neutral")
        cv2.putText(comparison_canvas, f"White Balance: {label} ({shift:+.2f})", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

        comparison_canvas = fit_to_max_size(comparison_canvas)
        if not window_sized:
            disp_h, disp_w = comparison_canvas.shape[:2]
            cv2.resizeWindow(window_name, disp_w, disp_h)
            window_sized = True

        cv2.imshow(window_name, comparison_canvas)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyWindow(window_name)

def _fallback_center_focus_mask(h, w):
    """Soft elliptical mask favoring the image center, used when GrabCut segmentation fails."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    ry, rx = h * 0.35, w * 0.35
    dist = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    mask = np.clip(1.0 - dist, 0.0, 1.0).astype(np.float32)
    return mask

def compute_foreground_mask(img_float, work_max_dim=400):
    """Segment a roughly centered foreground subject from the background via GrabCut,
    returning a feathered [0, 1] mask of shape (h, w, 1). GrabCut's cost scales with
    pixel count (tens of seconds at full render resolution), so it runs on a downscaled
    copy and the resulting mask is upsampled back to the original size. Falls back to a
    soft centered region if segmentation degenerates (e.g. flat/low-contrast images)."""
    h, w = img_float.shape[:2]

    scale = min(1.0, work_max_dim / max(h, w))
    work_h, work_w = max(int(round(h * scale)), 1), max(int(round(w * scale)), 1)
    work_img = cv2.resize(img_float, (work_w, work_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else img_float

    try:
        img_uint8 = (np.clip(work_img, 0.0, 1.0) * 255.0).astype(np.uint8)
        gc_mask = np.zeros((work_h, work_w), np.uint8)
        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)
        margin_x, margin_y = max(int(work_w * 0.08), 1), max(int(work_h * 0.08), 1)
        rect = (margin_x, margin_y, work_w - 2 * margin_x, work_h - 2 * margin_y)
        cv2.grabCut(img_uint8, gc_mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)
        fg_mask = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
        if fg_mask.mean() < 0.02 or fg_mask.mean() > 0.98:
            raise ValueError("Degenerate GrabCut segmentation")
    except Exception:
        print("GrabCut segmentation was inconclusive, falling back to a centered focus region.")
        fg_mask = _fallback_center_focus_mask(work_h, work_w)

    if (work_h, work_w) != (h, w):
        fg_mask = cv2.resize(fg_mask, (w, h), interpolation=cv2.INTER_LINEAR)

    # Feather the mask edges for a smooth in-focus/out-of-focus transition
    fg_mask = cv2.GaussianBlur(fg_mask, (0, 0), sigmaX=max(w, h) * 0.01)
    return fg_mask[..., None]

def apply_background_blur(img_float, fg_mask, blur_pos, max_kernel=61):
    """Blur everything outside `fg_mask` by an amount controlled by `blur_pos` (0-100)."""
    if blur_pos <= 0:
        return img_float
    k = int((blur_pos / 100.0) * max_kernel)
    k = k + 1 if k % 2 == 0 else k
    k = max(k, 3)
    blurred = cv2.GaussianBlur(img_float, (k, k), 0)
    return img_float * fg_mask + blurred * (1.0 - fg_mask)

def run_demo_3_background_focus(hdr_img, ldr_img):
    window_name = "Demo 3: Background Focus (Depth of Field) over rendered LDR vs rendered HDR"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    # Trackbar value of 0 means everything is sharp; higher values blur the background more
    cv2.createTrackbar("Background Blur", window_name, 0, 100, lambda x: None)

    print("\n--- Running Demo 3 ---")
    print("Segmenting foreground subject, this takes a few seconds...")
    # Segment the (roughly centered) subject once; only the blur amount changes per frame
    fg_mask = compute_foreground_mask(ldr_img)
    print("Adjust the trackbar to blur the background while keeping the foreground subject in focus.")
    print("Press 'q' or 'ESC' to exit.")

    window_sized = False
    last_pos = None
    comparison_canvas = None

    while True:
        pos = cv2.getTrackbarPos("Background Blur", window_name)

        # Re-render only when the trackbar actually moves; the Gaussian blur at full
        # render resolution is too slow to redo on every idle 30ms polling tick.
        if pos != last_pos:
            hdr_focused = apply_background_blur(hdr_img, fg_mask, pos)
            ldr_focused = apply_background_blur(ldr_img, fg_mask, pos)

            hdr_clipped = np.clip(hdr_focused, 0.0, 1.0)
            ldr_clipped = np.clip(ldr_focused, 0.0, 1.0)

            comparison_canvas_float = np.hstack((ldr_clipped, hdr_clipped))
            comparison_canvas = (comparison_canvas_float * 255.0).astype(np.uint8)

            h, w, _ = ldr_clipped.shape
            cv2.putText(comparison_canvas, "LDR Pipeline (8-bit)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(comparison_canvas, "Your 16-bit Linear Pipeline", (w + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(comparison_canvas, f"Background Blur: {pos}%", (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

            comparison_canvas = fit_to_max_size(comparison_canvas)
            if not window_sized:
                disp_h, disp_w = comparison_canvas.shape[:2]
                cv2.resizeWindow(window_name, disp_w, disp_h)
                window_sized = True

            last_pos = pos

        cv2.imshow(window_name, comparison_canvas)

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyWindow(window_name)

if __name__ == "__main__":
    print("Loading data arrays...")
    hdr_data, ldr_data = load_images()

    # Save the static 2x3 exposure comparison grid (LDR row, HDR row)
    save_demo_1_exposure_grid(scene, num, hdr_data, ldr_data)

    # Run the interactive scripts
    run_demo_1_exposure(hdr_data, ldr_data)
    run_demo_2_white_balance(hdr_data, ldr_data)
    run_demo_3_background_focus(hdr_data, ldr_data)
    print("\nEvaluation script closed cleanly.")