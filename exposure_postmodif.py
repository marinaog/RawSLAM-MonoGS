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
num = "02073"
HDR_IMAGE_PATH = f"comparison_results/{scene}/{scene}_raw_l1reinhard_logexp/raw/{num}.png"  # Or 16-bit .png
LDR_IMAGE_PATH = f"comparison_results/{scene}/{scene}_srgb_l1reinhard_logexp/{num}.png"  # Standard 8-bit image
# ==========================================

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
    cv2.namedWindow(window_name)
    
    # Trackbar value of 50 will represent "neutral" exposure (multiplier = 1.0)
    cv2.createTrackbar("Exposure", window_name, 50, 100, lambda x: None)

    print("\n--- Running Demo 1 ---")
    print("Adjust the trackbar to change exposure. Press 'q' or 'ESC' to move to Demo 2.")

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

        cv2.imshow(window_name, comparison_canvas)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q') or key == 27:
            break

    cv2.destroyWindow(window_name)

def save_demo_1_exposure_grid(scene, num, hdr_img, ldr_img, output_dir="visualizations", exposures=(0.25, 1.0, 2.0, 4.0, 6.0)):
    name = f"{scene}_{num}_{len(exposures)}exposures.png"
    os.makedirs(output_dir, exist_ok=True)

    fig, axes = plt.subplots(2, len(exposures), figsize=(5 * len(exposures), 8))

    for col, multiplier in enumerate(exposures):
        # Same exposure transform as run_demo_1_exposure: linear multiply + clip
        ldr_exposed = np.clip(ldr_img * multiplier, 0.0, 1.0)
        hdr_exposed = np.clip(hdr_img * multiplier, 0.0, 1.0)

        axes[0, col].imshow(cv2.cvtColor(ldr_exposed, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"LDR (8-bit)\nExposure: {multiplier:.2f}x")
        axes[0, col].axis("off")

        axes[1, col].imshow(cv2.cvtColor(hdr_exposed, cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"HDR (16-bit linear)\nExposure: {multiplier:.2f}x")
        axes[1, col].axis("off")

    fig.suptitle("Demo 1: Exposure Comparison (LDR vs HDR)", fontsize=16)
    fig.tight_layout()

    out_path = os.path.join(output_dir, name)
    fig.savefig(out_path, dpi=150)
    print("Saved exposure comparison grid to", out_path)
    plt.close(fig)
    print(f"Saved exposure comparison grid to {out_path}")
    return out_path

def run_demo_2_tonemaps(hdr_img):
    window_name = "Demo 2: Downstream Multi-Aesthetics from Single HDR Render"
    cv2.namedWindow(window_name)
    
    # 1. Scientific Neutral View (Linear with standard sRGB gamma mapping)
    neutral = np.clip(np.power(hdr_img, 1.0 / 2.2), 0.0, 1.0)
    
    # 2. Heavy Local Tonemapping (Reinhard operator)
    tonemap_reinhard = cv2.createTonemapReinhard(intensity=0.0, light_adapt=1.0, color_adapt=0.0)
    reinhard_out = tonemap_reinhard.process(hdr_img.copy())
    reinhard_out = np.clip(reinhard_out, 0.0, 1.0)
    
    # 3. Night-Vision/Shadow Booster (Aggressive low-light extraction gamma curve)
    shadow_boost = np.clip(np.power(hdr_img, 1.0 / 4.5), 0.0, 1.0)

    # Convert all three images to 8-bit before drawing text
    neutral_8bit = (neutral * 255.0).astype(np.uint8)
    reinhard_8bit = (reinhard_out * 255.0).astype(np.uint8)
    shadow_boost_8bit = (shadow_boost * 255.0).astype(np.uint8)

    # Label the 8-bit outputs
    cv2.putText(neutral_8bit, "Aesthetic A: Scientific Linear", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(reinhard_8bit, "Aesthetic B: Tone-Mapped (Reinhard)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(shadow_boost_8bit, "Aesthetic C: Aggressive Shadow Booster", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Stack the 8-bit versions side-by-side
    gallery_canvas = np.hstack((neutral_8bit, reinhard_8bit, shadow_boost_8bit))

    print("\n--- Running Demo 2 ---")
    print("Displaying aesthetics panel. Press any key to exit.")
    
    while True:
        cv2.imshow(window_name, gallery_canvas)
        key = cv2.waitKey(30) & 0xFF
        if key != 255:  # Any key press exits
            break
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Loading data arrays...")
    hdr_data, ldr_data = load_images()

    # Save the static 2x3 exposure comparison grid (LDR row, HDR row)
    save_demo_1_exposure_grid(scene, num, hdr_data, ldr_data)

    # Run the interactive scripts
    run_demo_1_exposure(hdr_data, ldr_data)
    run_demo_2_tonemaps(hdr_data)
    print("\nEvaluation script closed cleanly.")