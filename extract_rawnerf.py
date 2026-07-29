import os
import cv2
import rawpy
import cv2
from tqdm import tqdm
import numpy as np
import yaml

from utils.colmap_utils import camera_to_calibration, read_cameras_binary
from utils.raw_tonemap import raw2normal

def load_raw_image(file_path, width, height):
    """
    Load a 16-bit raw grayscale image and return it as a NumPy array.
    """
    with open(file_path, "rb") as f:
        raw_data = np.fromfile(f, dtype=np.uint16)
    if raw_data.shape[0] != height * width:
        print("Raw data shape:", raw_data.shape, "Expected shape:", height * width, "Frame", file_path)
    else:
        image = raw_data.reshape((height, width))
        return image


def process_RAW(frame, raw_file, srgb_folder, raw_folder, green, linear, bright = 1, width=1920, height=1080, bayer_pattern=cv2.COLOR_BAYER_GR2BGR):
    output_raw_path = os.path.join(raw_folder, str(frame) + '.png')
    output_ldr_path = os.path.join(srgb_folder, str(frame) + '.png')

    # RawNeRF paper steps 1-6: linear, demosaiced, white-balanced, color-corrected
    # data (rawpy's own demosaic + camera color matrix, via gamma=(1,0)/no_auto_bright).
    # This is what trains RawNeRF directly (raw_linear_sRGB), and also the shared
    # linear basis for the displayable sRGB image derived below.
    with rawpy.imread(raw_file) as raw:
        linear_raw = raw.postprocess(
                    use_camera_wb=True,  # Use white balance from metadata
                    output_color=rawpy.ColorSpace.sRGB,  # Convert to sRGB color space
                    gamma=(1.0, 0.0),  # Linear — no gamma curve
                    no_auto_bright=True,  # Do not apply automatic brightness adjustments
                    output_bps=16,  # Output 16-bit per channel
                    bright = bright,
                )

        # Steps 7-9: exposure-normalize by the p=97th percentile, clip to [0,1],
        # apply the sRGB gamma curve. Percentile normalization is invariant to the
        # `bright` multiplier above (scaling the input scales its percentile by the
        # same factor), so this needs no per-scene exposure guessing.
        normal = raw2normal(linear_raw.astype(np.float32) / 65535.0)
        rgb_srgb = np.clip(normal * 255.0, 0, 255).astype(np.uint8)
        cv2.imwrite(output_ldr_path, cv2.cvtColor(rgb_srgb, cv2.COLOR_RGB2BGR))

        # Save the HDR raw image
        # If save RAW image as not green...
        if not green:
            if linear:
                raw_srgb = linear_raw
            else:
                raw_srgb = raw.postprocess(
                                    use_camera_wb=True,
                                    output_color=rawpy.ColorSpace.sRGB,
                                    gamma=(2.2, 0.0),
                                    no_auto_bright=True,
                                    output_bps=16,
                                    bright = bright,
                                )
            cv2.imwrite(output_raw_path, cv2.cvtColor(raw_srgb, cv2.COLOR_RGB2BGR))

    # If save RAW image as green...
    if green:
        # If it doesnt exist already
        if not os.path.isfile(output_raw_path):
            # 1. Process .dng RAW image
            raw_image = load_raw_image(raw_file, width, height)
            bgr_image = cv2.cvtColor(raw_image, bayer_pattern)

            # 2. Demosaic RAW image
            green_raw_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

            # 3. Save it with 16 bits
            cv2.imwrite(output_raw_path, cv2.cvtColor(green_raw_image, cv2.COLOR_RGB2BGR))


def testing_record(gt_lines, raw_folder, srgb_folder):
    # First frame
    first_frame = gt_lines[0].strip().split()[0]

    # The last line might be empty
    i = 0
    while True:
        line = gt_lines[-i-1]
        parts = line.strip().split()
        if len(parts) == 8:
            break
        else:
            print(f"#{i+1} last line of groundtruth.txt is empty")
            i += 1

    num_frames = int(parts[0]) - int(first_frame) + 1

    # Test RAW images
    raw_count = sum(1 for entry in os.listdir(raw_folder))

    raw_sample = cv2.imread(
        os.path.join(raw_folder, os.listdir(raw_folder)[0]), cv2.IMREAD_UNCHANGED
    )
    rgb_bit_depth = raw_sample.dtype.itemsize * 8

    if raw_count != num_frames:
        print(
            f"❌ Error:  Some RAW images haven't been converted. RAW images:({raw_count}) vs. recorded images in gt.txt: ({num_frames})"
        )
        print("Missing RGB images:")
        for i in range(int(first_frame), int(parts[0])+1):
            if not os.path.exists(os.path.join(raw_folder, f"{i}.png")):
                print(f"{i}.png missing")
    else:
        if rgb_bit_depth != 16:
            print(f"❌ Error: RGB images bit depth ({rgb_bit_depth}) is not 16 bits.")
        else:
            print(f"✅ RGB images are correct and 16 bits.")


    # Test sRGB images
    srgb_count = sum(1 for entry in os.listdir(srgb_folder))

    srgb_sample = cv2.imread(
        os.path.join(srgb_folder, os.listdir(srgb_folder)[0]), cv2.IMREAD_UNCHANGED
    )
    srgb_bit_depth = srgb_sample.dtype.itemsize * 8

    if srgb_count != num_frames:
        print(
            f"❌ Error: Some sRGB images haven't been converted. sRGB images: ({srgb_count}) vs. RAW images: ({num_frames})"
        )
        print("Missing sRGB images:")
        for i in range(int(first_frame), int(parts[0])+1):
            if not os.path.exists(os.path.join(srgb_folder, f"{i}.png")):
                print(f"{i}.png missing")
    else:
        if srgb_bit_depth != 8:
            print(f"❌ Error: sRGB images bit depth ({srgb_bit_depth}) is not 8 bits.")
        else:
            print(f"✅ sRGB images are correct and 8 bits.")


def write_calibration(main_folder):
    """
    Reads the shared camera intrinsics out of the COLMAP sparse reconstruction
    (sparse/0/cameras.bin) and writes them to calibration.yaml, in the same
    Intrinsics schema as datasets/rawslam/*/my_dataset.yaml, for copy-pasting
    into a training config's Dataset.Calibration block.
    """
    cameras_path = os.path.join(main_folder, "sparse", "0", "cameras.bin")
    if not os.path.isfile(cameras_path):
        print(f"No COLMAP reconstruction found at {cameras_path}, skipping calibration export")
        return

    cameras = read_cameras_binary(cameras_path)
    if len(cameras) != 1:
        print(f"⚠️  Expected a single shared COLMAP camera, found {len(cameras)}")
        return

    calibration = camera_to_calibration(next(iter(cameras.values())))

    calibration_path = os.path.join(main_folder, "calibration.yaml")
    with open(calibration_path, "w") as f:
        yaml.safe_dump({"Intrinsics": calibration}, f, sort_keys=False)

    print(f"📐 Wrote calibration to {calibration_path}")
    print(yaml.safe_dump({"Calibration": calibration}, sort_keys=False))


def main(scene):
    # Select dataset
    main_folder = r"datasets/rawnerf/scenes/"  # Change this to your dataset folder
    main_folder += scene
    bright = 30  # rawpy exposure multiplier for the RAW/linear (raw_linear_sRGB)
                 # training output only. no_auto_bright is deliberately off so that
                 # output stays radiometrically faithful across frames — this is a
                 # manual per-scene exposure knob for it. The derived sRGB output is
                 # exposure-normalized per-frame via raw2normal's percentile-based
                 # tonemapping (RawNeRF paper eq. 29), so it's invariant to this value.
    green = False # True for green RAW, False for color sRGB RAW
    linear = True # This should be always in linear

    # Create and load directories
    dng_folder = os.path.join(main_folder, "raw")
    print(dng_folder)

    srgb_folder = os.path.join(main_folder, "sRGB")
    if green:
        raw_folder = os.path.join(main_folder, "raw_green")
        print("🟢 Green RAW")
    else:
        if linear:
            raw_folder = os.path.join(main_folder, "raw_linear_sRGB")
            print("🌈 Non green RAW + linear")
        else:
            raw_folder = os.path.join(main_folder, "raw_sRGB")
            print("🌈 Non green RAW + linear")

    os.makedirs(raw_folder, exist_ok=True)
    os.makedirs(srgb_folder, exist_ok=True)

    dng_files = sorted(
        f for f in os.listdir(dng_folder) if f.lower().endswith('.dng')
    )
    if not dng_files:
        print(f"No .dng files found in {dng_folder}")
        return

    print("Extracting RAW and LDR images")
    for fname in tqdm(dng_files):
        frame = os.path.splitext(fname)[0]
        raw_file = os.path.join(dng_folder, fname)
        process_RAW(frame, raw_file, srgb_folder, raw_folder, green, linear, bright)

    write_calibration(main_folder)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Training script parameters")
    parser.add_argument("--scene", type=str)
    args = parser.parse_args()
    main(args.scene)