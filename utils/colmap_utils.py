import struct
from collections import namedtuple

Camera = namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = namedtuple("Image", ["id", "qvec", "tvec", "camera_id", "name"])

# COLMAP camera model_id -> (model_name, num_params)
CAMERA_MODELS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def qvec2rotmat(qvec):
    """COLMAP quaternions are stored as (qw, qx, qy, qz)."""
    w, x, y, z = qvec
    return [
        [1 - 2 * y**2 - 2 * z**2, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
        [2 * x * y + 2 * z * w, 1 - 2 * x**2 - 2 * z**2, 2 * y * z - 2 * x * w],
        [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x**2 - 2 * y**2],
    ]


def read_cameras_binary(path):
    """Read COLMAP's cameras.bin into {camera_id: Camera}."""
    cameras = {}
    with open(path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            camera_id, model_id, width, height = struct.unpack("<iiQQ", f.read(24))
            model_name, num_params = CAMERA_MODELS[model_id]
            params = struct.unpack("<" + "d" * num_params, f.read(8 * num_params))
            cameras[camera_id] = Camera(
                id=camera_id, model=model_name, width=width, height=height, params=params
            )
    return cameras


def read_images_binary(path):
    """Read COLMAP's images.bin into {image_id: Image}."""
    images = {}
    with open(path, "rb") as f:
        num_reg_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_reg_images):
            image_id = struct.unpack("<i", f.read(4))[0]
            qvec = struct.unpack("<dddd", f.read(32))
            tvec = struct.unpack("<ddd", f.read(24))
            camera_id = struct.unpack("<i", f.read(4))[0]
            name = ""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c.decode("utf-8")
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * num_points2d)  # (x, y, point3D_id) per 2D point, unused here
            images[image_id] = Image(
                id=image_id, qvec=qvec, tvec=tvec, camera_id=camera_id, name=name
            )
    return images


def camera_to_calibration(camera):
    """Convert a COLMAP Camera into the fx/fy/cx/cy/k1/k2/p1/p2/k3 schema used by MonoGS configs."""
    if camera.model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
        k3 = 0.0
        distorted = True
    elif camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params
        k1 = k2 = p1 = p2 = k3 = 0.0
        distorted = False
    elif camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        fx = fy = f
        k1 = k2 = p1 = p2 = k3 = 0.0
        distorted = False
    elif camera.model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = camera.params
        fx = fy = f
        k2 = p1 = p2 = k3 = 0.0
        distorted = True
    else:
        raise ValueError(
            f"Unsupported COLMAP camera model '{camera.model}' — add a case to "
            "camera_to_calibration() in utils/colmap_utils.py."
        )

    return {
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "k1": k1,
        "k2": k2,
        "p1": p1,
        "p2": p2,
        "k3": k3,
        "distorted": distorted,
        "width": camera.width,
        "height": camera.height,
    }
