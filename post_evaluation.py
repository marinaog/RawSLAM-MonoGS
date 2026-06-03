""""
This file was created by me to perform evaluation after SLAM, using the saved point cloud and estimated poses.
It uses both, raw and sRGB estimated poses, in order to be able to compare both resulting renders from the same camera poses.
"""""
import torch
from munch import munchify

from utils.config_utils import load_config
from utils.dataset import load_dataset
from utils.eval_utils import eval_rendering
from gaussian_splatting.scene.gaussian_model import GaussianModel
from utils.camera_utils import Camera
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
import os
import json
import numpy as np
from tqdm import tqdm
import argparse

import utils.color_mlp_arch

def _fix_mlp_feature_layout_if_needed(gaussians):
    """Post-eval compatibility fix for legacy saved MLP feature layouts."""
    if not getattr(gaussians, "use_mlp", False):
        return

    # Expected for MLP: _features_dc -> (N, 1, 3), _features_rest -> (N, 1, feat_len)
    f_dc = gaussians._features_dc
    if f_dc.ndim == 3 and f_dc.shape[1] != 1 and f_dc.shape[2] == 1:
        gaussians._features_dc = torch.nn.Parameter(
            f_dc.transpose(1, 2).contiguous().requires_grad_(True)
        )

    f_rest = gaussians._features_rest
    if f_rest.ndim == 3 and f_rest.shape[1] != 1 and f_rest.shape[2] == 1:
        gaussians._features_rest = torch.nn.Parameter(
            f_rest.transpose(1, 2).contiguous().requires_grad_(True)
        )

def _get_model_root_from_ply(ply_path):
    # .../<run_dir>/point_cloud/final/point_cloud.ply -> .../<run_dir>
    return os.path.dirname(os.path.dirname(os.path.dirname(ply_path)))

def analyze_name(name, mlp=False):
    if mlp:
        scene, ros, _, _ = name.split("_")
        raw = True
    else:
        scene, ros, _ = name.split("_")
        raw = ros =="raw"
    return scene, raw

def save_rendering_result_txt(rendering_result, save_dir):
    txt_path = os.path.join(save_dir, "rendering_result.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for metric_name, metric_value in rendering_result.items():
            f.write(f"{metric_name}: {metric_value}\n")
    print(f"Saved rendering metrics to {txt_path}")

def main(args):
    # Access arguments from args.<name>
    name = args.scene
    name_split = name.split("_")
    if name_split[-1] == "l1" or name_split[-1] == "l2":
        scene, raw = analyze_name(name)
        run_num = 1
        shorter_name = name
    elif name_split[-1] == "mlp":
        scene, raw = analyze_name(name, mlp=True)
        run_num = 1
        shorter_name = name
    else:
        run_num = name_split[-1]
        shorter_name = "_".join(name.split("_")[:-1])
        if "mlp" == name_split[-2]:
            scene, raw = analyze_name(shorter_name, mlp=True)
        else:
            scene, raw = analyze_name(shorter_name)
    print("raw:", raw, "runnum", run_num)



    pathresults = f"results/datasets_rawslam/{scene}/"+name

    # Paths
    ply_path = pathresults + f"/point_cloud/final/point_cloud.ply"
    config_path = f"configs/rgbd/rawslam/{scene}/{shorter_name}.yaml"
    est_pose_path = pathresults + f"/plot/trj_final.json"
    save_dir = pathresults


    # Load config and dataset RAW
    config = load_config(config_path)
    config["Dataset"]["type"] = "rawslam"
    pipeline_params = munchify(config["pipeline_params"])
    model_params = munchify(config["model_params"])
    dataset = load_dataset(model_params, model_params.source_path, config=config)
    background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")
    print('len(dataset)',len(dataset))

    # Load pointcloud and gaussians RAW
    opt_params = munchify(config["opt_params"])
    use_mlp = (
        config.get("pipeline_params", {}).get("use_mlp", False)
        and "mlp_opt_params" in config
    )
    gaussians = GaussianModel(
        model_params.sh_degree,
        config=config,
        raw=config["Dataset"].get("raw", False),
        use_mlp=use_mlp,
    )
    gaussians.load_ply(ply_path)
    if use_mlp:
        _fix_mlp_feature_layout_if_needed(gaussians)
        gaussians.load_mlp_weights(_get_model_root_from_ply(ply_path))
    projection_matrix = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=dataset.fx, fy=dataset.fy,
                                            cx=dataset.cx, cy=dataset.cy, W=dataset.width, H=dataset.height).transpose(0, 1)
    projection_matrix = projection_matrix.to(device="cuda")


    # Pick keyframes to save that are common to RAW and sRGB
    with open(est_pose_path, 'r') as f:
        data = json.load(f)
    kf_indices = data['trj_id']
    trj_est = data['trj_est']

    # Load estimated poses RAW
    print("Loading raw estimated poses...")
    cameras = {}
    for i in tqdm(kf_indices):
        index_of_frame = kf_indices.index(i)
        est_pose = np.linalg.inv(np.array(trj_est[index_of_frame]))
        viewpoint = Camera.init_from_dataset(dataset, i, projection_matrix, postproc = True, pose = est_pose)
        viewpoint.update_RT(viewpoint.R_gt, viewpoint.T_gt)
        viewpoint.compute_grad_mask(config)
        cameras[i] = viewpoint


    # Evaluate RAW
    print("Evaluating raw poses...")
    rendering_result = eval_rendering(
                    cameras,
                    gaussians,
                    dataset,
                    save_dir,
                    pipeline_params,
                    background,
                    kf_indices= kf_indices,
                    iteration="final",
                    raw=raw)
    save_rendering_result_txt(rendering_result, save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation with specified settings.")
    parser.add_argument("--scene", type=str, default="candles_srgb_l1_2",
                        help="Scene name (e.g., candles, boxes, cabin, etc.)")

    args = parser.parse_args()
    main(args)
