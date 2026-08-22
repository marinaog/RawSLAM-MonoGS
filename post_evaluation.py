""""
This file was created by me to perform evaluation after SLAM, using the saved point cloud and estimated poses.
It uses both, raw and sRGB estimated poses, in order to be able to compare both resulting renders from the same camera poses.
"""""
import torch
from munch import munchify

from utils.config_utils import load_config
from utils.dataset import load_dataset
from utils.eval_utils_posteval import eval_rendering_both
from gaussian_splatting.scene.gaussian_model import GaussianModel
from utils.camera_utils import Camera
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2
import os
import glob
import json
import sys
import numpy as np
from tqdm import tqdm
import argparse

import utils.color_mlp_arch

def _find_scene(name):
    # scene = name.split("_")[0] breaks for slam.py's short-run naming
    # ("short_{start}_{end}{scene}_..." -- see slam.py's save_dir_base, e.g.
    # "short_1063_1208candles_raw_..."), where the scene name isn't the first
    # underscore-delimited token. Look up the actual parent directory instead of
    # parsing the name.
    matches = glob.glob(f"results/datasets_rawslam/*/{name}")
    if len(matches) == 1:
        return os.path.basename(os.path.dirname(matches[0]))
    if len(matches) > 1:
        raise RuntimeError(f"Ambiguous run name '{name}': found under multiple scenes: {matches}")
    raise FileNotFoundError(f"No results/datasets_rawslam/<scene>/{name} directory found")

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

def save_rendering_result_txt(rendering_result, save_dir):
    txt_path = os.path.join(save_dir, "rendering_result.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        for metric_name, metric_value in rendering_result.items():
            f.write(f"{metric_name}: {metric_value}\n")
    print(f"Saved rendering metrics to {txt_path}")

def main(args):
    # Access arguments from args.<name>
    name = args.scene
    scene = _find_scene(name)

    pathresults = f"results/datasets_rawslam/{scene}/"+name

    # Paths
    ply_path = pathresults + f"/point_cloud/final/point_cloud.ply"
    # Use the config actually saved for this run (dumped at train time by slam.py)
    # instead of re-deriving a configs/rgbd/rawslam/{scene}/{name}.yaml path from the
    # experiment folder's name -- the folder name doesn't always match an existing
    # config filename (e.g. maxgradweight vs max_grad_weight, or a config that was
    # renamed/removed since), which made that lookup fail for otherwise-valid runs.
    config_path = pathresults + "/config.yml"
    est_pose_path = pathresults + f"/plot/trj_final.json"
    save_dir = pathresults

    # Fail fast and clearly for runs that never finished training (crashed/
    # interrupted before saving a final point cloud) -- common across a large
    # batch, and not worth the cost of loading the config/dataset first just to
    # hit a FileNotFoundError deep inside load_ply(). Exit code 2 lets callers
    # like run_al_posteval.py tell "nothing to evaluate" apart from real failures.
    if not os.path.exists(ply_path):
        print(f"No final point cloud at {ply_path} -- this run never finished training. Skipping.")
        sys.exit(2)
    if not os.path.exists(est_pose_path):
        print(f"No trajectory at {est_pose_path} -- this run never finished training. Skipping.")
        sys.exit(2)

    # Load config and dataset RAW
    config = load_config(config_path)
    config["Dataset"]["type"] = "rawslam"
    raw = config["Dataset"].get("raw", False)
    print("raw:", raw)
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
    use_logexp = config.get("pipeline_params", {}).get("use_logexp", False)
    gaussians = GaussianModel(
        model_params.sh_degree,
        config=config,
        raw=raw,
        use_mlp=use_mlp,
        use_logexp=use_logexp,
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
    # Sample a handful of frames (spread across the sequence) to save to disk as images.
    kf_ind_to_save = kf_indices[:: max(1, len(kf_indices) // 8)]
    print("Evaluating raw poses...")

    # This rerun only has poses for keyframes (a different, smaller sample than the
    # interval-sampled non-keyframe frames evaluated live during training), so its
    # recomputed mean_psnr/mean_ssim/mean_lpips are not directly comparable to the
    # numbers already saved from training. Don't clobber them: snapshot whatever is
    # already on disk before eval_rendering_both overwrites the file, then restore it
    # afterwards with only mean_psnr_mu added/updated on top.
    psnr_json_path = os.path.join(save_dir, "psnr", "after_opt", "final_result.json")
    original_metrics = None
    if os.path.exists(psnr_json_path):
        with open(psnr_json_path, "r", encoding="utf-8") as f:
            original_metrics = json.load(f)

    rendering_result = eval_rendering_both(
                    cameras,
                    gaussians,
                    dataset,
                    save_dir,
                    pipeline_params,
                    background,
                    kf_indices= kf_indices,
                    iteration="after_opt",
                    raw=raw,
                    kf_ind_to_save=kf_ind_to_save)
    save_rendering_result_txt(rendering_result, save_dir)

    if original_metrics is not None:
        # depth_l1 applies to every run (raw or sRGB); mean_psnr_mu only exists
        # for raw/HDR runs (see eval_rendering_both). Carry over whichever of
        # the two this run produced, on top of the original training-time metrics.
        backfilled = [k for k in ("mean_psnr_mu", "depth_l1") if k in rendering_result]
        for k in backfilled:
            original_metrics[k] = rendering_result[k]
        if backfilled:
            with open(psnr_json_path, "w", encoding="utf-8") as f:
                json.dump(original_metrics, f, indent=4)
            print(f"Preserved existing metrics in {psnr_json_path}; added {', '.join(backfilled)}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation with specified settings.")
    parser.add_argument("--scene", type=str, default="candles_srgb_l1_2",
                        help="Scene name (e.g., candles, boxes, cabin, etc.)")

    args = parser.parse_args()
    main(args)
