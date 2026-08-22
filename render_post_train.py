import torch
import os
import json
import numpy as np
import cv2
from tqdm import tqdm
from munch import munchify
from pathlib import Path

# --- Project Imports ---
import utils.color_mlp_arch
from utils.config_utils import load_config
from utils.dataset import load_dataset
from gaussian_splatting.scene.gaussian_model import GaussianModel
from gaussian_splatting.gaussian_renderer import render
from utils.camera_utils import Camera
from gaussian_splatting.utils.graphics_utils import getProjectionMatrix2

# --- Correct import for your specific raw2normal function ---
from utils.eval_utils_posteval import raw2normal
from best import CONFIGS, DATASETS_DIR, find_best_run, suffix_for_run_index

def main(scene, rawnum, ldrnum, baseline, short_range=None, single=False):
    if rawnum is None:
        rawnum=""
    if ldrnum is None:
        ldrnum=""
    short_prefix = f"short_{short_range[0]}_{short_range[1]}" if short_range else ""
    paths = [
        f"results/datasets_rawslam/{scene}/{short_prefix}{scene}_{CONFIGS['raw']}{rawnum}",
        f"results/datasets_rawslam/{scene}/{short_prefix}{scene}_{CONFIGS['srgb']}{ldrnum}",
    #    f"results/datasets_rawslam/{scene}/{scene}_{CONFIGS['baseline']}{baseline}",
    ]
    # slam.py names short-run dirs "short_{start}_{end}{scene}_..." (slam.py:311),
    # not "short_{scene}_...", so that prefix must be reconstructed here too.
    #paths = [
     #   f"results/datasets_rawslam/{scene}/{short_prefix}{scene}_raw_l1reinhard_logexp_max_grad_weight_ssimTrue_2",
      #  f"results/datasets_rawslam/{scene}/{short_prefix}{scene}_srgb_l1reinhard_logexp_max_grad_weight_3",
#        f"results/datasets_rawslam/{scene}/{short_prefix}{scene}_srgb_l1",
    #]
    scene_base = scene
    output_base = Path(f"comparison_results/{scene}")
    num_frames_to_save = 15
    

    # 1. Identify frames to render
    if single:
        # Use only the raw run's own keyframes, without intersecting against srgb.
        raw_path = None
        for p in paths:
            print(p)
            result_config_path = os.path.join(p, "config.yml")
            config = load_config(result_config_path if os.path.exists(result_config_path) else f"configs/rgbd/rawslam/{scene_base}.yaml")
            if config.get("Dataset", {}).get("raw", False):
                raw_path = p
                break
        if raw_path is None:
            print(f"No raw path found among {paths}, aborting")
            return
        traj_path = os.path.join(raw_path, "plot/trj_final.json")
        if not os.path.exists(traj_path):
            print(f"Missing trajectory file, aborting: {traj_path}")
            return
        with open(traj_path, 'r') as f:
            common_ids = set(json.load(f)['trj_id'])
    else:
        common_ids = None
        for p in paths:
            traj_path = os.path.join(p, "plot/trj_final.json")
            if not os.path.exists(traj_path):
                print(f"Missing trajectory file, skipping: {traj_path}")
                continue
            with open(traj_path, 'r') as f:
                data = json.load(f)
                ids = set(data['trj_id'])
                common_ids = ids if common_ids is None else common_ids.intersection(ids)

    if not common_ids:
        print(f"No keyframes found for scene '{scene}', aborting: {paths}")
        return
    kf_list = sorted(list(common_ids))
    indices = np.unique(np.linspace(0, len(kf_list) - 1, num_frames_to_save, dtype=int))
    kf_to_save = [kf_list[i] for i in indices]

    gt_dir = output_base / "gt"
    gt_dir.mkdir(parents=True, exist_ok=True)
    gt_saved = False
    path_is_raw = {}

    for path in paths:
        cfg_name = os.path.basename(path)
        result_config_path = os.path.join(path, "config.yml")
        config = load_config(result_config_path if os.path.exists(result_config_path) else f"configs/rgbd/rawslam/{scene_base}.yaml")
        is_raw = config.get("Dataset", {}).get("raw", False)
        path_is_raw[path] = is_raw
        save_dir = output_base / cfg_name
        if is_raw:
            raw_save_dir = save_dir / "raw"
            srgb_save_dir = save_dir / "srgb"
            raw_save_dir.mkdir(parents=True, exist_ok=True)
            srgb_save_dir.mkdir(parents=True, exist_ok=True)
        else:
            save_dir.mkdir(parents=True, exist_ok=True)

        actual_use_mlp = config.get("pipeline_params", {}).get("use_mlp", False) and "mlp_opt_params" in config
        actual_use_logexp = config.get("pipeline_params", {}).get("use_logexp", False)

        gaussians = GaussianModel(sh_degree=config["model_params"]["sh_degree"], config=config, raw=is_raw, use_mlp=actual_use_mlp, use_logexp=actual_use_logexp)
        gaussians.load_ply(os.path.join(path, "point_cloud/final/point_cloud.ply"))

        if actual_use_mlp:
            gaussians.load_mlp_weights(path)
            gaussians.color_mlp = gaussians.color_mlp.to("cuda:0")

        dataset = load_dataset(munchify(config["model_params"]), munchify(config["model_params"]).source_path, config=config)
        background = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda:0")
        proj_matrix = getProjectionMatrix2(znear=0.01, zfar=100.0, fx=dataset.fx, fy=dataset.fy,
                                          cx=dataset.cx, cy=dataset.cy, W=dataset.width, H=dataset.height).transpose(0, 1).cuda()

        with open(os.path.join(path, "plot/trj_final.json"), 'r') as f:
            traj_data = json.load(f)

        # Ground truth is only saved once, from the srgb (non-raw) config's dataset,
        # since that's the camera's true sRGB output rather than a raw2normal approximation.
        # The dataset's color_paths are named after the actual capture frame number from
        # groundtruth.txt (fid + the sequence's first frame number), not the plain fid used
        # for the render filenames, so we take the filename straight from color_paths.
        if not is_raw and not gt_saved:
            print(f"Saving ground truth for: {scene_base}")
            for fid in kf_to_save:
                gt_image, _, _ = dataset[fid]
                gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
                gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
                frame_name = os.path.splitext(os.path.basename(dataset.color_paths[fid]))[0]
                cv2.imwrite(str(gt_dir / f"{frame_name}.png"), gt)
            gt_saved = True

        alpha_threshold = 1.0 / 65535.0 if is_raw else 1.0 / 255.0
        print(f"Rendering: {cfg_name}")
        for fid in tqdm(kf_to_save):
            if fid in traj_data['trj_id']:
                idx = traj_data['trj_id'].index(fid)
                pose = np.linalg.inv(np.array(traj_data['trj_est'][idx]))
                cam = Camera.init_from_dataset(dataset, fid, proj_matrix, postproc=True, pose=pose)
            else:
                # fid wasn't chosen as a keyframe by this run (e.g. it came from
                # another path's keyframes under single=True), so there's no
                # SLAM-estimated pose for it here. Fall back to the dataset's own
                # ground-truth pose, which is in the same coordinate frame.
                cam = Camera.init_from_dataset(dataset, fid, proj_matrix, postproc=False)
            cam.update_RT(cam.R_gt, cam.T_gt)

            if actual_use_mlp:
                num_pts = gaussians.get_xyz.shape[0]
                b_i = gaussians._features_dc.detach().reshape(num_pts, 3).to("cuda:0")
                f_i = gaussians._features_rest.detach().reshape(num_pts, -1).to("cuda:0")
                xyz = gaussians.get_xyz.detach().to("cuda:0")
                c_center = cam.camera_center
                c_center = torch.tensor(c_center, device="cuda:0", dtype=torch.float32) if not isinstance(c_center, torch.Tensor) else c_center.to("cuda:0").float()

                dir_pp = (xyz - c_center)
                v = (dir_pp / (dir_pp.norm(dim=1, keepdim=True) + 1e-6)).reshape(num_pts, 3).to("cuda:0")

                if hasattr(gaussians.color_mlp, 'final_bias'):
                    gaussians.color_mlp.final_bias = gaussians.color_mlp.final_bias.to("cuda:0")

                with torch.no_grad():
                    f_i = (b_i, f_i)
                    colors_to_pass = gaussians.color_mlp(f_i, v)

                out = render(cam, gaussians, munchify(config["pipeline_params"]), background, colors_precomp=colors_to_pass, alpha_threshold=alpha_threshold)
            else:
                out = render(cam, gaussians, munchify(config["pipeline_params"]), background, alpha_threshold=alpha_threshold)

            rendering = out["render"]
            image = torch.clamp(rendering, 0.0, 1.0)

            # --- REPLICATING YOUR TRAINING eval_rendering LOGIC EXACTLY ---
            if is_raw:
                pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 65535).astype(np.uint16)

                # 16-bit HDR raw version (same as renders_raw in eval_rendering)
                pred_raw = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(raw_save_dir / f"{fid:05d}.png"), pred_raw)

                # 8-bit tonemapped sRGB version (same as renders in eval_rendering)
                final_img = (raw2normal(pred.astype(np.uint16)) * 255).astype(np.uint8)
                final_img = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
                cv2.imwrite(str(srgb_save_dir / f"{fid:05d}.png"), final_img)
            else:
                final_img = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
                final_img = cv2.cvtColor(final_img, cv2.COLOR_BGR2RGB)
                cv2.imwrite(str(save_dir / f"{fid:05d}.png"), final_img)

    # 3. Grid Generation
    grid_dir = output_base 
    grid_dir.mkdir(exist_ok=True)
    for fid in kf_to_save:
        imgs = []
        for p in paths:
            f_n = os.path.basename(p)
            p_is_raw = path_is_raw[p]
            img_p = (output_base / f_n / "srgb" if p_is_raw else output_base / f_n) / f"{fid:05d}.png"
            if img_p.exists():
                tmp = cv2.imread(str(img_p))
                cv2.putText(tmp, f_n, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                imgs.append(tmp)
        if len(imgs) == len(paths):
            cv2.imwrite(str(grid_dir / f"grid_{fid:05d}.png"), np.hstack(imgs))

if __name__ == "__main__":
    scenes = [
        "bottles", "boxes", "cabin", "candles", "christmas",
        "coat_rack", "coffee", "kitchen", "nerdy_robot", "small_city",
    ]
    main("christmas", None, None, 0, short_range=(901, 1006), single=False)
    #for scene in scenes:
    #    scene_dir = DATASETS_DIR / scene
    #    suffixes = {}
    #    missing = []
    #    for label, base_config in CONFIGS.items():
    #        best = find_best_run(scene, base_config, scene_dir)
    #        if best is None:
    #            missing.append(label)
    #            continue
    #        run_index, _ = best
    #        suffixes[label] = suffix_for_run_index(run_index)
#
    #    if missing:
    #        print(f"Skipping {scene}: no runs found for {missing}")
    #        continue
#
    #    main(scene, suffixes["raw"], suffixes["srgb"], suffixes["baseline"])