import json
import os


import cv2
import evo
import numpy as np
import torch
from evo.core import metrics, trajectory
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D
from evo.tools import plot
from evo.tools.plot import PlotMode
from evo.tools.settings import SETTINGS
from matplotlib import pyplot as plt
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from tqdm import tqdm
import wandb
from gaussian_splatting.gaussian_renderer import render
from gaussian_splatting.utils.image_utils import psnr, psnr_mu
from gaussian_splatting.utils.loss_utils import ssim
from gaussian_splatting.utils.system_utils import mkdir_p
from utils.logging_utils import Log
from utils.raw_tonemap import raw2normal as _raw2normal
from pathlib import Path
from PIL import Image


def evaluate_evo(poses_gt, poses_est, plot_dir, label, monocular=False):
    ## Plot
    traj_ref = PosePath3D(poses_se3=poses_gt)
    traj_est = PosePath3D(poses_se3=poses_est)
    traj_est_aligned = trajectory.align_trajectory(
        traj_est, traj_ref, correct_scale=monocular
    )

    ## RMSE
    pose_relation = metrics.PoseRelation.translation_part
    data = (traj_ref, traj_est_aligned)
    ape_metric = metrics.APE(pose_relation)
    ape_metric.process_data(data)
    ape_stat = ape_metric.get_statistic(metrics.StatisticsType.rmse)
    ape_stats = ape_metric.get_all_statistics()
    Log("RMSE ATE [m]", ape_stat, tag="Eval")


    if label == "final":
        print("label should be final but it is ", label)
        with open(
            os.path.join(plot_dir, "stats_{}.json".format(str(label))),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(ape_stats, f, indent=4)

        plot_mode = evo.tools.plot.PlotMode.xy
        fig = plt.figure()
        ax = evo.tools.plot.prepare_axis(fig, plot_mode)
        ax.set_title(f"ATE RMSE: {ape_stat}")
        evo.tools.plot.traj(ax, plot_mode, traj_ref, "--", "gray", "gt")
        evo.tools.plot.traj_colormap(
            ax,
            traj_est_aligned,
            ape_metric.error,
            plot_mode,
            min_map=ape_stats["min"],
            max_map=ape_stats["max"],
        )
        ax.legend()
        plt.savefig(os.path.join(plot_dir, "evo_2dplot_{}.png".format(str(label))), dpi=90)

    return ape_stat


def eval_ate(frames, kf_ids, save_dir, iterations, final=False, monocular=False):
    trj_data = dict()
    latest_frame_idx = kf_ids[-1] + 2 if final else kf_ids[-1] + 1
    trj_id, trj_est, trj_gt = [], [], []
    trj_est_np, trj_gt_np = [], []

    def gen_pose_matrix(R, T):
        pose = np.eye(4)
        pose[0:3, 0:3] = R.cpu().numpy()
        pose[0:3, 3] = T.cpu().numpy()
        return pose

    for kf_id in kf_ids:
        kf = frames[kf_id]
        pose_est = np.linalg.inv(gen_pose_matrix(kf.R, kf.T))
        pose_gt = np.linalg.inv(gen_pose_matrix(kf.R_gt, kf.T_gt))

        trj_id.append(frames[kf_id].uid)
        trj_est.append(pose_est.tolist())
        trj_gt.append(pose_gt.tolist())

        trj_est_np.append(pose_est)
        trj_gt_np.append(pose_gt)

    trj_data["trj_id"] = trj_id
    trj_data["trj_est"] = trj_est
    trj_data["trj_gt"] = trj_gt

    plot_dir = os.path.join(save_dir, "plot")
    mkdir_p(plot_dir)

    label_evo = "final" if final else "{:04}".format(iterations)
    with open(
        os.path.join(plot_dir, f"trj_{label_evo}.json"), "w", encoding="utf-8"
    ) as f:
        json.dump(trj_data, f, indent=4)

    ate = evaluate_evo(
        poses_gt=trj_gt_np,
        poses_est=trj_est_np,
        plot_dir=plot_dir,
        label=label_evo,
        monocular=monocular,
    )
    wandb.log({"frame_idx": latest_frame_idx, "ate": ate})
    return ate

def raw2normal(img, is_torch=False):
    return _raw2normal(img, percentile=97.0, is_torch=is_torch)

def eval_rendering(
    frames,
    gaussians,
    dataset,
    save_dir,
    pipe,
    background,
    kf_indices,
    iteration="final",
    raw=False,
):
    interval = 5
    saved_frame_idx = []
    # H-1: "or 'before_opt'" was always truthy (non-empty string), making else unreachable.
    end_idx = len(frames) - 1 if iteration in ("final", "before_opt") else iteration
    psnr_array, ssim_array, lpips_array = [], [], []
    depth_l1 = []

    #save_dir = Path(save_dir)

    #(save_dir / "renders").mkdir(parents=True, exist_ok=True)
    #(save_dir / "gt").mkdir(parents=True, exist_ok=True)

    print('Saving it ', save_dir)
    alpha_threshold = 1.0 / 65535.0 if raw else 1.0 / 255.0
    if raw:
        psnr_array_raw = []
       # (save_dir / "renders/renders_raw").mkdir(parents=True, exist_ok=True)
       # (save_dir / "renders/gt_raw").mkdir(parents=True, exist_ok=True)

    cal_lpips = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=True
    ).to("cuda")
    #s = 0
    #print(f'Saving every {int(len(kf_indices)/5)} frames')
    for idx in tqdm(range(0, end_idx, interval)):
        if idx in kf_indices:
            continue
        saved_frame_idx.append(idx)
        frame = frames[idx]
        gt_image, _, _ = dataset[idx]
        mask = gt_image > 0

        render_pkg = render(frame, gaussians, pipe, background, alpha_threshold=alpha_threshold)
        depth = render_pkg["depth"]
        opacity = render_pkg["opacity"]
        gt_depth = torch.from_numpy(frame.depth).to(depth.device)
        # H-3: Mask out invalid GT depth pixels (value == 0 means no measurement) and
        # low-opacity "hole" pixels where no/few Gaussians were rendered. depth is a
        # raw alpha-weighted accumulation, not opacity-normalized (see
        # gaussian_renderer.render), so it sits near 0 in holes even where gt_depth is
        # a real multi-meter reading -- without this, such holes inflate the metric by
        # meters per pixel. Same opacity > 0.95 threshold as
        # get_loss_tracking_rgbd/get_median_depth in utils/slam_utils.py.
        valid_depth_mask = (gt_depth > 0.01) & (opacity > 0.95).view(gt_depth.shape)
        if valid_depth_mask.any():
            dl1 = torch.abs(depth[valid_depth_mask] - gt_depth[valid_depth_mask]).mean()
        else:
            dl1 = torch.tensor(0.0)
        depth_l1.append(dl1.detach().cpu().float())

        rendering = render_pkg["render"]
        image = torch.clamp(rendering, 0.0, 1.0)

        if raw:
            gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 65535).astype(np.uint16)
            pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 65535).astype(
                np.uint16
            )

            # Compute PSNR in RAW (linear) space — valid metric for HDR reconstruction quality.
            psnr_raw_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
            psnr_array_raw.append(psnr_raw_score.item())
            # H-4/L-2: ssim_raw removed — SSIM is calibrated for gamma-encoded images and
            # produces perceptually meaningless numbers on linear HDR data.

            # Save RAW images
            gt_raw = cv2.cvtColor(gt, cv2.COLOR_RGB2BGR)
            pred_raw = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)

            # Convert RAW to sRGB for perceptual evaluation (PSNR-sRGB, SSIM, LPIPS)
            gt = (raw2normal(gt.astype(np.uint16)) * 255).astype(np.uint8)
            pred = (raw2normal(pred.astype(np.uint16)) * 255).astype(np.uint8)

            image = raw2normal(image, is_torch=True)
            gt_image = raw2normal(gt_image, is_torch=True)
            mask = gt_image > 0

        else:
            gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
            pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(
                np.uint8
            )
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)

        psnr_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
        ssim_score = ssim((image).unsqueeze(0), (gt_image).unsqueeze(0))
        lpips_score = cal_lpips((image).unsqueeze(0), (gt_image).unsqueeze(0))

        psnr_array.append(psnr_score.item())
        ssim_array.append(ssim_score.item())
        lpips_array.append(lpips_score.item())

    output = dict()
    output["mean_psnr"] = float(np.mean(psnr_array))
    output["mean_ssim"] = float(np.mean(ssim_array))
    output["mean_lpips"] = float(np.mean(lpips_array))
    output["depth_l1"] = float(np.mean(depth_l1))

    if raw:
        output["mean_psnr_raw"] = float(np.mean(psnr_array_raw))
        Log(
            f'depth_l1: {output["depth_l1"]}, mean psnr_raw: {output["mean_psnr_raw"]}, mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
            tag="Eval",
        )
    else:
        Log(
            f'depth_l1: {output["depth_l1"]}, mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
            tag="Eval",
        )

    return output


def eval_rendering_both(
    frames,
    gaussians,
    dataset,
    save_dir,
    pipe,
    background,
    kf_indices,
    iteration="final",
    raw=False,
    kf_ind_to_save = None
):
    interval = 5
    saved_frame_idx = []
    # H-1: "or 'before_opt'" was always truthy (non-empty string), making else unreachable.
    end_idx = len(frames) - 1 if iteration in ("final", "before_opt") else iteration
    psnr_array, ssim_array, lpips_array = [], [], []
    depth_l1 = []

    save_dir = Path(save_dir)

    (save_dir / "renders").mkdir(parents=True, exist_ok=True)
    (save_dir / "gt").mkdir(parents=True, exist_ok=True)

    print('Saving it ', save_dir)
    alpha_threshold = 1.0 / 65535.0 if raw else 1.0 / 255.0
    if raw:
        psnr_array_raw = []
        psnr_mu_array = []
        (save_dir / "renders/renders_raw").mkdir(parents=True, exist_ok=True)
        (save_dir / "renders/gt_raw").mkdir(parents=True, exist_ok=True)

    cal_lpips = LearnedPerceptualImagePatchSimilarity(
        net_type="alex", normalize=True
    ).to("cuda")
    # s = 0
    # print(f'Saving every {int(len(kf_indices)/5)} frames')
    for idx in tqdm(kf_indices):
        saved_frame_idx.append(idx)
        frame = frames[idx]
        gt_image, _, _ = dataset[idx]
        mask = gt_image > 0

        render_pkg = render(frame, gaussians, pipe, background, alpha_threshold=alpha_threshold)
        depth = render_pkg["depth"]
        opacity = render_pkg["opacity"]
        # depth is [1, H, W]; match that shape so the mask/subtraction broadcast correctly.
        gt_depth = torch.from_numpy(frame.depth).to(depth.device).unsqueeze(0)
        # H-3: Mask invalid GT depth pixels, and low-opacity "hole" pixels where no/few
        # Gaussians were rendered -- depth is a raw alpha-weighted accumulation, not
        # opacity-normalized, so it sits near 0 in holes even where gt_depth is a real
        # reading, which otherwise inflates the metric by meters per hole pixel. Same
        # opacity > 0.95 threshold as get_loss_tracking_rgbd/get_median_depth in
        # utils/slam_utils.py.
        valid_depth_mask = (gt_depth > 0.01) & (opacity > 0.95).view(gt_depth.shape)
        if valid_depth_mask.any():
            dl1 = torch.abs(depth[valid_depth_mask] - gt_depth[valid_depth_mask]).mean()
        else:
            dl1 = torch.tensor(0.0)
        depth_l1.append(dl1.detach().cpu().float())

        rendering = render_pkg["render"]
        image = torch.clamp(rendering, 0.0, 1.0)

        if raw:
            gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 65535).astype(np.uint16)
            pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 65535).astype(
                np.uint16
            )

            # Compute PSNR in RAW (linear) space.
            psnr_raw_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
            psnr_array_raw.append(psnr_raw_score.item())
            # H-4/L-2: ssim_raw removed — not a valid perceptual metric on linear HDR data.

            # PSNR-mu: mu-law tonemapped PSNR on the linear HDR values.
            psnr_mu_score = psnr_mu((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
            psnr_mu_array.append(psnr_mu_score.item())

            # Save RAW images
            gt_raw = cv2.cvtColor(gt, cv2.COLOR_RGB2BGR)
            pred_raw = cv2.cvtColor(pred, cv2.COLOR_RGB2BGR)

            # Convert RAW to sRGB for perceptual evaluation
            gt = (raw2normal(gt.astype(np.uint16)) * 255).astype(np.uint8)
            pred = (raw2normal(pred.astype(np.uint16)) * 255).astype(np.uint8)

            image = raw2normal(image, is_torch=True)
            gt_image = raw2normal(gt_image, is_torch=True)
            mask = gt_image > 0

        else:
            gt = (gt_image.cpu().numpy().transpose((1, 2, 0)) * 255).astype(np.uint8)
            pred = (image.detach().cpu().numpy().transpose((1, 2, 0)) * 255).astype(
                np.uint8
            )
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)
        if idx in kf_ind_to_save:
            if raw:
                cv2.imwrite(str(save_dir / "renders/renders_raw" / f'{idx:05d}.png'), pred_raw)
                cv2.imwrite(str(save_dir / "renders/gt_raw" / f'{idx:05d}.png'), gt_raw)

            cv2.imwrite(str(save_dir / "renders" / f'{idx:05d}.png'), pred)
            cv2.imwrite(str(save_dir / "gt" / f'{idx:05d}.png'), gt)

        psnr_score = psnr((image[mask]).unsqueeze(0), (gt_image[mask]).unsqueeze(0))
        ssim_score = ssim((image).unsqueeze(0), (gt_image).unsqueeze(0))
        lpips_score = cal_lpips((image).unsqueeze(0), (gt_image).unsqueeze(0))

        psnr_array.append(psnr_score.item())
        ssim_array.append(ssim_score.item())
        lpips_array.append(lpips_score.item())

    output = dict()
    output["mean_psnr"] = float(np.mean(psnr_array))
    output["mean_ssim"] = float(np.mean(ssim_array))
    output["mean_lpips"] = float(np.mean(lpips_array))
    output["depth_l1"] = float(np.mean(depth_l1))

    if raw:
        output["mean_psnr_raw"] = float(np.mean(psnr_array_raw))
        output["mean_psnr_mu"] = float(np.mean(psnr_mu_array))
        Log(
            f'depth_l1: {output["depth_l1"]}, mean psnr_raw: {output["mean_psnr_raw"]}, mean psnr_mu: {output["mean_psnr_mu"]}, mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
            tag="Eval",
        )
    else:
        Log(
            f'depth_l1: {output["depth_l1"]}, mean psnr: {output["mean_psnr"]}, ssim: {output["mean_ssim"]}, lpips: {output["mean_lpips"]}',
            tag="Eval",
        )


    psnr_save_dir = os.path.join(save_dir, "psnr", str(iteration))
    mkdir_p(psnr_save_dir)

    json.dump(
        output,
        open(os.path.join(psnr_save_dir, "final_result.json"), "w", encoding="utf-8"),
        indent=4,
    )
    return output

def save_gaussians(gaussians, name, iteration, final=False):
    if name is None:
        return
    if final:
        point_cloud_path = os.path.join(name, "point_cloud/final")
    else:
        point_cloud_path = os.path.join(
            name, "point_cloud/iteration_{}".format(str(iteration))
        )
    gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))