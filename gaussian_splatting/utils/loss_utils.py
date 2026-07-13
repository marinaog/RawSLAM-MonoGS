#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from math import exp

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.autograd import Variable


def l1_loss(network_output, gt):
    return torch.abs((network_output - gt)).mean()


def l1_loss_weight(network_output, gt):
    image = gt.detach().cpu().numpy().transpose((1, 2, 0))
    rgb_raw_gray = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])
    sobelx = cv2.Sobel(rgb_raw_gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(rgb_raw_gray, cv2.CV_64F, 0, 1, ksize=5)
    sobel_merge = np.sqrt(sobelx * sobelx + sobely * sobely) + 1e-10
    sobel_merge = np.exp(sobel_merge)
    sobel_merge /= np.max(sobel_merge)
    sobel_merge = torch.from_numpy(sobel_merge)[None, ...].to(gt.device)

    return torch.abs((network_output - gt) * sobel_merge).mean()

def l2_loss_weight(network_output, gt):
    W = 1.0 / (gt + 1e-2)
    return ((network_output - gt) ** 2 * 0.5 * W).mean()

def reinhard_tonemap(x):
    return x / (1.0 + x)

def l1_reinhard_loss(render, gt):
    return torch.abs(reinhard_tonemap(render) - reinhard_tonemap(gt)).mean()

def perceptual_hdr_loss(render, gt):
    render_perceptual = torch.pow(torch.clamp(render, min=1e-5), 1.0 / 2.2)
    gt_perceptual = torch.pow(torch.clamp(gt, min=1e-5), 1.0 / 2.2)
    return torch.abs(render_perceptual - gt_perceptual).mean()

def compute_robust_local_weights(grad_mag, kernel_size=21, floor=0.1):
    padding = kernel_size // 2
    
    # 1. Compute the local average gradient energy (smoother, larger window)
    local_mean = F.avg_pool2d(grad_mag, kernel_size=kernel_size, stride=1, padding=padding)
    
    # 2. Get the global mean to serve as a baseline stabilizer
    alpha = 0.02 #grad_mag.mean() + 1e-6 #global_mean
    
    # 3. Normalize using a stabilized denominator
    # Adding global_mean ensures that if local_mean goes to 0, 
    # the denominator stays grounded, completely stopping noise amplification.
    normalized_grad = grad_mag / (local_mean + alpha)
    
    # 4. Clean clamping instead of tanh
    # Real edges will scale cleanly, flat areas stay at 0.0
    grad_weight = torch.clamp(normalized_grad, 0.0, 1.0) + floor
    
    return grad_weight.detach()

def compute_stat_threshold_weights(grad_mag, floor=0.1, edge_beta=5.0):
    mean = grad_mag.mean()
    std = grad_mag.std() + 1e-6
    threshold = mean + 1.5 * std
    edge_signal = torch.sigmoid(edge_beta * (grad_mag - threshold) / std)
    return (edge_signal + floor).detach()

def l2_loss(network_output, gt):
    return ((network_output - gt) ** 2).mean()

def log_l2_loss(render, gt, eps=1e-3):
    return (0.5 * (torch.log(render + eps) - torch.log(gt + eps)) ** 2).mean()

def l1_rawnerf_loss(rgb_render_clip, gt, mask=None, eps=1e-2):
    """
    Reweighted L1 loss based on the gradient of the log tonemapping curve.
    This effectively penalizes relative error rather than absolute error.
    """
    # 1. Comparison in linear space
    resid_sq = (rgb_render_clip - gt)

    # 2. Scaling by the gradient of the log curve: 1 / (x + eps)
    # We detach the denominator so it acts as a fixed weight per pixel
    scaling_grad = 1.0 / (rgb_render_clip.detach() + eps)

    loss = abs(resid_sq * scaling_grad)

    if mask is not None:
        return loss[mask].mean()
    return loss.mean()

def rawnerf_loss(rgb_render_clip, gt, mask=None, eps=1e-2):
    """
    Reweighted L2 loss based on the gradient of the log tonemapping curve.
    This effectively penalizes relative error rather than absolute error.
    """
    # 1. Comparison in linear space
    resid_sq = (rgb_render_clip - gt) ** 2

    # 2. Scaling by the gradient of the log curve: 1 / (x + eps)
    # We detach the denominator so it acts as a fixed weight per pixel
    scaling_grad = 1.0 / (rgb_render_clip.detach() + eps)

    loss = resid_sq * (scaling_grad ** 2)

    if mask is not None:
        return loss[mask].mean()
    return loss.mean()

def gaussian(window_size, sigma):
    gauss = torch.Tensor(
        [
            exp(-((x - window_size // 2) ** 2) / float(2 * sigma**2))
            for x in range(window_size)
        ]
    )
    return gauss / gauss.sum()


def create_window(window_size, channel):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = Variable(
        _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    )
    return window


def ssim(img1, img2, window_size=11, size_average=True):
    channel = img1.size(-3)
    window = create_window(window_size, channel)

    if img1.is_cuda:
        window = window.cuda(img1.get_device())
    window = window.type_as(img1)

    return _ssim(img1, img2, window, window_size, channel, size_average)


def _ssim(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    )
    sigma2_sq = (
        F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    )
    sigma12 = (
        F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel)
        - mu1_mu2
    )

    C1 = 0.01**2
    C2 = 0.03**2

    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
        (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    )

    if size_average:
        return ssim_map.mean()
    else:
        return ssim_map.mean(1).mean(1).mean(1)
