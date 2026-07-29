"""
Raw-to-sRGB tonemapping matching the RawNeRF paper's postprocessing pipeline
(Mildenhall et al. 2022, "NeRF in the Dark", eqs. 29-31):
  7. exposure-normalize by the p-th percentile (default p=97)
  8. clip to [0, 1]
  9. apply the sRGB gamma curve
Input is assumed to already be linear, demosaiced, white-balanced, and color-
corrected (steps 1-6) — e.g. rawpy's postprocess() output with gamma=(1,0).
"""

import numpy as np
import torch


def _srgb_gamma_numpy(x):
    gamma = 2.4
    slope = 12.92
    threshold = 0.04045 / slope
    low = x <= threshold
    out = np.empty_like(x)
    out[low] = x[low] * slope
    out[~low] = 1.055 * (x[~low] ** (1.0 / gamma)) - 0.055
    return out


def _srgb_gamma_torch(x):
    gamma = 2.4
    slope = 12.92
    threshold = 0.04045 / slope
    low = x <= threshold
    out = torch.empty_like(x)
    out[low] = x[low] * slope
    out[~low] = 1.055 * torch.pow(x[~low], 1.0 / gamma) - 0.055
    return out


def raw2normal(img, percentile=97.0, is_torch=False):
    if is_torch:
        white_level = torch.quantile(img, percentile / 100.0)
        img = torch.clamp(img / (white_level + 1e-6), 0.0, 1.0)
        return _srgb_gamma_torch(img)
    else:
        white_level = np.percentile(img, percentile)
        img = np.clip(img / (white_level + 1e-6), 0.0, 1.0)
        return _srgb_gamma_numpy(img)
