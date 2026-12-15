"""Differentiable losses for refining SMPL-X against semantic part labels.

Targets per pixel (see encode_targets): a visible body part (labelled skin or
footwear), BACKGROUND outside the dilated capture mask, or IGNORE (clothing,
hair, unknown labels and the mask's edge band). Clothing is never a target, so
loose garments cannot pull the body outward; the body may move freely under it.

The semantic loss compares blurred rendered part probabilities with blurred
targets at several scales. Blurring both sides gives gradients beyond the
silhouette edge without biasing edges outward.
"""
from __future__ import annotations

import numpy as np

from capture_processing.utils.smplx_parts import BACKGROUND, NP

IGNORE_TARGET = 255


def encode_targets(label_part, confidence, mask, tolerance_px=2, min_confidence=.6, band_px=24):
    """numpy [H,W] inputs -> (target uint8, weight float16).

    Skin pixels carry their label confidence as weight. Background pixels beyond
    the mask tolerance band but within band_px of the mask weigh 1 and target
    BACKGROUND; farther background is ignored so it cannot dilute the loss.
    """
    import cv2
    label_part = np.asarray(label_part)
    mask = np.asarray(mask, bool)
    kernel = np.ones((2 * tolerance_px + 1,) * 2, np.uint8)
    near_mask = cv2.dilate(mask.astype(np.uint8), kernel) > 0 if tolerance_px > 0 else mask
    skin = (label_part < NP) & (confidence >= min_confidence) & mask
    target = np.full(label_part.shape, IGNORE_TARGET, np.uint8)
    weight = np.zeros(label_part.shape, np.float16)
    target[skin] = label_part[skin]
    weight[skin] = confidence[skin]
    band = cv2.dilate(mask.astype(np.uint8), np.ones((2 * band_px + 1,) * 2, np.uint8)) > 0
    background = band & ~near_mask
    target[background] = BACKGROUND
    weight[background] = 1
    return target, weight


def gaussian_blur(images, sigma):
    """Separable Gaussian blur of [B,C,H,W] images with zero padding."""
    import torch
    import torch.nn.functional as F
    radius = max(1, int(round(3 * sigma)))
    x = torch.arange(-radius, radius + 1, device=images.device, dtype=images.dtype)
    kernel = torch.exp(-.5 * (x / sigma) ** 2)
    kernel = kernel / kernel.sum()
    channels = images.shape[1]
    images = F.conv2d(images, kernel.view(1, 1, 1, -1).expand(channels, 1, 1, -1), padding=(0, radius), groups=channels)
    return F.conv2d(images, kernel.view(1, 1, -1, 1).expand(channels, 1, -1, 1), padding=(radius, 0), groups=channels)


def semantic_loss(rendered, target, weight, sigmas=(1., 4., 12.)):
    """rendered [B,H,W,NP] soft part probabilities; target uint8 [B,H,W]; weight [B,H,W].

    Background targets are all-zero part vectors. Ignored pixels (clothing,
    unknown) are removed from both sides before blurring and the blur is
    renormalised, so they never read as "no body here".
    """
    import torch
    import torch.nn.functional as F
    target = target.long()
    known = target != IGNORE_TARGET
    one_hot = F.one_hot(torch.where(known, target, BACKGROUND), NP + 1)[..., :NP].float()
    weight = weight.float() * known
    rendered = rendered.permute(0, 3, 1, 2)
    one_hot = one_hot.permute(0, 3, 1, 2)
    total = rendered.new_zeros(())
    # Blur the target with ignored pixels removed and renormalised, so clothing
    # and unknown labels do not read as "no body here".
    known_f = known[:, None].float()
    for sigma in sigmas:
        coverage = gaussian_blur(known_f, sigma).clamp_min(1e-3)
        blurred_target = gaussian_blur(one_hot * known_f, sigma) / coverage
        blurred_render = gaussian_blur(rendered * known_f, sigma) / coverage
        difference = (blurred_render - blurred_target).square().sum(1)
        total = total + (difference * weight).sum() / weight.sum().clamp_min(1)
    return total / len(sigmas)


def robust_reprojection(projected, observed, weight, scale_px=40.):
    """Geman-McClure landmark residual, weighted mean in [0, 1)."""
    residual = (projected - observed).square().sum(-1)
    rho = residual / (residual + scale_px ** 2)
    return (rho * weight).sum() / weight.sum().clamp_min(1)


def acceleration(points):
    """Mean squared second difference over the first (time) axis."""
    if len(points) < 3:
        return points.new_zeros(())
    return (points[2:] - 2 * points[1:-1] + points[:-2]).square().sum(-1).mean()
