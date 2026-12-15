"""Per-view and per-frame agreement between rendered SMPL-X parts and semantic labels.

Labels describe visible surfaces of a clothed person, so the checks are one-sided:
* containment: rendered body pixels must lie inside the capture mask;
* skin coverage: confidently labelled skin/footwear must be covered by the body;
* part agreement: where a body part is labelled as visible skin, the render
  should show the same anatomical part there. Clothing hides parts, so it is
  never compared with a rendered part.
A tolerance band (pixels at the working resolution) absorbs label and mask edges,
and pixels near rendered part boundaries are not compared.
Labels are automatic pseudo-labels; these numbers locate disagreement, not truth.
"""
from __future__ import annotations

import numpy as np

from capture_processing.utils.smplx_parts import BACKGROUND, MIRROR_PAIRS, NP

SCALARS = ('rendered_px', 'mask_px', 'intersection_px', 'union_px', 'outside_px',
           'skin_px', 'uncovered_px', 'compared_px')


def _dilate(binary, radius):
    import torch.nn.functional as F
    if radius <= 0:
        return binary
    size = 2 * radius + 1
    return F.max_pool2d(binary[:, None].float(), size, stride=1, padding=radius)[:, 0] > 0


def view_maps(rendered_part, mask, label_part, confidence, tolerance_px=3, min_confidence=.6):
    """Boolean comparison maps for a batch of views; inputs are [B,H,W] torch tensors.

    rendered_part: 0..NP-1 body parts, BACKGROUND where empty. label_part: parts,
    COVERED or IGNORE (see smplx_parts).
    """
    import torch.nn.functional as F
    rendered_part = rendered_part.long()
    label = label_part.long()
    mask = mask.bool()
    body = rendered_part < BACKGROUND
    near_body = _dilate(body, tolerance_px)
    skin = (label < NP) & (confidence >= min_confidence) & mask
    # Pixels whose neighbourhood contains two rendered parts are ambiguous.
    one_hot = F.one_hot(rendered_part, NP + 1)[..., :NP].permute(0, 3, 1, 2).float()
    present = (F.max_pool2d(one_hot, 2 * tolerance_px + 1, stride=1, padding=tolerance_px)
               if tolerance_px > 0 else one_hot)
    ambiguous = present.sum(1) > 1
    # Empty render inside the tolerance band is neither agreement nor a miss.
    compared = skin & ~ambiguous & (body | ~near_body)
    return {'rendered': rendered_part, 'label': label, 'body': body, 'mask': mask,
            'outside': body & ~_dilate(mask, tolerance_px), 'skin': skin,
            'uncovered': skin & ~near_body, 'compared': compared}


def view_counts(rendered_part, mask, label_part, confidence, tolerance_px=3, min_confidence=.6):
    """Counts for a batch of views (see view_maps). Returns numpy arrays:
    scalars [B,len(SCALARS)], confusion [B,NP,NP+1] (labelled part x rendered part
    or BACKGROUND) and rendered part areas [B,NP]."""
    import torch
    m = view_maps(rendered_part, mask, label_part, confidence, tolerance_px, min_confidence)
    rendered, label, body, compared = m['rendered'], m['label'], m['body'], m['compared']
    batch = rendered.shape[0]
    index = (torch.arange(batch, device=label.device)[:, None, None] * NP * (NP + 1)
             + label.clamp(max=NP - 1) * (NP + 1) + rendered)
    confusion = torch.bincount(index[compared], minlength=batch * NP * (NP + 1)).reshape(batch, NP, NP + 1)
    areas = torch.stack([(rendered == part).sum((1, 2)) for part in range(NP)], 1)
    scalars = torch.stack([body.sum((1, 2)), m['mask'].sum((1, 2)), (body & m['mask']).sum((1, 2)),
                           (body | m['mask']).sum((1, 2)), m['outside'].sum((1, 2)), m['skin'].sum((1, 2)),
                           m['uncovered'].sum((1, 2)), compared.sum((1, 2))], 1)
    return scalars.cpu().numpy(), confusion.cpu().numpy(), areas.cpu().numpy()


def _ratio(numerator, denominator, minimum=1):
    numerator, denominator = np.asarray(numerator, float), np.asarray(denominator, float)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan)
    np.divide(numerator, denominator, out=out, where=denominator >= minimum)
    return out


def derived(scalars, confusion, min_part_px=50):
    """Ratios from summed counts. Works on any leading shape (views, frames, subject)."""
    s = {name: scalars[..., i] for i, name in enumerate(SCALARS)}
    rows = confusion.sum(-1)
    diagonal = np.diagonal(confusion[..., :NP], axis1=-2, axis2=-1)
    # Part IoU within compared skin pixels: rendered elsewhere-labelled parts count as errors.
    rendered_on_skin = confusion[..., :NP].sum(-2)
    result = {
        'silhouette_iou': _ratio(s['intersection_px'], s['union_px']),
        'outside_fraction': _ratio(s['outside_px'], s['rendered_px']),
        'uncovered_skin_fraction': _ratio(s['uncovered_px'], s['skin_px']),
        'part_agreement': _ratio(diagonal.sum(-1), s['compared_px']),
        'part_iou': _ratio(diagonal, rows + rendered_on_skin - diagonal, min_part_px),
        'part_recall': _ratio(diagonal, rows, min_part_px),
        'part_uncovered': _ratio(confusion[..., NP], rows, min_part_px),
    }
    swaps = []
    for left, right in MIRROR_PAIRS:
        crossed = confusion[..., left, right] + confusion[..., right, left]
        straight = confusion[..., left, left] + confusion[..., right, right]
        swaps.append(_ratio(crossed, crossed + straight, min_part_px))
    result['mirror_swap'] = np.stack(swaps, -1)
    return result


def robust_z(values, floor=0.):
    """(value - median) / max(1.4826 MAD, floor). The floor keeps tiny, irrelevant
    spreads (e.g. 0.1% of pixels) from turning noise into outliers."""
    values = np.asarray(values, float)
    finite = values[np.isfinite(values)]
    if len(finite) < 5:
        return np.zeros_like(values)
    median = np.median(finite)
    spread = 1.4826 * np.median(np.abs(finite - median))
    spread = max(spread, floor, 1e-9)
    return (values - median) / spread


def joint_jitter(joints, frame_ids):
    """Mean distance of each joint from the midpoint of its neighbours, per frame.

    joints: [F,J,3] metres. Only triples of consecutive frame IDs are scored.
    """
    joints = np.asarray(joints, float)
    ids = np.asarray(frame_ids)
    jitter = np.full(len(joints), np.nan)
    if len(joints) > 2:
        ok = (np.diff(ids)[1:] == 1) & (np.diff(ids)[:-1] == 1)
        middle = joints[1:-1] - .5 * (joints[:-2] + joints[2:])
        jitter[1:-1] = np.where(ok, np.linalg.norm(middle, axis=-1).mean(-1), np.nan)
    return jitter


def frame_swap_votes(view_swap, view_frames, frames, min_fraction=.5, min_cameras=3):
    """Per frame and mirror pair: cameras showing a swap, cameras that can tell.

    A fit swap shows in most cameras that see both parts; a label swap usually
    shows in a single camera.
    """
    swapped = np.zeros((len(frames), len(MIRROR_PAIRS)), int)
    seen = np.zeros_like(swapped)
    position = {frame: i for i, frame in enumerate(frames)}
    for frame, values in zip(view_frames, view_swap):
        valid = np.isfinite(values)
        seen[position[frame]] += valid
        swapped[position[frame]] += valid & (np.nan_to_num(values) > .5)
    fit_swap = (seen >= min_cameras) & (swapped >= np.maximum(1, min_fraction * seen))
    return swapped, seen, fit_swap
