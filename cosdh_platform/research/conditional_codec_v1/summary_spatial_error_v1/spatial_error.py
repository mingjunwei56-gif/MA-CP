"""Metric SE(2) error on decoded summaries, without changing other inputs."""
import hashlib
import math

import torch
from torch.nn import functional as F


def draw_error(seed, dataset_index, xy_std_m, yaw_std_deg):
    if dataset_index < 0 or seed < 0 or any(not math.isfinite(v) or v < 0 for v in (xy_std_m, yaw_std_deg)):
        raise ValueError('Nonnegative finite standard deviations/index/seed required')
    # A local generator cannot consume dataset shuffle RNG. Case names are
    # deliberately absent, so all magnitudes use common standardized draws.
    key = f'summary-spatial-v1:{seed}:{dataset_index}'.encode('ascii')
    generator = torch.Generator(device='cpu')
    generator.manual_seed(int.from_bytes(hashlib.sha256(key).digest()[:8], 'little') & ((1 << 63)-1))
    z = torch.randn(3, generator=generator, dtype=torch.float64).tolist()
    return dict(dx_m=z[0]*xy_std_m, dy_m=z[1]*xy_std_m, yaw_deg=z[2]*yaw_std_deg)


def warp_summary(summary, bounds, error):
    """Output q'(R*p+t)=q(p); x is column, y is row, metric cell centers.

    bounds are the actual full feature ROI [xmin,ymin,xmax,ymax], not an
    assumed feature stride. All summary scales span that same ROI.
    """
    if summary.ndim != 4 or summary.shape[0] != 1 or not summary.is_floating_point():
        raise ValueError('Single directed floating summary required')
    xmin, ymin, xmax, ymax = map(float, bounds)
    dx, dy, angle = (float(error[k]) for k in ('dx_m', 'dy_m', 'yaw_deg'))
    if not all(math.isfinite(v) for v in (*bounds, dx, dy, angle)) or xmax <= xmin or ymax <= ymin:
        raise ValueError('Invalid physical grid/error')
    if not torch.isfinite(summary).all():
        raise ValueError('Nonfinite summary')
    h, w = summary.shape[-2:]
    if dx == dy == angle == 0.0:
        return summary, dict(changed_values=0, values=summary.numel(), abs_difference_sum=0.,
                             out_of_bounds_cells=0, cells=h*w, coverage_deficit_sum=0.)
    # Float64 coordinate construction avoids losing subcell perturbations on
    # large metric ROIs; grid_sample uses the summary's original floating dtype.
    x = xmin+(torch.arange(w, device=summary.device, dtype=torch.float64)+.5)*(xmax-xmin)/w
    y = ymin+(torch.arange(h, device=summary.device, dtype=torch.float64)+.5)*(ymax-ymin)/h
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    cosine, sine = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    source_x = cosine*(xx-dx)+sine*(yy-dy)
    source_y = -sine*(xx-dx)+cosine*(yy-dy)
    grid = torch.stack((2*(source_x-xmin)/(xmax-xmin)-1,
                        2*(source_y-ymin)/(ymax-ymin)-1), -1).unsqueeze(0).to(summary.dtype)
    warped = F.grid_sample(summary, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
    coverage = F.grid_sample(torch.ones_like(summary[:, :1]), grid, mode='bilinear',
                             padding_mode='zeros', align_corners=False)
    outside = (source_x < xmin) | (source_x > xmax) | (source_y < ymin) | (source_y > ymax)
    difference = (warped-summary).abs()
    return warped, dict(changed_values=int((warped != summary).sum()), values=summary.numel(),
        abs_difference_sum=float(difference.sum()), out_of_bounds_cells=int(outside.sum()), cells=h*w,
        coverage_deficit_sum=float((1-coverage).clamp(0, 1).sum()))


def mask_difference(reference, current):
    flipped = intersection = union = cells = 0
    for first, second in zip(reference, current, strict=True):
        if first.shape != second.shape:
            raise ValueError('Mask shape differs')
        a, b = first.detach() > 0, second.detach() > 0
        flipped += int((a != b).sum())
        intersection += int((a & b).sum())
        union += int((a | b).sum())
        cells += a.numel()
    return dict(flipped=flipped, intersection=intersection, union=union, cells=cells)
