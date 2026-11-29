"""Approximations of the ACCIDENT benchmark's localization metrics.

The paper's description: temporal score is a Gaussian similarity in seconds,
spatial score is an anisotropic Gaussian similarity scaled by the mean
accident box width/height. The exact reference implementation was not
available, so cached_experiments.py prints the paper's naive-baseline values
(midpoint time 0.107/0.190/0.295, image-centre spatial 0.250) as a check that
these formulas match.
"""
import numpy as np


def time_similarity(pred_sec, gt_sec, sigma):
    d = np.asarray(pred_sec, dtype=np.float64) - np.asarray(gt_sec, dtype=np.float64)
    return float(np.mean(np.exp(-(d ** 2) / (2.0 * sigma ** 2))))


def spatial_similarity(pred_xy, gt_xy, box_w, box_h):
    d = np.asarray(pred_xy, dtype=np.float64) - np.asarray(gt_xy, dtype=np.float64)
    z = (d[:, 0] / box_w) ** 2 + (d[:, 1] / box_h) ** 2
    return float(np.mean(np.exp(-0.5 * z)))
