"""Depth image -> coloured point cloud (in the rectified left camera's frame: X right, Y down, Z forward)."""
from __future__ import annotations

import numpy as np


def depth_to_points(depth: np.ndarray, K: np.ndarray, rgb: np.ndarray | None = None, *,
                    z_min: float = 0.03, z_max: float = 1.0, stride: int = 2):
    """(N,3) points in metres and (N,3) uint8 colours (or None); NaN/out-of-range pixels dropped."""
    d = depth[::stride, ::stride]
    v, u = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    ok = np.isfinite(d) & (d > z_min) & (d < z_max)
    z = d[ok]
    x = (u[ok] - K[0, 2]) * z / K[0, 0]
    y = (v[ok] - K[1, 2]) * z / K[1, 1]
    pts = np.c_[x, y, z].astype(np.float32)
    cols = None if rgb is None else rgb[::stride, ::stride][ok]
    return pts, cols


def voxel_downsample(pts: np.ndarray, cols: np.ndarray | None, voxel: float = 0.003):
    """Keep one point (the first) per voxel cube of side `voxel` metres."""
    if len(pts) == 0:
        return pts, cols
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    idx.sort()
    return pts[idx], (None if cols is None else cols[idx])


def transform(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to (N,3) points."""
    return pts @ T[:3, :3].T + T[:3, 3]
