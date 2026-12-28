"""Load a trained splat (.ply) into plain arrays with readable values."""

from dataclasses import dataclass

import numpy as np
from plyfile import PlyData

SH_C0 = 0.28209479177387814  # constant that links the stored color to the real one


@dataclass
class Splat:
    """One row per Gaussian. N = number of Gaussians."""

    xyz: np.ndarray       # (N, 3) position
    color: np.ndarray     # (N, 3) RGB, 0 = black, 1 = white
    opacity: np.ndarray   # (N,)   0 = invisible, 1 = solid
    scale: np.ndarray     # (N, 3) size along its three axes
    rotation: np.ndarray  # (N, 4) orientation (quaternion)


def load_splat(path: str) -> Splat:
    rows = PlyData.read(path)["vertex"].data

    def columns(*names):
        return np.stack([rows[name] for name in names], axis=1)

    return Splat(
        xyz=columns("x", "y", "z"),
        color=0.5 + SH_C0 * columns("f_dc_0", "f_dc_1", "f_dc_2"),
        opacity=1 / (1 + np.exp(-rows["opacity"])),
        scale=np.exp(columns("scale_0", "scale_1", "scale_2")),
        rotation=columns("rot_0", "rot_1", "rot_2", "rot_3"),
    )


def rotation_matrices(quaternions: np.ndarray) -> np.ndarray:
    """Turn (N, 4) quaternions into (N, 3, 3) rotation matrices.

    Column k of each matrix is the direction of the k-th axis of that Gaussian.
    """
    w, x, y, z = (quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)).T
    return np.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], axis=1).reshape(-1, 3, 3)