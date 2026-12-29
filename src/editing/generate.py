"""Synthetic dataset: splats with a defect, photographed from the cameras of the training photos."""

import json
import math
from pathlib import Path

import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from PIL import Image

from src.editing.defects import burr, missing, stain
from src.editing.splat import Splat, load_splat, rotation_matrices

TYPES = ["Stains", "Missing", "Burrs"]     # same names as the MAD test folders
SIZE = 800             # side of the pictures, in pixels
MIN_PIXELS = 250       # a defect must change at least this many pixels (about 20 at 224x224)
MASK_LEVEL = 0.2       # how white a pixel must be to belong to the mask: also the blurred border does
MAX_ROTATION = 2.0     # how much the camera of "ref" can turn, in degrees
MAX_SHIFT = 0.02       # and how much it can move, as a fraction of its distance from the object


def load_cameras(path: str) -> tuple[dict, float]:
    """Read transforms.json: position of the camera for each training photo, and field of view."""
    data = json.loads(Path(path).read_text())
    cameras = {}
    for frame in data["frames"]:
        pose = np.array(frame["transform_matrix"], dtype=float)
        pose[:3, 1:3] *= -1                      # the file uses Blender axes, the renderer does not
        cameras[Path(frame["file_path"]).stem] = pose
    return cameras, data["camera_angle_x"]


def render(splat: Splat, pose: np.ndarray, fov: float, color=None, background=1.0) -> np.ndarray:
    """Take a picture of the splat: a (SIZE, SIZE, 3) array between 0 and 1."""
    def tensor(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32, device="cuda")

    view = np.linalg.inv(pose)
    near, far, tan = 0.01, 100.0, math.tan(fov / 2)
    projection = np.array([[1 / tan, 0, 0, 0],
                           [0, 1 / tan, 0, 0],
                           [0, 0, far / (far - near), -far * near / (far - near)],
                           [0, 0, 1, 0]])
    settings = GaussianRasterizationSettings(
        image_height=SIZE, image_width=SIZE, tanfovx=tan, tanfovy=tan,
        bg=tensor([background] * 3), scale_modifier=1.0,
        viewmatrix=tensor(view.T), projmatrix=tensor((projection @ view).T),
        sh_degree=0, campos=tensor(pose[:3, 3]), prefiltered=False, debug=False)
    rotation = splat.rotation / np.linalg.norm(splat.rotation, axis=1, keepdims=True)
    with torch.no_grad():
        image = GaussianRasterizer(settings)(
            means3D=tensor(splat.xyz), means2D=torch.zeros(len(splat.xyz), 3, device="cuda"),
            colors_precomp=tensor(splat.color if color is None else color).clamp(min=0),
            opacities=tensor(splat.opacity)[:, None],
            scales=tensor(splat.scale), rotations=tensor(rotation))[0]
    return image.clamp(0, 1).permute(1, 2, 0).cpu().numpy()


def make_defect(healthy: Splat, kind: str, rng: np.random.Generator) -> tuple[Splat, Splat, Splat, np.ndarray]:
    """Returns the splat without the defect, the one with it, the one for the mask,
    and which Gaussians of the last one belong to the defect."""
    if kind == "Missing":
        before, edited, removed = missing(healthy, rng)
        return before, edited, before, removed          # the mask needs the part still in place
    edited, changed = stain(healthy, rng) if kind == "Stains" else burr(healthy, rng)
    return healthy, edited, edited, changed


def move_camera(pose: np.ndarray, center: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    """Turn and shift the camera a little, like the pose errors of SplatPose."""
    axis, direction = rng.normal(size=(2, 3))
    axis /= np.linalg.norm(axis)
    direction /= np.linalg.norm(direction)
    degrees = rng.uniform(0, MAX_ROTATION)
    fraction = rng.uniform(0, MAX_SHIFT)

    half = math.radians(degrees) / 2
    turn = rotation_matrices(np.array([[math.cos(half), *(math.sin(half) * axis)]]))[0]
    distance = np.linalg.norm(pose[:3, 3] - center)
    moved = pose.copy()
    moved[:3, :3] = pose[:3, :3] @ turn
    moved[:3, 3] += fraction * distance * direction
    return moved, {"rot_deg": degrees, "trans_frac": fraction}


def generate(splat_path: str, cameras_path: str, out_dir: str, n_edits: int, n_views: int = 5) -> None:
    """Make n_edits defects and photograph each one from n_views cameras.

    If it stops halfway, run it again: the defects already saved are skipped.
    """
    healthy = load_splat(splat_path)
    cameras, fov = load_cameras(cameras_path)
    solid = healthy.xyz[healthy.opacity > 0.5]
    center = (solid.min(axis=0) + solid.max(axis=0)) / 2

    for number in range(n_edits):
        kind = TYPES[number % 3]
        folder = Path(out_dir) / f"{kind}_{number:04d}"
        if (folder / "meta.json").exists():
            continue
        rng = np.random.default_rng(number)              # same number, same defect
        clean_splat, edited, mask_splat, changed = make_defect(healthy, kind, rng)
        white = np.repeat(changed[:, None], 3, axis=1)   # defect in white, all the rest in black

        perturbations = {}
        for name in rng.permutation(list(cameras)):
            pose = cameras[name]
            mask = render(mask_splat, pose, fov, color=white, background=0.0)[..., 0] > MASK_LEVEL
            image, clean = render(edited, pose, fov), render(clean_splat, pose, fov)
            seen = (mask & (np.abs(image - clean).max(axis=2) > 0.05)).sum()
            if seen < MIN_PIXELS or seen < mask.sum() / 2:
                continue                                 # the defect is hidden from here: next camera

            ref_pose, perturbations[str(name)] = move_camera(pose, center, rng)
            ref = render(healthy, ref_pose, fov)
            for part, picture in {"image": image, "clean": clean, "ref": ref, "mask": mask}.items():
                (folder / part).mkdir(parents=True, exist_ok=True)
                Image.fromarray((picture * 255).round().astype(np.uint8)).save(folder / part / f"{name}.png")
            if len(perturbations) == n_views:
                break

        if perturbations:                                # written last: it says this defect is complete
            meta = {"type": kind, "ref_perturbation": perturbations, "seed": number}
            (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"{number + 1}/{n_edits} {folder.name}: {len(perturbations)} photos")
    print("Total photos:", len(list(Path(out_dir).glob("*/image/*.png"))))