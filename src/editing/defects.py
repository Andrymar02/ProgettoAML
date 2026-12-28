"""Synthetic defects made by editing the Gaussians of a splat."""

import numpy as np

from src.editing.splat import Splat, rotation_matrices

VISIBLE = 0.5          # opacity above which we consider a Gaussian clearly visible
PIECE = 0.005          # size of the small painted pieces, as a fraction of the object size
LIFT = 0.006           # how far the pieces sit from the surface, same unit


def first_hit(splat: Splat, origin: np.ndarray, direction: np.ndarray):
    """Look from origin along direction and find the first Gaussian in the way.

    Returns the point where we meet it, or None if we see through.
    """
    axes = rotation_matrices(splat.rotation)
    scale = np.maximum(splat.scale, 1e-6)
    # rewrite the line in the frame of each Gaussian, where the Gaussian is a unit ball
    o = np.einsum("nij,ni->nj", axes, origin - splat.xyz) / scale
    d = np.einsum("nij,i->nj", axes, direction) / scale
    along = -(o * d).sum(axis=1) / (d ** 2).sum(axis=1)          # where the line passes closest
    distance = ((o + along[:, None] * d) ** 2).sum(axis=1)       # how close it passes
    solid = splat.opacity * np.exp(-0.5 * distance) > VISIBLE
    if not solid.any():
        return None
    return origin + np.where(solid, along, np.inf).min() * direction


def pick_start(splat: Splat, rng: np.random.Generator) -> np.ndarray:
    """Pick a random point on the outer surface: look at the object from a random side
    and take the first thing we see."""
    points = splat.xyz[splat.opacity > VISIBLE]
    low, high = points.min(axis=0), points.max(axis=0)
    while True:
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        target = rng.uniform(low, high)                          # random point in the object's box
        point = first_hit(splat, target - 10 * (high - low).max() * direction, direction)
        if point is not None:
            return point


def object_size(splat: Splat) -> float:
    """Longest side of the object."""
    points = splat.xyz[splat.opacity > VISIBLE]
    return float((points.max(axis=0) - points.min(axis=0)).max())


def random_spot(point: np.ndarray, radius: float, rng: np.random.Generator):
    """Irregular spot: one big sphere plus smaller ones around its border."""
    directions = rng.normal(size=(6, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    centers = np.vstack([point, point + directions * radius * 0.8])
    radii = np.append(radius, radius * rng.uniform(0.3, 0.6, size=6))
    return centers, radii


def is_inside(points: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """True for every point that falls in at least one sphere of the spot."""
    distances = np.linalg.norm(points[:, None] - centers[None], axis=2)
    return (distances < radii).any(axis=1)


def surface_color(splat: Splat, point: np.ndarray) -> np.ndarray:
    """Typical color around a point: median of its 20 closest visible Gaussians."""
    visible = np.where(splat.opacity > VISIBLE)[0]
    distances = np.linalg.norm(splat.xyz[visible] - point, axis=1)
    closest = visible[distances.argsort()[:20]]
    return np.median(splat.color[closest], axis=0).clip(0, 1)


def pick_color(splat: Splat, point: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Color of another part of the object, clearly different from the one under the stain."""
    under = surface_color(splat, point)
    for _ in range(200):
        color = surface_color(splat, pick_start(splat, rng))
        if np.abs(color - under).max() > 0.25:
            return color
    while True:                                  # object with a single color: any other color
        color = rng.uniform(0, 1, size=3)
        if np.abs(color - under).max() > 0.25:
            return color


def small_pieces(splat: Splat, i: int, piece: float, lift: float):
    """Cover Gaussian i with a grid of small pieces, slightly lifted from its surface."""
    scale = splat.scale[i]
    thin = scale < lift
    steps = []
    for axis in range(3):
        if thin[axis]:
            steps.append(np.array([-lift, lift]))          # one layer on each side
        else:
            n = int(np.ceil(1.5 * scale[axis] / piece))
            steps.append(np.arange(-n, n + 1) * piece)     # a row of pieces along this side
    grid = np.stack(np.meshgrid(*steps, indexing="ij"), axis=-1).reshape(-1, 3)

    # a Gaussian is oval: drop the pieces in the corners of the grid
    from_center = np.where(thin, 0, grid / scale)
    grid = grid[(from_center ** 2).sum(axis=1) < 1.5 ** 2]

    axes = rotation_matrices(splat.rotation[i:i + 1])[0]
    return splat.xyz[i] + grid @ axes.T, np.minimum(scale, piece)


def stain(splat: Splat, rng: np.random.Generator) -> tuple[Splat, np.ndarray]:
    """Paint a random stain. Returns the edited splat and which Gaussians belong to the stain."""
    size = object_size(splat)
    point = pick_start(splat, rng)
    radius = size * rng.uniform(0.02, 0.05)
    centers, radii = random_spot(point, radius, rng)
    paint = pick_color(splat, point, rng)

    # Step 1: change the color of the small Gaussians inside the spot
    largest = splat.scale.max(axis=1)
    small = largest <= size * PIECE
    painted = small & is_inside(splat.xyz, centers, radii)
    color = splat.color.copy()
    color[painted] = paint

    # Step 2: big Gaussians would bleed out of the spot, so leave them alone
    # and lay small painted pieces on top of them, only inside the spot
    reach = np.linalg.norm(splat.xyz - point, axis=1) - 1.5 * largest
    big = np.where(~small & (splat.opacity > VISIBLE) & (reach < 1.5 * radius))[0]
    new_xyz, new_scale, new_rotation = [], [], []
    for i in big:
        points, piece_scale = small_pieces(splat, i, size * PIECE, size * LIFT)
        points = points[is_inside(points, centers, radii)]
        new_xyz.append(points)
        new_scale.append(np.tile(piece_scale, (len(points), 1)))
        new_rotation.append(np.tile(splat.rotation[i], (len(points), 1)))

    n_new = sum(len(points) for points in new_xyz)
    edited = Splat(
        xyz=np.vstack([splat.xyz, *new_xyz]),
        color=np.vstack([color, np.tile(paint, (n_new, 1))]),
        opacity=np.append(splat.opacity, np.full(n_new, 0.95)),
        scale=np.vstack([splat.scale, *new_scale]),
        rotation=np.vstack([splat.rotation, *new_rotation]),
    )
    return edited, np.append(painted, np.ones(n_new, dtype=bool))