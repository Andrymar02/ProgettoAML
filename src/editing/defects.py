"""Synthetic defects made by editing the Gaussians of a splat."""

from dataclasses import replace

import numpy as np
from scipy import ndimage

from src.editing.splat import Splat, rotation_matrices

VISIBLE = 0.5          # opacity above which we consider a Gaussian clearly visible
PIECE = 0.005          # size of the small painted pieces, as a fraction of the object size
LIFT = 0.006           # how far the pieces sit from the surface, same unit
CUBE = 0.03            # side of the cubes used to see which parts are attached, same unit
TOUCHING = np.ones((3, 3, 3))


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


def pick_start(splat: Splat, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pick a random point on the outer surface: look at the object from a random side
    and take the first thing we see. Returns the point and the direction we looked in."""
    points = splat.xyz[splat.opacity > VISIBLE]
    low, high = points.min(axis=0), points.max(axis=0)
    while True:
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        target = rng.uniform(low, high)                          # random point in the object's box
        point = first_hit(splat, target - 10 * (high - low).max() * direction, direction)
        if point is not None:
            return point, direction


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


def surface_color(splat: Splat, point: np.ndarray, count: int = 20) -> np.ndarray:
    """Typical color around a point: median of its closest visible Gaussians."""
    visible = np.where(splat.opacity > VISIBLE)[0]
    distances = np.linalg.norm(splat.xyz[visible] - point, axis=1)
    closest = visible[distances.argsort()[:count]]
    return np.median(splat.color[closest], axis=0).clip(0, 1)


def pick_color(splat: Splat, point: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Color of the stain: usually taken from another part of the object, sometimes random.

    It is always clearly different from the color under the stain.
    """
    under = surface_color(splat, point)
    tries = 200 if rng.random() < 0.75 else 0      # tries left with the colors of the object
    while True:
        if tries > 0:
            color = surface_color(splat, pick_start(splat, rng)[0])
            tries -= 1
        else:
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


def add_gaussians(splat: Splat, groups: list) -> Splat:
    """Add new solid Gaussians. Each group is (positions, color, scale, rotation)."""
    def column(old, k):
        return np.vstack([old, *[np.broadcast_to(group[k], (len(group[0]), old.shape[1])) for group in groups]])

    n_new = sum(len(group[0]) for group in groups)
    return Splat(
        xyz=column(splat.xyz, 0),
        color=column(splat.color, 1),
        opacity=np.append(splat.opacity, np.full(n_new, 0.95)),
        scale=column(splat.scale, 2),
        rotation=column(splat.rotation, 3),
    )


def stain(splat: Splat, rng: np.random.Generator) -> tuple[Splat, np.ndarray]:
    """Paint a random stain. Returns the edited splat and which Gaussians belong to the stain."""
    size = object_size(splat)
    point, _ = pick_start(splat, rng)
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
    pieces = []
    for i in big:
        points, piece_scale = small_pieces(splat, i, size * PIECE, size * LIFT)
        points = points[is_inside(points, centers, radii)]
        pieces.append((points, paint, piece_scale, splat.rotation[i]))

    edited = add_gaussians(replace(splat, color=color), pieces)
    n_new = len(edited.xyz) - len(splat.xyz)
    return edited, np.append(painted, np.ones(n_new, dtype=bool))


def cut_off(splat: Splat, point: np.ndarray, direction: np.ndarray, depth: float) -> np.ndarray:
    """Which Gaussians come off if we cut the object with a plane, `depth` below the point."""
    height = (splat.xyz - point) @ direction + depth            # positive = above the plane
    above = np.where((height > 0) & (splat.opacity > VISIBLE))[0]
    closest = np.linalg.norm(splat.xyz[above] - point, axis=1).argmin()

    # divide the space in small cubes and group the full ones that touch each other
    corner = splat.xyz[above].min(axis=0)
    cubes = np.floor((splat.xyz - corner) / (CUBE * object_size(splat))).astype(int) + 1
    last = cubes[above].max(axis=0) + 1
    full = np.zeros(last + 1, dtype=bool)
    full[tuple(cubes[above].T)] = True
    groups, _ = ndimage.label(full, structure=TOUCHING)

    # keep the group of our point: the others are different parts of the object
    group = ndimage.binary_dilation(groups == groups[tuple(cubes[above[closest]])], structure=TOUCHING)
    in_grid = ((cubes >= 0) & (cubes <= last)).all(axis=1)
    return (height > 0) & in_grid & group[tuple(cubes.clip(0, last).T)]


def split_big(splat: Splat, rows: np.ndarray) -> Splat:
    """Replace some big Gaussians with small pieces of the same color, so that they can be cut."""
    size = object_size(splat)
    pieces = []
    for i in rows[splat.opacity[rows] > VISIBLE]:               # the almost invisible ones are just dropped
        points, piece_scale = small_pieces(splat, i, size * PIECE, 0.3 * size * LIFT)
        pieces.append((points, surface_color(splat, splat.xyz[i], 100), piece_scale, splat.rotation[i]))
    keep = np.ones(len(splat.xyz), dtype=bool)
    keep[rows] = False
    kept = Splat(splat.xyz[keep], splat.color[keep], splat.opacity[keep], splat.scale[keep], splat.rotation[keep])
    return add_gaussians(kept, pieces)


def missing(splat: Splat, rng: np.random.Generator) -> tuple[Splat, Splat, np.ndarray]:
    """Remove a random part that sticks out.

    Returns the splat just before removing it, the edited splat, and which Gaussians were removed.
    """
    size = object_size(splat)
    visible = splat.opacity > VISIBLE
    while True:
        point, _ = pick_start(splat, rng)
        direction = rng.choice([-1, 1]) * np.eye(3)[rng.integers(3)]     # along x, y or z
        largest = size * rng.uniform(0.10, 0.22)

        # cut deeper and deeper, and stop just before the part becomes too large
        part, length = None, 0
        for step in np.arange(0.01, 0.22, 0.01) * size:
            deeper = cut_off(splat, point, direction, step)
            extent = np.ptp(splat.xyz[deeper & visible], axis=0).max()
            if extent > largest:
                break
            part, length, depth = deeper, extent, step
        if length > 0.08 * size:
            break

    # big Gaussians that cross the cut would leave a ragged edge: split them, then cut
    largest_side = splat.scale.max(axis=1)
    height = (splat.xyz - point) @ direction + depth
    reach = np.linalg.norm((direction @ rotation_matrices(splat.rotation)) * splat.scale, axis=1)
    low, high = splat.xyz[part].min(axis=0), splat.xyz[part].max(axis=0)
    near = ((splat.xyz > low - largest_side[:, None]) & (splat.xyz < high + largest_side[:, None])).all(axis=1)
    crossing = near & (largest_side > size * PIECE) & (np.abs(height) < 2.5 * reach)
    before = split_big(splat, np.where(crossing)[0])
    removed = cut_off(before, point, direction, depth)

    # the new pieces can join the part to the rest of the object: if too much comes off, try again
    gone = before.xyz[removed & (before.opacity > VISIBLE)]
    if np.ptp(gone, axis=0).max() > 0.3 * size:
        return missing(splat, rng)
    return before, replace(before, opacity=np.where(removed, 0, before.opacity)), removed


def spike(base: np.ndarray, tip: np.ndarray, thickness: float) -> tuple[np.ndarray, np.ndarray]:
    """A small spike: a row of round Gaussians from base to tip, thinner and thinner."""
    along = np.linspace(0, 1, 60)[:, None]
    return base + along * (tip - base), np.repeat(thickness * (1 - 0.85 * along), 3, axis=1)


def burr(splat: Splat, rng: np.random.Generator) -> tuple[Splat, np.ndarray]:
    """Add a small group of spikes that stick out. Returns the edited splat and the new Gaussians."""
    size = object_size(splat)
    point, looking = pick_start(splat, rng)
    radius = size * rng.uniform(0.03, 0.06)
    length = size * rng.uniform(0.08, 0.14)
    paint = surface_color(splat, point)

    # outward direction: the thin side of the flat Gaussians around the point
    visible = np.where(splat.opacity > VISIBLE)[0]
    closest = visible[np.linalg.norm(splat.xyz[visible] - point, axis=1).argsort()[:20]]
    axes = rotation_matrices(splat.rotation[closest])
    normals = axes[np.arange(20), :, splat.scale[closest].argmin(axis=1)]
    normals *= -np.sign(normals @ looking)[:, None]           # all towards who is looking
    outward = np.median(normals, axis=0)
    outward /= np.linalg.norm(outward)

    new = []
    for k in range(rng.integers(8, 20)):
        # look again from the same side, a little to the left or right: that is where the spike starts
        aside = rng.normal(size=3) * radius / 2 if k > 0 else 0       # the first one is at the point itself
        base = first_hit(splat, point + aside - size * looking, looking)
        if base is None or np.linalg.norm(base - point) > 1.5 * radius:
            continue
        tip = base + length * rng.uniform(0.7, 1) * (outward + 0.4 * rng.normal(size=3))
        xyz, scale = spike(base, tip, size * rng.uniform(0.005, 0.010))
        new.append((xyz, paint * rng.uniform(0.75, 1), scale, [1, 0, 0, 0]))     # some a bit darker

    edited = add_gaussians(splat, new)
    return edited, np.arange(len(edited.xyz)) >= len(splat.xyz)