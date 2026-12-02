"""Mathematical & graph-topology utilities for 3D and N-D information sphere networks."""

from __future__ import annotations

import itertools
import numpy as np


def matrix_mlp_grid_3d(
    x_sep: float = 1.55,
    y_span: float = 0.85,
    z_span: float = 1.15,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return 12 spheres arranged in two parallel 2x3 matrix-like planes in 3D.

    Nodes 0..5 lie on the left plane (-x_sep); nodes 6..11 lie on the right plane (+x_sep).
    Edges form a structured bipartite matrix connection pattern between the two planes.
    """
    pts: list[tuple[float, float, float]] = []
    for x in (-x_sep, x_sep):
        for y in (-y_span, y_span):
            for z in (-z_span, 0.0, z_span):
                pts.append((x, y, z))
    verts = np.array(pts, dtype=float)

    # Structured bipartite matrix connections (every left node connects to 4 right nodes
    # in a clean regular pattern so the 3D view stays crisp and legible)
    edges: list[tuple[int, int]] = []
    for i in range(6):
        for j in range(6, 12):
            edges.append((i, j))
    return verts, edges


def organic_cloud_3d(
    n: int = 12,
    radius: float = 1.95,
    seed: int = 42,
) -> np.ndarray:
    """Return `n` well-spaced 3D sphere positions in an organic spherical cloud."""
    rng = np.random.default_rng(seed)
    # Start from Fibonacci sphere for uniform 3D distribution, then perturb organically
    indices = np.arange(n, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n)
    theta = np.pi * (1.0 + np.sqrt(5.0)) * indices
    r = radius * rng.uniform(0.68, 1.08, size=n)

    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    pts = np.column_stack([x, y, z])
    pts -= pts.mean(axis=0, keepdims=True)
    return pts


def randomized_weighted_edges(
    verts: np.ndarray,
    num_edges: int = 24,
    seed: int = 7,
) -> list[tuple[int, int, float]]:
    """Generate randomized weighted edges (i, j, weight in [-1.0, 1.0]).

    Guarantees connectivity via a random spanning tree first, then adds
    random short- and long-range connections with signed weights (like
    excitatory/inhibitory or positive/negative information weights).
    """
    rng = np.random.default_rng(seed)
    n = len(verts)
    edge_set: set[tuple[int, int]] = set()

    # Random spanning tree so every sphere participates in the information network
    order = rng.permutation(n)
    for k in range(1, n):
        u = int(order[k])
        v = int(order[rng.integers(0, k)])
        edge_set.add((min(u, v), max(u, v)))

    # Add truly randomized connections across the whole 3D space
    all_pairs = [
        (i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in edge_set
    ]
    rng.shuffle(all_pairs)
    for pair in all_pairs[: max(0, num_edges - len(edge_set))]:
        edge_set.add(pair)

    weighted: list[tuple[int, int, float]] = []
    for a, b in sorted(edge_set):
        # Signed weight with magnitude in [0.40, 1.0] (70% positive, 30% negative)
        mag = float(rng.uniform(0.40, 1.0))
        sign = 1.0 if rng.random() < 0.72 else -1.0
        weighted.append((a, b, sign * mag))
    return weighted


def subspace_cloud_3d(
    n: int = 9,
    radius: float = 0.80,
    seed: int = 101,
) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Return a compact randomized 3D constellation for neighboring subspaces."""
    pts = organic_cloud_3d(n=n, radius=radius, seed=seed)
    edges = randomized_weighted_edges(pts, num_edges=15, seed=seed + 13)
    return pts, edges


def bezier_control_points_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    arch_vec: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 4 cubic Bezier control points arching smoothly from p0 to p1."""
    p0 = np.asarray(p0, dtype=float)
    p1 = np.asarray(p1, dtype=float)
    arch = np.asarray(arch_vec, dtype=float)
    c1 = p0 + (p1 - p0) * 0.30 + arch
    c2 = p0 + (p1 - p0) * 0.70 + arch
    return p0, c1, c2, p1


def hypergraph_4d(
    seed: int = 99,
) -> tuple[np.ndarray, list[tuple[int, int]], list[tuple[int, int, float]]]:
    """Return 16 vertices in 4D, faint hypercube scaffold edges, and randomized 4D edges.

    Returns:
        verts_4d: (16, 4) vertices softly perturbed around {-1, +1}^4.
        scaffold_edges: 32 hypercube edges (Hamming distance 1) for 4D spatial depth cue.
        random_edges: 20 randomized weighted 4D edges crossing freely across all 4 dimensions.
    """
    rng = np.random.default_rng(seed)
    base = np.array(list(itertools.product([-1.0, 1.0], repeat=4)), dtype=float)
    verts = base + rng.normal(0.0, 0.08, size=base.shape)

    scaffold_edges: list[tuple[int, int]] = []
    for i in range(16):
        for j in range(i + 1, 16):
            if int(np.sum(base[i] != base[j])) == 1:
                scaffold_edges.append((i, j))

    # Randomized long-range & cross-w connections (Hamming distance >= 2)
    cross_candidates = [
        (i, j)
        for i in range(16)
        for j in range(i + 1, 16)
        if int(np.sum(base[i] != base[j])) >= 2 and base[i, 3] != base[j, 3]
    ]
    rng.shuffle(cross_candidates)
    random_edges: list[tuple[int, int, float]] = []
    for a, b in cross_candidates[:18]:
        mag = float(rng.uniform(0.45, 1.0))
        sign = 1.0 if rng.random() < 0.72 else -1.0
        random_edges.append((a, b, sign * mag))

    return verts, scaffold_edges, random_edges


def rotate_4d(
    pts: np.ndarray,
    angle_xw: float = 0.0,
    angle_yw: float = 0.0,
    angle_zw: float = 0.0,
    angle_xz: float = 0.0,
) -> np.ndarray:
    """Apply smooth 4D plane rotations to an (N, 4) point array."""
    p = pts.copy()

    def _rot_plane(arr: np.ndarray, a: int, b: int, theta: float) -> np.ndarray:
        if abs(theta) < 1e-12:
            return arr
        c, s = np.cos(theta), np.sin(theta)
        out = arr.copy()
        out[:, a] = c * arr[:, a] - s * arr[:, b]
        out[:, b] = s * arr[:, a] + c * arr[:, b]
        return out

    p = _rot_plane(p, 0, 3, angle_xw)
    p = _rot_plane(p, 1, 3, angle_yw)
    p = _rot_plane(p, 2, 3, angle_zw)
    p = _rot_plane(p, 0, 2, angle_xz)
    return p


def project_4d_to_3d(
    pts_4d: np.ndarray,
    viewer_w: float = 3.25,
    scale: float = 2.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Perspective-project 4D points into 3D space.

    Returns:
        pts_3d: (N, 3) projected coordinates.
        w_vals: (N,) raw 4th-dimension values (useful for color & radius depth cues).
    """
    w = pts_4d[:, 3]
    factor = scale / (viewer_w - w)
    pts_3d = pts_4d[:, :3] * factor[:, None]
    return pts_3d, w
