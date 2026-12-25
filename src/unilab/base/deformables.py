"""Programmatic deformable mesh generators for task yaml ``_target_`` entries.

A cloth grid carries hundreds of vertices; declaring it inline in Hydra would
make the task yaml unreadable. Tasks point a ``deformable_meshes`` entry at one
of these callables instead, and ``SceneCfg.materialize_entities`` instantiates
it into a ``DeformableMesh``.
"""

from __future__ import annotations

import numpy as np


def cloth_grid(
    name: str,
    *,
    size: float,
    vertices_per_side: int,
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    youngs_modulus: float = 1.0e4,
    poisson_ratio: float = 0.3,
    density: float = 300.0,
    thickness: float = 0.001,
):
    """Return a square triangular cloth mesh centred at ``position`` in the XY plane.

    Mirrors EnJade's ``ClothGridCfg``: ``vertices_per_side`` nodes on each edge
    of a ``size``-metre square, two triangles per cell, consistently oriented
    so the normal points along +Z.
    """
    from unilab.base.scene import SceneCfg

    mesh_type = SceneCfg.require_fem()
    if vertices_per_side < 2:
        raise ValueError("vertices_per_side must be at least 2")
    axis = np.linspace(-size / 2, size / 2, vertices_per_side, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(xx.size, np.float32)))
    vertices += np.asarray(position, dtype=np.float32)
    index = np.arange(vertices_per_side * vertices_per_side).reshape(
        vertices_per_side, vertices_per_side
    )
    a = index[:-1, :-1].ravel()
    b = index[:-1, 1:].ravel()
    c = index[1:, :-1].ravel()
    d = index[1:, 1:].ravel()
    elements = np.vstack((np.column_stack((a, b, c)), np.column_stack((b, d, c)))).astype(
        np.int32
    )
    return mesh_type(
        name,
        vertices,
        elements,
        youngs_modulus=youngs_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
        thickness=thickness,
    )


def delaunay_ball(
    name: str,
    *,
    radius: float = 0.032,
    position: tuple[float, float, float] = (0.103, 0.002, 0.0325),
    youngs_modulus: float = 1.0e5,
    poisson_ratio: float = 0.3,
    density: float = 300.0,
):
    """Return a tetrahedral ball: two staggered spherical shells plus the centre, Delaunay-tetrahedralized.

    Mirrors the EnJade grasp ball: a 41-node outer shell with a pole, an
    11-node inner shell rotated by 60 degrees so no tetrahedron is coplanar,
    and the centre point, giving 158 nodes with threefold symmetry so a level
    triangle supports the centre of mass at rest. ``density`` is the EnJade
    prepared mass scale; ``DeformableMesh`` lumps it over the tetrahedra.
    """
    from scipy.spatial import Delaunay

    from unilab.base.scene import SceneCfg

    mesh_type = SceneCfg.require_fem()

    def shell(count: int, *, phase: float = 0.0, pole: bool = False) -> np.ndarray:
        i = np.arange(count)
        z = (3 * i + 1.5) * 2 / (3 * count + int(pole)) - 1
        r = np.sqrt(1 - z**2)
        angle = np.pi * (3 - np.sqrt(5)) * i / 3 + phase
        rings = [
            np.column_stack((r * np.cos(angle + a), r * np.sin(angle + a), z))
            for a in np.arange(3) * (2 * np.pi / 3)
        ]
        if pole:
            rings.append(np.array([[0.0, 0.0, 1.0]]))
        return np.vstack(rings)

    outer = shell(41, pole=True)
    inner = 0.56 * shell(11, phase=np.pi / 3)
    vertices = np.vstack((outer, inner, np.zeros(3))) * radius + np.asarray(position)
    cells = Delaunay(vertices).simplices.copy()
    corners = vertices[cells]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    cells[volume < 0] = cells[volume < 0][:, [0, 1, 3, 2]]
    return mesh_type(
        name,
        vertices.astype(np.float32),
        cells.astype(np.int32),
        youngs_modulus=youngs_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
    )
