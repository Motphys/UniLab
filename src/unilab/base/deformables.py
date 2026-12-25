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
