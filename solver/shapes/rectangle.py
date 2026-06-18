"""Rectangle (2D figure) — structural facts.

Convention: vertices_cyclic = [A, B, C, D] in cyclic order.
Emits: four right angles, two pairs of parallel+equal opposite sides, plane.
side_lengths keys are 2-char segment names (any order), values are sympy exprs.
"""

from __future__ import annotations

from typing import Optional

import sympy as sp


class Rectangle:
    SHAPE = "rectangle"

    def __init__(self,
                 vertices_cyclic: list,
                 side_lengths: dict,
                 in_plane: list):
        if len(vertices_cyclic) != 4:
            raise ValueError("a rectangle has 4 vertices")
        self.vertices = list(vertices_cyclic)
        self.side_lengths: dict = {
            self._key(*list(k)): sp.sympify(v)
            for k, v in side_lengths.items()
        }
        self.in_plane = list(in_plane)

    @staticmethod
    def _key(*chars) -> str:
        return "".join(sorted(chars))

    def length(self, p, q) -> Optional[sp.Expr]:
        return self.side_lengths.get(self._key(p, q))

    def populate(self, facts) -> None:
        A, B, C, D = self.vertices

        # Side lengths
        for key, length in self.side_lengths.items():
            facts.set_length(key[0], key[1], length)

        # Opposite side equality: AB=CD, BC=DA
        ab = self.length(A, B) or self.length(B, A)
        bc = self.length(B, C) or self.length(C, B)
        cd = self.length(C, D) or self.length(D, C)
        da = self.length(D, A) or self.length(A, D)
        if ab is not None and cd is None:
            facts.set_length(C, D, ab)
        if cd is not None and ab is None:
            facts.set_length(A, B, cd)
        if bc is not None and da is None:
            facts.set_length(D, A, bc)
        if da is not None and bc is None:
            facts.set_length(B, C, da)

        # Parallel pairs: AB∥DC and BC∥AD
        facts.add_parallel((A, B), (D, C))
        facts.add_parallel((B, C), (A, D))

        # Four right angles (one at each vertex)
        for (V, X, Y) in ((A, D, B), (B, A, C), (C, B, D), (D, C, A)):
            facts.add_right_angle(V, X, Y)
            facts.add_perp((V, X), (V, Y))

        # Plane
        plane_name = "(" + "".join(self.in_plane) + ")"
        pid = facts.add_plane(plane_name, list(self.vertices) + list(self.in_plane))
        self.plane_name = plane_name
        self.plane_id = pid
