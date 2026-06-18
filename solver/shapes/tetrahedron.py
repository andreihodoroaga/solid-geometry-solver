"""Tetrahedron shape — structural facts.

General tetrahedron with 4 vertices A, B, C, D.

Convention: ``vertices = [A, B, C, D]``. No equality assumed on edges
unless ``regular=True`` is passed (all 6 edges equal) or
``orthocentric=True`` (all three pairs of opposite edges perpendicular:
AB⊥CD, AC⊥BD, AD⊥BC).

Structural facts emitted:
- 6 edge lengths (from side_lengths dict, or all equal to ``side`` if regular)
- 4 face planes: (BCD), (ACD), (ABD), (ABC)
- If orthocentric=True: three opposite-edge perpendicularity facts
- If regular=True: all edge lengths equal + all 4 faces equilateral
"""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import sympy as sp


class Tetrahedron:
    SHAPE = "tetrahedron"

    # Pairs of opposite edges: {0,1}↔{2,3}, {0,2}↔{1,3}, {0,3}↔{1,2}
    OPPOSITE_PAIRS = [
        ((0, 1), (2, 3)),
        ((0, 2), (1, 3)),
        ((0, 3), (1, 2)),
    ]

    def __init__(self, vertices: list,
                 side_lengths: Optional[dict] = None,
                 side: Optional[sp.Expr] = None,
                 regular: bool = False,
                 orthocentric: bool = False):
        if len(vertices) != 4:
            raise ValueError("a tetrahedron needs 4 vertices")
        self.vertices = list(vertices)
        self.regular = regular
        self.orthocentric = orthocentric

        # Build edge-length dictionary
        self._edge_lengths: dict = {}
        A, B, C, D = self.vertices
        if regular:
            s = sp.sympify(side) if side is not None else sp.Symbol("s", positive=True)
            for e in combinations([A, B, C, D], 2):
                self._edge_lengths[frozenset(e)] = s
        elif side_lengths:
            for k, v in side_lengths.items():
                # k is a 2-character string like "AB" or a tuple
                if isinstance(k, str):
                    pts = list(k)
                else:
                    pts = list(k)
                self._edge_lengths[frozenset(pts)] = sp.sympify(v)

        self._faces = self._enumerate_faces()

    def _enumerate_faces(self) -> list:
        A, B, C, D = self.vertices
        return [
            (B, C, D),
            (A, C, D),
            (A, B, D),
            (A, B, C),
        ]

    def length(self, p, q) -> Optional[sp.Expr]:
        return self._edge_lengths.get(frozenset({p, q}))

    def opposite_edges(self):
        """Yield ((p1, p2), (p3, p4)) for each of the 3 opposite-edge pairs."""
        for (i, j), (k, l) in self.OPPOSITE_PAIRS:
            yield (
                (self.vertices[i], self.vertices[j]),
                (self.vertices[k], self.vertices[l]),
            )

    def populate(self, facts) -> None:
        # Edge lengths
        for e, L in self._edge_lengths.items():
            p, q = sorted(e)
            facts.set_length(p, q, L)

        # Face planes
        for face in self._faces:
            name = "".join(face)
            facts.add_plane(name, set(face))

        # Orthocentric: each pair of opposite edges is perpendicular
        if self.orthocentric:
            for (e1, e2) in self.opposite_edges():
                facts.add_perp(e1, e2)
