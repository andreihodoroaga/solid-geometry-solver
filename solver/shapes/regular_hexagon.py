"""Regular hexagon (2D figure) — structural facts.

Convention: ``vertices_cyclic = [A, B, C, D, E, F]`` in cyclic order around
the hexagon. Side length ``s``.

Structural facts emitted (no coordinates):
- 6 sides, all of length ``s``.
- 6 short diagonals (skip one vertex: AC, BD, CE, DF, EA, FB), all of
  length ``s·√3``.
- 3 long diagonals (across center: AD, BE, CF), all of length ``2s``.
- The hexagon's plane (containing all 6 vertices).
- Opposite sides parallel (AB ∥ DE, BC ∥ EF, CD ∥ FA).
- Short diagonal parallels (AC ∥ FD, BD ∥ AE, CE ∥ BF).
- Each short diagonal is perpendicular to the side preceding its first
  vertex: BD ⊥ AB, CE ⊥ BC, DF ⊥ CD, EA ⊥ DE, FB ⊥ EF, AC ⊥ FA.
  Equivalently: BD is perpendicular to both AB and DE (= AB-parallel).
"""

from __future__ import annotations

from typing import Optional

import sympy as sp


class RegularHexagon:
    SHAPE = "regular_hexagon"

    def __init__(self, vertices_cyclic: list,
                 side_length: Optional[sp.Expr] = None,
                 in_plane: Optional[list] = None):
        if len(vertices_cyclic) != 6:
            raise ValueError("a regular hexagon has 6 vertices")
        self.vertices = list(vertices_cyclic)
        self.side_length = (sp.Symbol("s", positive=True)
                            if side_length is None
                            else sp.sympify(side_length))
        self.in_plane = list(in_plane) if in_plane else list(self.vertices)

    def populate(self, facts) -> None:
        V = self.vertices
        s = self.side_length

        # Sides
        for i in range(6):
            facts.set_length(V[i], V[(i + 1) % 6], s)

        # Short diagonals (skip one): length s√3
        s_sqrt3 = sp.simplify(s * sp.sqrt(3))
        for i in range(6):
            facts.set_length(V[i], V[(i + 2) % 6], s_sqrt3)

        # Long diagonals (across center): length 2s
        two_s = sp.simplify(2 * s)
        for i in range(3):
            facts.set_length(V[i], V[i + 3], two_s)

        # Plane
        plane_name = "(" + "".join(self.in_plane) + ")"
        pid = facts.add_plane(plane_name, list(self.vertices) + list(self.in_plane))
        self.plane_name = plane_name
        self.plane_id = pid

        # Opposite sides parallel (AB ∥ DE, BC ∥ EF, CD ∥ FA)
        for i in range(3):
            j = i + 3
            facts.add_parallel((V[i], V[(i + 1) % 6]),
                                (V[j], V[(j + 1) % 6]))

        # Short diagonal parallels: AC ∥ FD, BD ∥ AE, CE ∥ BF
        for i in range(3):
            d1 = (V[i], V[(i + 2) % 6])
            d2 = (V[(i + 5) % 6], V[(i + 3) % 6])
            facts.add_parallel(d1, d2)

        # Short diagonal perpendicular to preceding side and to its parallel:
        # BD ⊥ AB, BD ⊥ DE; CE ⊥ BC, CE ⊥ EF; ...
        for i in range(6):
            # short diagonal V[i] V[i+2]
            d = (V[i], V[(i + 2) % 6])
            # preceding side V[i-1] V[i] and its parallel V[i+2] V[i+3]
            s1 = (V[(i - 1) % 6], V[i])
            s2 = (V[(i + 2) % 6], V[(i + 3) % 6])
            facts.add_perp(d, s1)
            facts.add_perp(d, s2)

        # Long diagonal perpendicular to two opposite short diagonals.
        # Per indexing (V0..V5), long V_i V_{i+3} is perpendicular to short
        # diagonals V_{i+1} V_{i+5} (the one at 90° from V_i V_{i+3}) and
        # parallel short V_{i+2} V_{i+4} (180° rotated, same direction).
        # Equivalently: AD ⊥ BF and AD ⊥ CE; BE ⊥ CA and BE ⊥ DF;
        # CF ⊥ DB and CF ⊥ EA.
        for i in range(3):
            long_d = (V[i], V[i + 3])
            short1 = (V[(i + 1) % 6], V[(i + 5) % 6])
            short2 = (V[(i + 2) % 6], V[(i + 4) % 6])
            facts.add_perp(long_d, short1)
            facts.add_perp(long_d, short2)

        # Long diagonal parallel to the two sides perpendicular to it across
        # the hexagon. AD ∥ BC and AD ∥ EF; BE ∥ CD and BE ∥ FA;
        # CF ∥ DE and CF ∥ AB.
        for i in range(3):
            long_d = (V[i], V[i + 3])
            side1 = (V[(i + 1) % 6], V[(i + 2) % 6])
            side2 = (V[(i + 4) % 6], V[(i + 5) % 6])
            facts.add_parallel(long_d, side1)
            facts.add_parallel(long_d, side2)
