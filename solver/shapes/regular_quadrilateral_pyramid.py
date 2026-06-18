"""Regular quadrilateral pyramid — structural facts.

Convention: ``vertices = [A, B, C, D, S]`` where ABCD is the square base
(in cyclic order) and S is the apex.

Structural facts emitted:
- All 4 base edges: |AB| = |BC| = |CD| = |DA| = a  (base side)
- All 4 lateral edges: |SA| = |SB| = |SC| = |SD| = l  (lateral edge length)
- Base diagonals: |AC| = |BD| = a√2
- Base plane (ABCD) and 4 lateral face planes
- Base diagonals are perpendicular (diagonals of a square)
- Diagonals bisect each other: O = midpoint of AC and BD (if O provided)
- SO ⊥ plane(ABCD) where O is the center of the base (if O provided)
- Right angles at base: adjacent base edges are perpendicular (square)
- Lateral faces are isosceles triangles (emits equal lateral sides)

``apex_to_center``: optional distance from apex S to center O.
``side``: base side length (sympy expression or str).
``lateral``: lateral edge length (if given; otherwise derived if apex_to_center given).
"""

from __future__ import annotations

from typing import Optional

import sympy as sp


class RegularQuadrilateralPyramid:
    SHAPE = "regular_quadrilateral_pyramid"

    def __init__(self, vertices: list,
                 side,
                 lateral=None,
                 apex_to_center=None,
                 center_vertex: Optional[str] = None):
        if len(vertices) != 5:
            raise ValueError("a regular quadrilateral pyramid needs 5 vertices (ABCD + S)")
        self.vertices = list(vertices)
        self.base = list(vertices[0:4])
        self.apex = vertices[4]
        self.side = sp.sympify(side)
        self.center_vertex = center_vertex

        a = self.side
        # Lateral edge from apex_to_center and base geometry
        if lateral is not None:
            self.lateral = sp.sympify(lateral)
        elif apex_to_center is not None:
            h = sp.sympify(apex_to_center)
            # half-diagonal of square base = a√2/2
            self.lateral = sp.simplify(sp.sqrt(h ** 2 + (a * sp.sqrt(2) / 2) ** 2))
        else:
            self.lateral = None

        self.apex_to_center = sp.sympify(apex_to_center) if apex_to_center is not None else None

    def populate(self, facts) -> None:
        A, B, C, D = self.base
        S = self.apex
        a = self.side

        # Base edges
        for (p, q) in [(A, B), (B, C), (C, D), (D, A)]:
            facts.set_length(p, q, a)

        # Base diagonals
        facts.set_length(A, C, sp.simplify(a * sp.sqrt(2)))
        facts.set_length(B, D, sp.simplify(a * sp.sqrt(2)))

        # Lateral edges
        if self.lateral is not None:
            for base_v in self.base:
                facts.set_length(S, base_v, self.lateral)

        # Base plane
        base_name = "".join(self.base)
        facts.add_plane(base_name, set(self.base))

        # 4 lateral face planes
        for i in range(4):
            j = (i + 1) % 4
            face_verts = (self.base[i], self.base[j], S)
            face_name = "".join(face_verts)
            facts.add_plane(face_name, set(face_verts))

        # Square base: right angles at each vertex (adjacent edges perpendicular)
        for i in range(4):
            j = (i + 1) % 4
            k = (i - 1) % 4
            facts.add_right_angle(self.base[i], self.base[j], self.base[k])
            facts.add_perp((self.base[i], self.base[j]), (self.base[i], self.base[k]))

        # Diagonals of square are perpendicular (at crossing point — but we
        # don't know the crossing point label unless center_vertex is given)

        # Apex over center: SO ⊥ base
        if self.center_vertex is not None:
            O = self.center_vertex
            base_pid = facts.plane_id("".join(self.base))
            if base_pid is not None:
                facts.add_line_perp_plane((S, O), base_pid)
            # O is midpoint of both diagonals
            facts.add_midpoint(O, A, C, given=True)
            facts.add_midpoint(O, B, D, given=True)
            facts.add_collinear([A, O, C])
            facts.add_collinear([B, O, D])
            # |OA| = |OC| = a√2/2, |OB| = |OD| = a√2/2
            half_diag = sp.simplify(a * sp.sqrt(2) / 2)
            facts.set_length(O, A, half_diag)
            facts.set_length(O, C, half_diag)
            facts.set_length(O, B, half_diag)
            facts.set_length(O, D, half_diag)
            # apex to center distance
            if self.apex_to_center is not None:
                facts.set_length(S, O, self.apex_to_center)
            elif self.lateral is not None:
                so = sp.simplify(sp.sqrt(self.lateral ** 2 - half_diag ** 2))
                facts.set_length(S, O, so)

        # Parallel base edges: AB ∥ DC, BC ∥ AD
        facts.add_parallel((A, B), (D, C))
        facts.add_parallel((B, C), (A, D))
