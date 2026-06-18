"""Right triangle shape: three vertices, right angle at one, with optional
hypotenuse length and angle tangents given."""

from __future__ import annotations

import sympy as sp

from ..factbase import FactBase


class RightTriangle:
    def __init__(self, vertices, right_angle_at, in_plane,
                 side_lengths=None, angle_tangents=None):
        self.vertices = list(vertices)
        self.right_angle_at = right_angle_at
        self.in_plane = list(in_plane)
        self.side_lengths = {k: sp.sympify(v) for k, v in (side_lengths or {}).items()}
        self.angle_tangents = {k: sp.sympify(v) for k, v in (angle_tangents or {}).items()}

    def populate(self, facts: FactBase) -> None:
        plane_name = "(" + "".join(self.in_plane) + ")"
        facts.add_plane(plane_name, self.in_plane)

        V = self.right_angle_at
        others = [p for p in self.vertices if p != V]
        A, B = others[0], others[1]
        facts.add_right_angle(V, A, B)
        facts.add_perp((V, A), (V, B))

        for seg_str, val in self.side_lengths.items():
            pts = list(seg_str)
            facts.set_length(pts[0], pts[1], val)
