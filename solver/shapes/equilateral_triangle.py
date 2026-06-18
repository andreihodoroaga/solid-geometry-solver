"""Equilateral triangle shape model.

vertices = [A, B, C] in cyclic order. All sides equal, all angles 60°.
"""

from __future__ import annotations

from dataclasses import dataclass

import sympy as sp


class EquilateralTriangle:
    SHAPE = "equilateral_triangle"

    def __init__(self, vertices: list, side_length, in_plane: list):
        if len(vertices) != 3:
            raise ValueError("equilateral triangle needs exactly 3 vertices")
        self.vertices = list(vertices)
        self.side_length = sp.sympify(side_length)
        self.in_plane = list(in_plane)

    def populate(self, facts) -> None:
        s = self.side_length
        A, B, C = self.vertices
        facts.set_length(A, B, s)
        facts.set_length(B, C, s)
        facts.set_length(A, C, s)
        plane_name = "".join(self.in_plane)
        facts.add_plane(plane_name, set(self.in_plane))
