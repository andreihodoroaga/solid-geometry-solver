"""Parallelogram (2D planar figure) — structural facts.

Convention: ``vertices_cyclic = [A, B, C, D]`` in cyclic order with AB ∥ DC
and AD ∥ BC (standard labelling).

Structural facts emitted:
- Two parallel pairs: AB ∥ DC, AD ∥ BC
- Opposite side lengths equal: |AB| = |DC|, |AD| = |BC|
- If side_lengths provided: emits those lengths
- If angle_A_degrees provided: emits the angle ∠DAB = angle_A_degrees and
  the supplementary angle ∠ABC = 180 − angle_A_degrees
- If diagonal_lengths provided: emits |AC| and |BD|
- If right_angle_at provided (== some vertex): all 4 right angles
  (making it a rectangle — convenient flag)
- In-plane membership
"""

from __future__ import annotations

from typing import Optional

import sympy as sp


class Parallelogram:
    SHAPE = "parallelogram"

    def __init__(self,
                 vertices_cyclic: list,
                 side_lengths: Optional[dict] = None,
                 angle_A_degrees=None,
                 diagonal_lengths: Optional[dict] = None,
                 right_angle_at: Optional[str] = None,
                 in_plane: Optional[list] = None):
        if len(vertices_cyclic) != 4:
            raise ValueError("a parallelogram needs 4 vertices")
        self.vertices = list(vertices_cyclic)
        A, B, C, D = self.vertices
        self.side_lengths = {}
        if side_lengths:
            for k, v in side_lengths.items():
                if isinstance(k, str):
                    pts = tuple(sorted(k))
                else:
                    pts = tuple(sorted(k))
                self.side_lengths[frozenset(pts)] = sp.sympify(v)
        self.angle_A_degrees = sp.sympify(angle_A_degrees) if angle_A_degrees is not None else None
        self.diagonal_lengths = diagonal_lengths
        self.right_angle_at = right_angle_at
        self.in_plane = in_plane

    def populate(self, facts) -> None:
        A, B, C, D = self.vertices

        # Parallel pairs
        facts.add_parallel((A, B), (D, C))
        facts.add_parallel((A, D), (B, C))

        # Side lengths
        for k, v in self.side_lengths.items():
            p, q = sorted(k)
            facts.set_length(p, q, v)

        # Opposite sides equal (derive from explicit lengths if available)
        ab = facts.length(A, B)
        dc = facts.length(D, C)
        if ab is not None and dc is None:
            facts.set_length(D, C, ab)
        elif dc is not None and ab is None:
            facts.set_length(A, B, dc)

        ad = facts.length(A, D)
        bc = facts.length(B, C)
        if ad is not None and bc is None:
            facts.set_length(B, C, ad)
        elif bc is not None and ad is None:
            facts.set_length(A, D, bc)

        # Diagonal lengths
        if self.diagonal_lengths:
            for k, v in self.diagonal_lengths.items():
                pts = list(k) if not isinstance(k, str) else list(k)
                facts.set_length(pts[0], pts[1], sp.sympify(v))

        # Angle at A
        if self.angle_A_degrees is not None:
            deg = self.angle_A_degrees
            facts.set_angle(D, A, B, deg)
            # Supplementary angle at B
            supp = sp.simplify(sp.Integer(180) - deg)
            facts.set_angle(A, B, C, supp)
            facts.set_angle(D, C, B, deg)   # opposite angle = same
            facts.set_angle(B, D, C, supp)  # adjacent = supplementary (approx)

        # Right angles (rectangle flag)
        if self.right_angle_at is not None:
            for vertex in self.vertices:
                i = self.vertices.index(vertex)
                nb1 = self.vertices[(i - 1) % 4]
                nb2 = self.vertices[(i + 1) % 4]
                facts.add_right_angle(vertex, nb1, nb2)
                facts.add_perp((vertex, nb1), (vertex, nb2))

        # In-plane membership
        if self.in_plane is not None:
            plane_name = "(" + "".join(self.in_plane) + ")"
            facts.add_plane(plane_name, list(self.vertices) + list(self.in_plane))
        else:
            plane_name = "(" + "".join(self.vertices) + ")"
            facts.add_plane(plane_name, list(self.vertices))
