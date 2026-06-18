"""Rhombus (2D planar figure) — structural facts.

A rhombus is a parallelogram with all four sides equal in length, and with
perpendicular diagonals. Convention: ``vertices_cyclic = [A, B, C, D]`` in
cyclic order with AB ∥ DC and AD ∥ BC.

Structural facts emitted (in addition to the parallelogram facts):
- All four sides equal: |AB| = |BC| = |CD| = |DA|
- Diagonals AC and BD are perpendicular (as lines through their crossing
  point — emitted as a perpendicularity between the diagonal segments)
"""

from __future__ import annotations

from typing import Optional

import sympy as sp

from .parallelogram import Parallelogram


class Rhombus(Parallelogram):
    SHAPE = "rhombus"

    def __init__(self,
                 vertices_cyclic: list,
                 side_length=None,
                 side_lengths: Optional[dict] = None,
                 angle_A_degrees=None,
                 diagonal_lengths: Optional[dict] = None,
                 in_plane: Optional[list] = None):
        # If a single side_length is given, expand to all four sides for the
        # parent Parallelogram.
        merged: dict = {}
        if side_lengths:
            for k, v in side_lengths.items():
                merged[frozenset(k)] = sp.sympify(v)
        if side_length is not None:
            s = sp.sympify(side_length)
            A, B, C, D = vertices_cyclic
            for pair in ((A, B), (B, C), (C, D), (D, A)):
                merged[frozenset(pair)] = s
        super().__init__(
            vertices_cyclic=vertices_cyclic,
            side_lengths={tuple(sorted(k)): v for k, v in merged.items()} or None,
            angle_A_degrees=angle_A_degrees,
            diagonal_lengths=diagonal_lengths,
            in_plane=in_plane,
        )
        self.side_length = sp.sympify(side_length) if side_length is not None else None

    def populate(self, facts) -> None:
        super().populate(facts)
        A, B, C, D = self.vertices

        # Equalize all four sides to whichever single length is known.
        sides = [(A, B), (B, C), (C, D), (D, A)]
        known = None
        for p, q in sides:
            L = facts.length(p, q)
            if L is not None:
                known = L
                break
        if known is not None:
            for p, q in sides:
                if facts.length(p, q) is None:
                    facts.set_length(p, q, known)

        # Diagonals of a rhombus are perpendicular.
        facts.add_perp((A, C), (B, D))
