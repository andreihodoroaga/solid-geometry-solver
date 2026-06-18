"""Right triangular prism — generic (base not assumed equilateral).

Convention: ``vertices = [A, B, C, A', B', C']`` where ABC is the bottom
triangle (cyclic) and A'B'C' is the top triangle with A' above A, etc.

Unlike RegularTriangularPrism, the base side lengths are NOT assumed equal
to each other — each base edge gets its own symbolic length. This is the
right shape for problems where regularity of the base is the *goal*, not
a hypothesis.

Emitted facts:
- 3 lateral edges all equal to a common height ``h``.
- Each base edge equals its top counterpart (|A'B'|=|AB|, etc.).
- 5 face planes (bottom, top, 3 lateral rectangles) registered.
- Lateral edges ⊥ bottom plane and ⊥ top plane.
- Right angles at each vertex of each lateral rectangle.
- Top base edges ∥ corresponding bottom base edges.
- Lateral edges pairwise parallel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp


@dataclass(frozen=True)
class PrismFace:
    name: str
    vertices: tuple


class RightTriangularPrism:
    SHAPE = "right_triangular_prism"

    def __init__(self, vertices: list, height=None):
        if len(vertices) != 6:
            raise ValueError("a triangular prism needs 6 vertices")
        self.vertices = list(vertices)
        self.bottom = list(vertices[0:3])
        self.top = list(vertices[3:6])
        self.height = (sp.Symbol("h", positive=True)
                       if height is None else sp.sympify(height))
        # Per-edge symbolic base side lengths (NOT equated to each other).
        self._base_side_syms = {
            frozenset({self.bottom[i], self.bottom[(i + 1) % 3]}):
                sp.Symbol(f"s_{self.bottom[i]}{self.bottom[(i + 1) % 3]}",
                            positive=True)
            for i in range(3)
        }
        self._faces = self._enumerate_faces()

    def _enumerate_faces(self) -> list:
        faces = [PrismFace("bottom", tuple(self.bottom)),
                  PrismFace("top", tuple(self.top))]
        for i in range(3):
            j = (i + 1) % 3
            faces.append(PrismFace(
                f"side_{i}",
                (self.bottom[i], self.bottom[j], self.top[j], self.top[i])
            ))
        return faces

    def populate(self, facts) -> None:
        h = self.height

        # Base edge lengths (unique per edge) + top edge mirrors bottom.
        for i in range(3):
            B_i, B_j = self.bottom[i], self.bottom[(i + 1) % 3]
            T_i, T_j = self.top[i], self.top[(i + 1) % 3]
            s = self._base_side_syms[frozenset({B_i, B_j})]
            facts.set_length(B_i, B_j, s)
            facts.set_length(T_i, T_j, s)

        # Lateral edge lengths (all equal height).
        for i in range(3):
            facts.set_length(self.bottom[i], self.top[i], h)

        # Face planes.
        for face in self._faces:
            name = "".join(face.vertices)
            facts.add_plane(name, set(face.vertices))

        # Lateral ⊥ base & top.
        bot_pid = facts.plane_id("".join(self.bottom))
        top_pid = facts.plane_id("".join(self.top))
        for i in range(3):
            bot, top = self.bottom[i], self.top[i]
            if bot_pid is not None:
                facts.add_line_perp_plane((bot, top), bot_pid)
            if top_pid is not None:
                facts.add_line_perp_plane((bot, top), top_pid)

        # Right angles at every corner of every lateral rectangle.
        for face in self._faces:
            if not face.name.startswith("side_"):
                continue
            v = face.vertices
            rectangle_pairs = [
                (v[0], v[1], v[3]),
                (v[1], v[0], v[2]),
                (v[2], v[3], v[1]),
                (v[3], v[2], v[0]),
            ]
            for (vertex, nb1, nb2) in rectangle_pairs:
                facts.add_right_angle(vertex, nb1, nb2)
                facts.add_perp((vertex, nb1), (vertex, nb2))

        # Lateral edges pairwise parallel.
        lat_pairs = [(self.bottom[i], self.top[i]) for i in range(3)]
        for i in range(len(lat_pairs)):
            for j in range(i + 1, len(lat_pairs)):
                facts.add_parallel(lat_pairs[i], lat_pairs[j])

        # Top edge ∥ corresponding bottom edge.
        for i in range(3):
            j = (i + 1) % 3
            facts.add_parallel((self.bottom[i], self.bottom[j]),
                                (self.top[i], self.top[j]))

        # Register lateral faces as Rectangle shapes so theorems that
        # distinguish "diagonals" from "sides" via shape lookup behave.
        from .rectangle import Rectangle
        for face in self._faces:
            if not face.name.startswith("side_"):
                continue
            v = face.vertices
            base_edge_key = frozenset({v[0], v[1]})
            s_edge = self._base_side_syms[base_edge_key]
            rect = Rectangle(
                vertices_cyclic=list(v),
                side_lengths={"".join(sorted([v[0], v[1]])): s_edge,
                              "".join(sorted([v[1], v[2]])): h},
                in_plane=list(v),
            )
            facts.shapes[f"rect_{''.join(v)}"] = rect
