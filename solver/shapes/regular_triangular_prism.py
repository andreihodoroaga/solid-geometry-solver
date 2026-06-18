"""Regular triangular prism — structural facts.

Convention: ``vertices = [A, B, C, A', B', C']`` where ABC is the bottom
equilateral triangle (in cyclic order) and A'B'C' is the top equilateral
triangle with A' directly above A, B' above B, C' above C.

No coordinates. Structural facts emitted:
- All 3 bottom edges: |AB| = |BC| = |CA| = s  (base side)
- All 3 top edges:    |A'B'| = |B'C'| = |C'A'| = s
- All 3 lateral edges: |AA'| = |BB'| = |CC'| = h  (height)
- Right angles at each lateral vertex between the lateral edge and each
  adjacent base edge  (lateral edges ⊥ base plane)
- 5 face planes: bottom (ABC), top (A'B'C'), three lateral rectangles
- Bottom and top planes registered
- Each lateral face is a rectangle: 4 right angles at its corners
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp


@dataclass(frozen=True)
class PrismFace:
    name: str
    vertices: tuple


class RegularTriangularPrism:
    SHAPE = "regular_triangular_prism"

    def __init__(self, vertices: list, base_side=None, height=None):
        """
        vertices: [A, B, C, A', B', C'] — bottom triangle then top triangle.
        base_side: optional sympy expression or numeric length of each base edge.
        height: optional sympy expression or numeric length of each lateral edge.
        """
        if len(vertices) != 6:
            raise ValueError("a triangular prism needs 6 vertices")
        self.vertices = list(vertices)
        self.bottom = list(vertices[0:3])   # A, B, C
        self.top = list(vertices[3:6])      # A', B', C'
        self.base_side = (sp.Symbol("a", positive=True)
                          if base_side is None else sp.sympify(base_side))
        self.height = (sp.Symbol("h", positive=True)
                       if height is None else sp.sympify(height))
        self._faces = self._enumerate_faces()
        self._edges = self._enumerate_edges()

    # ---- enumerations ----

    def _enumerate_edges(self) -> list:
        """Return all 9 edges as frozensets."""
        edges = []
        # Bottom triangle
        for i in range(3):
            edges.append(frozenset({self.bottom[i], self.bottom[(i + 1) % 3]}))
        # Top triangle
        for i in range(3):
            edges.append(frozenset({self.top[i], self.top[(i + 1) % 3]}))
        # Lateral edges
        for i in range(3):
            edges.append(frozenset({self.bottom[i], self.top[i]}))
        return edges

    def _enumerate_faces(self) -> list:
        faces = [
            PrismFace("bottom", tuple(self.bottom)),
            PrismFace("top", tuple(self.top)),
        ]
        for i in range(3):
            j = (i + 1) % 3
            faces.append(PrismFace(
                f"side_{i}",
                (self.bottom[i], self.bottom[j], self.top[j], self.top[i])
            ))
        return faces

    def is_base_edge(self, p, q) -> bool:
        e = frozenset({p, q})
        bot_edges = {frozenset({self.bottom[i], self.bottom[(i + 1) % 3]}) for i in range(3)}
        top_edges = {frozenset({self.top[i], self.top[(i + 1) % 3]}) for i in range(3)}
        return e in bot_edges | top_edges

    def is_lateral_edge(self, p, q) -> bool:
        e = frozenset({p, q})
        return e in {frozenset({self.bottom[i], self.top[i]}) for i in range(3)}

    def length(self, p, q) -> Optional[sp.Expr]:
        if self.is_base_edge(p, q):
            return self.base_side
        if self.is_lateral_edge(p, q):
            return self.height
        return None

    def vertical_pairs(self) -> list:
        """Return (bottom, top) pairs for each lateral edge."""
        return [(self.bottom[i], self.top[i]) for i in range(3)]

    def bottom_face_name(self) -> str:
        return "".join(self.bottom)

    def top_face_name(self) -> str:
        return "".join(self.top)

    def face_containing(self, *points) -> Optional[PrismFace]:
        s = set(points)
        for f in self._faces:
            if s.issubset(set(f.vertices)):
                return f
        return None

    def lateral_face_containing(self, p, q) -> Optional[PrismFace]:
        """Return the lateral rectangular face containing both p and q."""
        for f in self._faces:
            if f.name.startswith("side_") and p in f.vertices and q in f.vertices:
                return f
        return None

    # ---- emit structural facts ----

    def populate(self, facts) -> None:
        s = self.base_side
        h = self.height

        # Edge lengths
        for e in self._edges:
            p, q = sorted(e)
            if self.is_base_edge(p, q):
                facts.set_length(p, q, s)
            else:
                facts.set_length(p, q, h)

        # Face planes
        for face in self._faces:
            name = "".join(face.vertices)
            facts.add_plane(name, set(face.vertices))

        # Lateral edges ⊥ bottom plane and top plane
        bot_name = "".join(self.bottom)
        top_name = "".join(self.top)
        bot_pid = facts.plane_id(bot_name)
        top_pid = facts.plane_id(top_name)
        for bot, top in self.vertical_pairs():
            if bot_pid is not None:
                facts.add_line_perp_plane((bot, top), bot_pid)
            if top_pid is not None:
                facts.add_line_perp_plane((bot, top), top_pid)

        # Right angles: at each vertex of a lateral face, adjacent edges ⊥
        # Each lateral face is a rectangle ABBA' with AB=base edge, AA'=lateral edge
        for face in self._faces:
            if not face.name.startswith("side_"):
                continue
            v = face.vertices  # (B_i, B_j, T_j, T_i) where T=top
            # Pairs at each vertex of the rectangle
            rectangle_pairs = [
                (v[0], v[1], v[3]),  # at v[0]: edge to v[1] and edge to v[3]
                (v[1], v[0], v[2]),  # at v[1]: edge to v[0] and edge to v[2]
                (v[2], v[3], v[1]),  # at v[2]: edge to v[3] and edge to v[1]
                (v[3], v[2], v[0]),  # at v[3]: edge to v[2] and edge to v[0]
            ]
            for (vertex, nb1, nb2) in rectangle_pairs:
                facts.add_right_angle(vertex, nb1, nb2)
                facts.add_perp((vertex, nb1), (vertex, nb2))

        # Parallel: each lateral edge is parallel to all other lateral edges
        lat_pairs = self.vertical_pairs()
        for i in range(len(lat_pairs)):
            for j in range(i + 1, len(lat_pairs)):
                facts.add_parallel(lat_pairs[i], lat_pairs[j])

        # Parallel: top base edges ∥ corresponding bottom base edges
        for i in range(3):
            j = (i + 1) % 3
            bot_edge = (self.bottom[i], self.bottom[j])
            top_edge = (self.top[i], self.top[j])
            facts.add_parallel(bot_edge, top_edge)

        # Register each lateral face as a Rectangle shape so theorems that
        # need to distinguish "real diagonals" from "parallel sides" can
        # consult the cyclic vertex order.
        from .rectangle import Rectangle
        for face in self._faces:
            if not face.name.startswith("side_"):
                continue
            v = face.vertices  # (B_i, B_j, T_j, T_i)
            rect = Rectangle(
                vertices_cyclic=list(v),
                side_lengths={"".join(sorted([v[0], v[1]])): s,
                              "".join(sorted([v[1], v[2]])): h},
                in_plane=list(v),
            )
            facts.shapes[f"rect_{''.join(v)}"] = rect
