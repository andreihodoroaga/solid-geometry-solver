"""Rectangular parallelepiped (box) shape model.

vertices = [A, B, C, D, A', B', C', D'] where ABCD is the bottom face in
cyclic order and A'B'C'D' the top face, top[i] directly above bottom[i].

Three possibly distinct edge groups:
  AB = CD = A'B' = C'D' = 'a'   (width)
  BC = DA = B'C' = D'A' = 'b'   (depth)
  AA' = BB' = CC' = DD' = 'c'   (height)

If no edge_lengths are given, symbolic symbols a, b, c are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp


@dataclass(frozen=True)
class Face:
    name: str
    vertices: tuple  # 4 vertices in cyclic order


class RectangularParallelepiped:
    SHAPE = "rectangular_parallelepiped"

    def __init__(self, vertices: list, edge_lengths: Optional[dict] = None):
        if len(vertices) != 8:
            raise ValueError("a rectangular parallelepiped needs 8 vertices")
        self.vertices = list(vertices)
        self.bottom = list(vertices[0:4])
        self.top = list(vertices[4:8])

        if edge_lengths:
            a = sp.sympify(edge_lengths.get("a", "a"))
            b = sp.sympify(edge_lengths.get("b", "b"))
            c = sp.sympify(edge_lengths.get("c", "c"))
        else:
            a = sp.Symbol("a", positive=True)
            b = sp.Symbol("b", positive=True)
            c = sp.Symbol("c", positive=True)
        self._a, self._b, self._c = a, b, c

        self._edges = self._enumerate_edges()
        self._faces = self._enumerate_faces()

    # ---- enumerations ----

    def _enumerate_edges(self) -> dict:
        """Map frozenset(p,q) -> sympy edge length."""
        bot, top = self.bottom, self.top
        a, b, c = self._a, self._b, self._c
        edges: dict = {}
        for i in range(4):
            j = (i + 1) % 4
            length = a if i % 2 == 0 else b
            edges[frozenset({bot[i], bot[j]})] = length
            edges[frozenset({top[i], top[j]})] = length
            edges[frozenset({bot[i], top[i]})] = c
        return edges

    def _enumerate_faces(self) -> list:
        bot, top = self.bottom, self.top
        faces = [
            Face("bottom", tuple(bot)),
            Face("top", tuple(top)),
        ]
        for i in range(4):
            j = (i + 1) % 4
            faces.append(Face(
                f"side_{i}",
                (bot[i], bot[j], top[j], top[i]),
            ))
        return faces

    # ---- public API ----

    def is_edge(self, p, q) -> bool:
        return frozenset({p, q}) in self._edges

    def edge_length(self, p, q) -> Optional[sp.Expr]:
        return self._edges.get(frozenset({p, q}))

    def face_containing(self, *points) -> Optional[Face]:
        s = set(points)
        for f in self._faces:
            if s.issubset(set(f.vertices)):
                return f
        return None

    def edges_at(self, V) -> list:
        """Return all edges (V, other) incident to V."""
        return [(V, next(iter(e - {V})))
                for e in self._edges if V in e]

    def vertical_pairs(self) -> list:
        return [(self.bottom[i], self.top[i]) for i in range(4)]

    def bottom_face_name(self) -> str:
        return "".join(self.bottom)

    def top_face_name(self) -> str:
        return "".join(self.top)

    def adjacent_edges_at(self, V) -> list[tuple]:
        """Return all pairs (e1_other, e2_other) where (V,e1) and (V,e2)
        are edges sharing a common face."""
        incident = self.edges_at(V)
        pairs = []
        from itertools import combinations
        for (_, X), (_, Y) in combinations(incident, 2):
            if self.face_containing(V, X, Y) is not None:
                pairs.append((X, Y))
        return pairs

    # ---- emit facts into a FactBase ----

    def populate(self, facts) -> None:
        """Emit structural facts:
        - Edge lengths (a, b, c symbolically)
        - Face planes
        - Lateral edges perpendicular to base and top planes
        """
        # Edge lengths
        for e, length in self._edges.items():
            p, q = tuple(e)
            facts.set_length(p, q, length)

        # Face planes
        for face in self._faces:
            face_name = "".join(face.vertices)
            facts.add_plane(face_name, set(face.vertices))

        # Lateral edges ⊥ bottom and top faces
        bot_name = self.bottom_face_name()
        top_name = self.top_face_name()
        bot_pid = facts.plane_id(bot_name)
        top_pid = facts.plane_id(top_name)
        for bot_v, top_v in self.vertical_pairs():
            if bot_pid is not None:
                facts.add_line_perp_plane((bot_v, top_v), bot_pid)
            if top_pid is not None:
                facts.add_line_perp_plane((bot_v, top_v), top_pid)

        # Parallel edge groups (same direction = same length group)
        bot, top = self.bottom, self.top
        a_edges = [(bot[0], bot[1]), (bot[2], bot[3]),
                   (top[0], top[1]), (top[2], top[3])]
        b_edges = [(bot[1], bot[2]), (bot[3], bot[0]),
                   (top[1], top[2]), (top[3], top[0])]
        c_edges = [(bot[i], top[i]) for i in range(4)]
        for group in (a_edges, b_edges, c_edges):
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    facts.add_parallel(group[i], group[j])
