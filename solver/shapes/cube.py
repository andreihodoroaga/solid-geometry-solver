"""Structural cube model.

Vertices interpreted by labelling convention: ``vertices = [A, B, C, D,
A', B', C', D']`` with ABCD the bottom face in cyclic order and A'B'C'D' the
top face in the same cyclic order so that top[i] sits directly above
bottom[i]. Everything below is derived from that convention.

No coordinates. No dot products. The only "geometry" we use is structural:
which vertices are adjacent, which face contains which four vertices, which
edge is normal to which face.

Lengths are symbolic: edges have length ``a``, face diagonals ``a√2``, space
diagonals ``a√3``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp


@dataclass(frozen=True)
class Face:
    name: str
    vertices: tuple  # 4 vertices in cyclic order


class Cube:
    SHAPE = "cube"

    def __init__(self, vertices: list, edge_length=None):
        if len(vertices) != 8:
            raise ValueError("a cube needs 8 vertices")
        self.vertices = list(vertices)
        self.bottom = list(vertices[0:4])
        self.top = list(vertices[4:8])
        self.edge_length = _positive_length_expr(edge_length, default="a")
        self._edges = self._enumerate_edges()
        self._faces = self._enumerate_faces()
        self._face_diagonals = self._enumerate_face_diagonals()
        self._space_diagonals = self._enumerate_space_diagonals()

    # ---- enumerations ----
    def _enumerate_edges(self) -> set:
        edges: set = set()
        for i in range(4):
            edges.add(frozenset({self.bottom[i], self.bottom[(i + 1) % 4]}))
            edges.add(frozenset({self.top[i], self.top[(i + 1) % 4]}))
            edges.add(frozenset({self.bottom[i], self.top[i]}))
        return edges

    def _enumerate_faces(self) -> list:
        faces = [Face("bottom", tuple(self.bottom)), Face("top", tuple(self.top))]
        for i in range(4):
            j = (i + 1) % 4
            faces.append(Face(f"side_{i}",
                              (self.bottom[i], self.bottom[j], self.top[j], self.top[i])))
        return faces

    def _enumerate_face_diagonals(self) -> set:
        diagonals: set = set()
        for face in self._faces:
            v = face.vertices
            diagonals.add(frozenset({v[0], v[2]}))
            diagonals.add(frozenset({v[1], v[3]}))
        return diagonals

    def _enumerate_space_diagonals(self) -> set:
        diagonals: set = set()
        for i in range(4):
            diagonals.add(frozenset({self.bottom[i], self.top[(i + 2) % 4]}))
        return diagonals

    # ---- public API ----
    def is_edge(self, p, q) -> bool:
        return frozenset({p, q}) in self._edges

    def is_face_diagonal(self, p, q) -> bool:
        return frozenset({p, q}) in self._face_diagonals

    def is_space_diagonal(self, p, q) -> bool:
        return frozenset({p, q}) in self._space_diagonals

    def length(self, p, q) -> Optional[sp.Expr]:
        if p == q:
            return sp.Integer(0)
        a = self.edge_length
        if self.is_edge(p, q):
            return a
        if self.is_face_diagonal(p, q):
            return a * sp.sqrt(2)
        if self.is_space_diagonal(p, q):
            return a * sp.sqrt(3)
        return None

    def face_name(self, *points) -> Optional[str]:
        """Return the face name containing all the given points (must be cube
        vertices), or None."""
        s = set(points)
        for f in self._faces:
            if s.issubset(set(f.vertices)):
                return "".join(f.vertices)
        return None

    def face_containing(self, *points) -> Optional[Face]:
        s = set(points)
        for f in self._faces:
            if s.issubset(set(f.vertices)):
                return f
        return None

    def right_angle_justification(self, V, X, Y) -> Optional[str]:
        """If angle XVY is 90° by cube structure, return an 8th-grade
        justification string. Else None."""
        if V not in self.vertices or X not in self.vertices or Y not in self.vertices:
            return None
        if X == Y:
            return None
        vx_edge = self.is_edge(V, X)
        vx_diag = self.is_face_diagonal(V, X)
        vy_edge = self.is_edge(V, Y)
        vy_diag = self.is_face_diagonal(V, Y)
        if vx_edge and vy_edge:
            return (f"edges {V}{X} and {V}{Y} meet at vertex {V} of the cube, "
                    f"so they are perpendicular")
        if vx_edge and vy_diag:
            for face in self._faces:
                if V in face.vertices and Y in face.vertices and X not in face.vertices:
                    return (f"edge {V}{X} is perpendicular to face "
                            f"{''.join(face.vertices)} of the cube, and face "
                            f"diagonal {V}{Y} lies in that face")
        if vy_edge and vx_diag:
            for face in self._faces:
                if V in face.vertices and X in face.vertices and Y not in face.vertices:
                    return (f"edge {V}{Y} is perpendicular to face "
                            f"{''.join(face.vertices)} of the cube, and face "
                            f"diagonal {V}{X} lies in that face")
        return None

    # ---- shape predicates needed by theorems ----
    def edges_at(self, V) -> list:
        """Return the 3 cube edges incident to V as (V, other) tuples."""
        return [(V, next(iter(e - {V}))) for e in self._edges if V in e]

    def face_diagonals_at(self, V) -> list:
        return [(V, next(iter(d - {V}))) for d in self._face_diagonals if V in d]

    def vertical_pairs(self) -> list:
        """Return the 4 (bottom, top) pairs forming vertical edges."""
        return [(self.bottom[i], self.top[i]) for i in range(4)]

    def bottom_face_name(self) -> str:
        return "".join(self.bottom)

    def top_face_name(self) -> str:
        return "".join(self.top)

    def side_faces(self):
        return [f for f in self._faces if f.name.startswith("side_")]

    # ---- emit facts into a FactBase ----
    def populate(self, facts) -> None:
        """Emit the structural facts every cube ALWAYS has:
        - all 12 edges have length `a`
        - the 6 face planes (bottom, top, four sides), each populated with its
          4 vertices

        Face/space diagonal lengths and cube right angles remain DERIVED: the
        engine fires theorems against them on demand. Keeping them out of the
        eager populate cleans up the trace.
        """
        a = self.edge_length
        for e in self._edges:
            p, q = tuple(e)
            facts.set_length(p, q, a)
        # Plane for every cube face.
        for face in self._faces:
            face_name = "".join(face.vertices)
            facts.add_plane(face_name, set(face.vertices))


def _positive_length_expr(value, default: str):
    if value is None:
        return sp.Symbol(default, positive=True)
    if isinstance(value, str) and value.isidentifier():
        return sp.Symbol(value, positive=True)
    return sp.sympify(value)
