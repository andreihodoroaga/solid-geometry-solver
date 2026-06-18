"""Generic pyramid — structural facts only.

Convention: ``vertices = [S, V1, V2, ..., Vn]`` where S is the apex (first)
and V1..Vn are the base vertices in cyclic order. The base polygon's type
(rhombus, rectangle, regular hexagon, etc.) is registered separately as a
``planar_figure``; this shape only declares the apex-and-base structure.

Structural facts emitted:
- Base plane through the base vertices.
- One lateral face plane per cyclic-adjacent pair of base vertices, containing
  that pair plus the apex.

No edge lengths, perpendicularities, or symmetries are emitted: a generic
pyramid has no apex-over-center property. Specialized subtypes
(e.g. ``regular_quadrilateral_pyramid``) handle those cases.
"""

from __future__ import annotations


class Pyramid:
    SHAPE = "pyramid"

    def __init__(self, vertices: list):
        if len(vertices) < 4:
            raise ValueError("a pyramid needs at least 4 vertices (apex + ≥3 base)")
        self.vertices = list(vertices)
        self.apex = self.vertices[0]
        self.base = self.vertices[1:]

    def populate(self, facts) -> None:
        # Base plane
        base_name = "".join(self.base)
        facts.add_plane(base_name, set(self.base))

        # Lateral face planes: apex + each cyclic-adjacent base pair
        n = len(self.base)
        for i in range(n):
            j = (i + 1) % n
            face_verts = (self.base[i], self.base[j], self.apex)
            facts.add_plane("".join(face_verts), set(face_verts))
