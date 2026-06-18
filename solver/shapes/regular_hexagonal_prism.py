"""Regular hexagonal prism — structural facts.

Convention: ``vertices = [A, B, C, D, E, F, A', B', C', D', E', F']`` — six
bottom vertices in cyclic order around a regular hexagon, then six top
vertices with each primed vertex directly above its base counterpart.

Structural facts emitted (no coordinates):
- 12 base edges (6 bottom + 6 top), all of length ``base_side`` ``s``.
- 6 lateral edges, all of length ``height`` ``h``.
- 6 short diagonals per base (AC, BD, CE, DF, EA, FB and top counterparts),
  all of length ``s·√3``.
- 3 long diagonals per base (AD, BE, CF and top counterparts), all of length
  ``2s``.
- 8 face planes: bottom (ABCDEF), top (A'B'C'D'E'F'), and 6 lateral rectangles.
- Each lateral edge perpendicular to the bottom and top planes.
- Each pair of lateral edges parallel.
- Opposite base sides parallel (AB ∥ DE, BC ∥ EF, CD ∥ FA), same on top.
- Short diagonal parallels: AC ∥ FD, BD ∥ AE, CE ∥ BF, same on top.
- Each top base edge parallel to its bottom counterpart.
- Lateral faces are rectangles (4 right angles each).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import sympy as sp


@dataclass(frozen=True)
class HexPrismFace:
    name: str
    vertices: tuple


class RegularHexagonalPrism:
    SHAPE = "regular_hexagonal_prism"

    def __init__(self, vertices: list, base_side=None, height=None):
        if len(vertices) != 12:
            raise ValueError("a regular hexagonal prism needs 12 vertices "
                             "(6 bottom + 6 top)")
        self.vertices = list(vertices)
        self.bottom = list(vertices[0:6])
        self.top = list(vertices[6:12])
        self.base_side = (sp.Symbol("s", positive=True)
                          if base_side is None else sp.sympify(base_side))
        self.height = (sp.Symbol("h", positive=True)
                       if height is None else sp.sympify(height))
        self._faces = self._enumerate_faces()

    def _enumerate_faces(self) -> list:
        faces = [
            HexPrismFace("bottom", tuple(self.bottom)),
            HexPrismFace("top", tuple(self.top)),
        ]
        for i in range(6):
            j = (i + 1) % 6
            faces.append(HexPrismFace(
                f"side_{i}",
                (self.bottom[i], self.bottom[j], self.top[j], self.top[i])
            ))
        return faces

    def vertical_pairs(self) -> list:
        return [(self.bottom[i], self.top[i]) for i in range(6)]

    def populate(self, facts) -> None:
        s = self.base_side
        h = self.height
        bot = self.bottom
        top = self.top

        # ---- Lengths ----

        # Bottom and top edges
        for ring in (bot, top):
            for i in range(6):
                p, q = ring[i], ring[(i + 1) % 6]
                facts.set_length(p, q, s)

        # Lateral edges
        for b, t in self.vertical_pairs():
            facts.set_length(b, t, h)

        # Short diagonals (skip one vertex): length s·√3
        s_sqrt3 = sp.simplify(s * sp.sqrt(3))
        for ring in (bot, top):
            for i in range(6):
                p, q = ring[i], ring[(i + 2) % 6]
                facts.set_length(p, q, s_sqrt3)

        # Long diagonals (across center): length 2s
        two_s = sp.simplify(2 * s)
        for ring in (bot, top):
            for i in range(3):
                p, q = ring[i], ring[i + 3]
                facts.set_length(p, q, two_s)

        # ---- Planes ----

        bot_name = "".join(bot)
        top_name = "".join(top)
        for face in self._faces:
            name = "".join(face.vertices)
            facts.add_plane(name, set(face.vertices))

        # ---- Lateral edges perpendicular to base and top planes ----

        bot_pid = facts.plane_id(bot_name)
        top_pid = facts.plane_id(top_name)
        for b, t in self.vertical_pairs():
            if bot_pid is not None:
                facts.add_line_perp_plane((b, t), bot_pid)
            if top_pid is not None:
                facts.add_line_perp_plane((b, t), top_pid)

        # ---- Lateral faces are rectangles (right angles at each corner) ----

        from .rectangle import Rectangle as _Rectangle
        for face in self._faces:
            if not face.name.startswith("side_"):
                continue
            v = face.vertices  # (b_i, b_j, t_j, t_i)
            pairs = [
                (v[0], v[1], v[3]),
                (v[1], v[0], v[2]),
                (v[2], v[3], v[1]),
                (v[3], v[2], v[0]),
            ]
            for (vertex, nb1, nb2) in pairs:
                facts.add_right_angle(vertex, nb1, nb2)
                facts.add_perp((vertex, nb1), (vertex, nb2))
            # Register each lateral face as a Rectangle shape so the implicit
            # parallelogram theorem's guard recognises it. Without this, the
            # implicit theorem treats the face's parallel sides as
            # "diagonals" and asserts bogus midpoint equalities (e.g., that
            # the midpoint of one lateral edge is also the midpoint of every
            # other lateral edge, since all lateral edges are parallel).
            rect = _Rectangle(
                vertices_cyclic=list(v),
                side_lengths={"".join(sorted([v[0], v[1]])): s,
                              "".join(sorted([v[1], v[2]])): h},
                in_plane=list(v),
            )
            facts.shapes[f"latrect_{''.join(v)}"] = rect

        # ---- Parallelisms ----

        # All lateral edges parallel
        lat_pairs = self.vertical_pairs()
        for i in range(len(lat_pairs)):
            for j in range(i + 1, len(lat_pairs)):
                facts.add_parallel(lat_pairs[i], lat_pairs[j])

        # Opposite base sides parallel (AB ∥ DE, BC ∥ EF, CD ∥ FA) per ring
        for ring in (bot, top):
            for i in range(3):
                j = i + 3
                e1 = (ring[i], ring[(i + 1) % 6])
                e2 = (ring[j], ring[(j + 1) % 6])
                facts.add_parallel(e1, e2)

        # Short diagonal parallels: AC ∥ FD, BD ∥ AE, CE ∥ BF (per ring)
        # General rule: diagonal V_i V_{i+2} ∥ diagonal V_{i+5} V_{i+3}
        for ring in (bot, top):
            for i in range(3):
                d1 = (ring[i], ring[(i + 2) % 6])
                d2 = (ring[(i + 5) % 6], ring[(i + 3) % 6])
                facts.add_parallel(d1, d2)

        # Top edges parallel to bottom counterparts
        for i in range(6):
            j = (i + 1) % 6
            facts.add_parallel((bot[i], bot[j]), (top[i], top[j]))

        # ---- Hexagon-specific perpendicularities (mirrored from RegularHexagon) ----

        # Short diagonal V_i V_{i+2} ⊥ preceding side V_{i-1} V_i and to its
        # parallel side V_{i+2} V_{i+3}. Per ring.
        for ring in (bot, top):
            for i in range(6):
                d = (ring[i], ring[(i + 2) % 6])
                s1 = (ring[(i - 1) % 6], ring[i])
                s2 = (ring[(i + 2) % 6], ring[(i + 3) % 6])
                facts.add_perp(d, s1)
                facts.add_perp(d, s2)

        # Long diagonal V_i V_{i+3} ⊥ two opposite short diagonals
        # (V_{i+1} V_{i+5}) and (V_{i+2} V_{i+4}). Per ring.
        for ring in (bot, top):
            for i in range(3):
                long_d = (ring[i], ring[i + 3])
                short1 = (ring[(i + 1) % 6], ring[(i + 5) % 6])
                short2 = (ring[(i + 2) % 6], ring[(i + 4) % 6])
                facts.add_perp(long_d, short1)
                facts.add_perp(long_d, short2)

        # Long diagonal ∥ two opposite sides per ring.
        for ring in (bot, top):
            for i in range(3):
                long_d = (ring[i], ring[i + 3])
                side1 = (ring[(i + 1) % 6], ring[(i + 2) % 6])
                side2 = (ring[(i + 4) % 6], ring[(i + 5) % 6])
                facts.add_parallel(long_d, side1)
                facts.add_parallel(long_d, side2)

        # ---- Diagonal-rectangle planes (and Rectangle shapes) ----
        # Each short diagonal pair (V_i V_{i+2}) bottom + (V'_i V'_{i+2}) top
        # together with the lateral edges V_i V'_i and V_{i+2} V'_{i+2}
        # forms a rectangle in 3D (a "short-diagonal rectangle"). Similarly
        # the long diagonals give "long-diagonal rectangles". Registering
        # these planes lets proofs about perpendicularity through them
        # ("AD ⊥ plane(BFF'B')"-style chains) actually go through.
        from .rectangle import Rectangle
        # Short-diagonal rectangles: 6 total (3 distinct parallel pairs, but
        # each diagonal anchors its own rectangle); we register all 6 since
        # different proofs name different ones.
        for i in range(6):
            j = (i + 2) % 6
            v = (bot[i], bot[j], top[j], top[i])
            name = "".join(v)
            facts.add_plane(name, set(v))
            short_diag_len = sp.simplify(s * sp.sqrt(3))
            rect = Rectangle(
                vertices_cyclic=list(v),
                side_lengths={"".join(sorted([v[0], v[1]])): short_diag_len,
                              "".join(sorted([v[1], v[2]])): h},
                in_plane=list(v),
            )
            facts.shapes[f"sdiag_{name}"] = rect

        # Long-diagonal rectangles: 3 total (V_i V_{i+3} bottom + V'_i V'_{i+3} top).
        for i in range(3):
            j = i + 3
            v = (bot[i], bot[j], top[j], top[i])
            name = "".join(v)
            facts.add_plane(name, set(v))
            long_diag_len = sp.simplify(2 * s)
            rect = Rectangle(
                vertices_cyclic=list(v),
                side_lengths={"".join(sorted([v[0], v[1]])): long_diag_len,
                              "".join(sorted([v[1], v[2]])): h},
                in_plane=list(v),
            )
            facts.shapes[f"ldiag_{name}"] = rect
