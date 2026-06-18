"""Right trapezoid (2D figure) — structural facts.

Convention: ``vertices_cyclic = [A, B, C, D]`` in cyclic order around the
trapezoid; ``right_angle_at`` names which vertex has the right angle (one
of A, B, C, D); ``parallel_sides`` lists the two parallel sides (typically
AB and DC). In our dataset the right angles are at the vertex where the
non-parallel leg meets the longer parallel side (so two adjacent right
angles, here at A and D when the right angle is at D and AB ∥ DC).

No coordinates; only structural facts:
- the cyclic side list and side lengths
- the two parallelism facts
- the four-or-two right angles
- the points belong to the named in-plane
"""

from __future__ import annotations

from typing import Optional

import sympy as sp


class RightTrapezoid:
    SHAPE = "right_trapezoid"

    def __init__(self,
                 vertices_cyclic: list,
                 right_angle_at: str,
                 parallel_sides: list,
                 side_lengths: dict,
                 in_plane: list):
        if len(vertices_cyclic) != 4:
            raise ValueError("a trapezoid has 4 vertices")
        self.vertices = list(vertices_cyclic)
        self.right_angle_at = right_angle_at
        # parallel_sides is a list of two [p, q] pairs.
        self.parallel_sides = [tuple(s) for s in parallel_sides]
        # Side lengths keyed by "AB"-style segment names (any order).
        self.side_lengths: dict = {
            self._key(*list(k)): sp.sympify(v) for k, v in side_lengths.items()
        }
        self.in_plane = list(in_plane)

    @staticmethod
    def _key(*chars) -> str:
        return "".join(sorted(chars))

    # ---- cyclic helpers ----
    def adjacent_in_cycle(self, p, q) -> bool:
        n = len(self.vertices)
        if p not in self.vertices or q not in self.vertices:
            return False
        i = self.vertices.index(p)
        j = self.vertices.index(q)
        return abs(i - j) == 1 or abs(i - j) == n - 1

    def length(self, p, q) -> Optional[sp.Expr]:
        return self.side_lengths.get(self._key(p, q))

    # ---- right-angle implications ----
    def right_angle_vertices(self) -> list:
        """The trapezoid has right angles at both vertices on the perpendicular
        leg. In a right trapezoid with AB ∥ DC and right angle at D, also the
        vertex adjacent-to-D along AB (i.e., A) has a right angle.

        Returns the list of vertices where a right angle is known to hold.
        """
        # Identify the perpendicular leg: the edge from `right_angle_at` to the
        # vertex on the opposite parallel side.
        rv = self.right_angle_at
        # The two parallels.
        par_a, par_b = self.parallel_sides
        # Determine which parallel side rv lies on.
        if rv in par_a:
            other_parallel = par_b
        elif rv in par_b:
            other_parallel = par_a
        else:
            return [rv]
        # The perpendicular leg connects rv to its cyclic neighbour on the
        # other parallel.
        neighbours = self._cyclic_neighbours(rv)
        perp_other_end = next(n for n in neighbours if n in other_parallel)
        return [rv, perp_other_end]

    def _cyclic_neighbours(self, v) -> tuple:
        i = self.vertices.index(v)
        n = len(self.vertices)
        return (self.vertices[(i - 1) % n], self.vertices[(i + 1) % n])

    def perpendicular_leg(self) -> tuple:
        """The leg perpendicular to both parallel sides."""
        rv = self.right_angle_at
        return tuple([rv, [n for n in self._cyclic_neighbours(rv)
                           if any(n in p for p in self.parallel_sides) and
                           not any({rv, n} <= set(p) for p in self.parallel_sides)][0]])

    def slanted_leg(self) -> tuple:
        """The non-perpendicular leg."""
        # The slanted leg is the remaining side that is not a parallel side and
        # not the perpendicular leg.
        all_sides = []
        for i in range(4):
            all_sides.append((self.vertices[i], self.vertices[(i + 1) % 4]))
        par_keys = {self._key(*p) for p in self.parallel_sides}
        perp_key = self._key(*self.perpendicular_leg())
        for s in all_sides:
            k = self._key(*s)
            if k != perp_key and k not in par_keys:
                return s
        raise RuntimeError("could not identify the slanted leg")

    def parallel_side_lengths(self) -> tuple:
        """Return (shorter, longer) parallel sides as (key, length) pairs."""
        results = []
        for p in self.parallel_sides:
            L = self.length(*p)
            results.append((p, L))
        results.sort(key=lambda kv: sp.simplify(kv[1]))
        return tuple(results)

    # ---- emit facts into a FactBase ----
    def populate(self, facts) -> None:
        # All four sides have known lengths.
        for key, length in self.side_lengths.items():
            facts.set_length(key[0], key[1], length)
        # Parallelism.
        if len(self.parallel_sides) == 2:
            facts.add_parallel(self.parallel_sides[0], self.parallel_sides[1])
        # Right angles at the two vertices of the perpendicular leg.
        rv = self.right_angle_at
        perp_leg = self.perpendicular_leg()
        # At each end of the perpendicular leg, the angle to the adjacent
        # parallel side is 90°.
        for end in perp_leg:
            neighbours = self._cyclic_neighbours(end)
            other_end = next(n for n in perp_leg if n != end)
            for nb in neighbours:
                if nb != other_end:
                    facts.add_right_angle(end, other_end, nb)
        # In-plane membership: the four trapezoid vertices live in a single
        # plane. The plane is identified by the `in_plane` list (typically
        # ABC for plane(ABC)).
        plane_name = "(" + "".join(self.in_plane) + ")"
        pid = facts.add_plane(plane_name, list(self.vertices) + list(self.in_plane))
        self.plane_name = plane_name
        self.plane_id = pid
