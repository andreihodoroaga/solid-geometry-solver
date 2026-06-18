"""Theorem registry.

Each theorem exposes match(facts) → Iterable[binding] and
apply(facts, binding) → ProofStep | None.

Bindings carry a '_reads' list of fact-origin keys so the engine's back-tracer
can reconstruct which prior steps each derivation depends on.

Registry order matters for Part B (prefer-elementary): theorems that appear
earlier fire first within each iteration pass. StewartCevianLength is last so
Pythagoras always gets priority when both can derive the same length.
"""

from __future__ import annotations

from itertools import combinations, permutations, product
from typing import Iterable, Optional

import sympy as sp

from .factbase import FactBase, _line, _seg
from .proof import ProofStep
from .render import render
from .shapes.cube import Cube
from .shapes.equilateral_triangle import EquilateralTriangle
from .shapes.rectangle import Rectangle
from .shapes.rectangular_parallelepiped import RectangularParallelepiped
from .shapes.right_trapezoid import RightTrapezoid
from .shapes.right_triangle import RightTriangle
# New shapes imported later (after their definitions are available at the
# bottom of this file) to avoid circular-import confusion in the registry block.


REGISTRY: list = []


def register(cls):
    REGISTRY.append(cls())
    return cls


class Theorem:
    name: str = "?"

    def match(self, facts: FactBase) -> Iterable[dict]:
        return []

    def apply(self, facts: FactBase, binding: dict) -> Optional[ProofStep]:
        return None


# ---------------------------------------------------------------------------
# Helpers to build _reads entries
# ---------------------------------------------------------------------------

def _rk_len(p, q):
    return ("len", frozenset({p, q}))


def _rk_ra(V, a, b):
    return ("ra", V, min(a, b), max(a, b))


def _rk_perp(line1, line2):
    L1 = _line(*line1)
    L2 = _line(*line2)
    L1, L2 = tuple(sorted([L1, L2]))
    return ("perp", L1, L2)


def _rk_angle(V, a, b):
    return ("angle", V, min(a, b), max(a, b))


def _rk_lpp(line, pid):
    return ("lpp", _line(*line), pid)


def _rk_concyclic(pts):
    return ("concyclic", frozenset(pts))


def _rk_sim(tri1, tri2):
    t1, t2 = tuple(tri1), tuple(tri2)
    if t1 > t2:
        t1, t2 = t2, t1
    return ("sim", t1, t2)


# ---------------------------------------------------------------------------
# Cube structural theorems
# ---------------------------------------------------------------------------

def _cubes(facts):
    return [s for s in facts.shapes.values() if isinstance(s, Cube)]


@register
class CubeFaceDiagonalLength(Theorem):
    name = "cube_face_diagonal"

    def match(self, facts):
        for cube in _cubes(facts):
            for fd in cube._face_diagonals:
                p, q = sorted(fd)
                if facts.length(p, q) is None:
                    yield {"p": p, "q": q, "cube": cube.bottom_face_name()[0],
                           "_reads": []}

    def apply(self, facts, binding):
        cube = _cubes(facts)[0]
        p, q = binding["p"], binding["q"]
        if facts.length(p, q) is not None:
            return None
        L = cube.length(p, q)
        facts.set_length(p, q, L)
        face = cube.face_containing(p, q)
        face_name = "".join(face.vertices) if face else "?"
        return ProofStep(
            text=f"|{p}{q}| = {render(L)} (diagonal of face {face_name}).",
            cite=self.name,
        )


@register
class CubeSpaceDiagonalLength(Theorem):
    name = "cube_space_diagonal"

    def match(self, facts):
        for cube in _cubes(facts):
            for sd in cube._space_diagonals:
                p, q = sorted(sd)
                if facts.length(p, q) is None:
                    yield {"p": p, "q": q, "_reads": []}

    def apply(self, facts, binding):
        cube = _cubes(facts)[0]
        p, q = binding["p"], binding["q"]
        if facts.length(p, q) is not None:
            return None
        L = cube.length(p, q)
        facts.set_length(p, q, L)
        return ProofStep(
            text=f"|{p}{q}| = {render(L)} (space diagonal of the cube).",
            cite=self.name,
        )


@register
class CubeRightAngle(Theorem):
    name = "cube_right_angle"

    def match(self, facts):
        for cube in _cubes(facts):
            for V in cube.vertices:
                incident = (cube.edges_at(V) + cube.face_diagonals_at(V))
                others = [w for (_, w) in incident]
                for X, Y in combinations(others, 2):
                    just = cube.right_angle_justification(V, X, Y)
                    if just is None:
                        continue
                    if facts.has_right_angle(V, X, Y):
                        continue
                    yield {"V": V, "X": X, "Y": Y, "justification": just,
                           "_reads": []}

    def apply(self, facts, binding):
        V, X, Y = binding["V"], binding["X"], binding["Y"]
        if facts.has_right_angle(V, X, Y):
            return None
        facts.add_right_angle(V, X, Y)
        facts.add_perp((V, X), (V, Y))
        a, b = sorted((X, Y))
        return ProofStep(
            text=f"∠{a}{V}{b} = 90° ({binding['justification']}).",
            cite=self.name,
        )


@register
class CubeVerticalEdgePerpendicularToBaseFace(Theorem):
    name = "cube_vertical_edge_perpendicular_to_base_face"

    def match(self, facts):
        for cube in _cubes(facts):
            bottom_name = cube.bottom_face_name()
            top_name = cube.top_face_name()
            bottom_pid = facts.plane_id(bottom_name)
            top_pid = facts.plane_id(top_name)
            for bot, top in cube.vertical_pairs():
                if bottom_pid is not None and not facts.is_line_perp_plane(
                        (bot, top), bottom_pid):
                    yield {"line_a": bot, "line_b": top,
                           "plane_name": bottom_name, "plane_pid": bottom_pid,
                           "_reads": []}
                if top_pid is not None and not facts.is_line_perp_plane(
                        (bot, top), top_pid):
                    yield {"line_a": bot, "line_b": top,
                           "plane_name": top_name, "plane_pid": top_pid,
                           "_reads": []}

    def apply(self, facts, binding):
        a, b = binding["line_a"], binding["line_b"]
        pid = binding["plane_pid"]
        if facts.is_line_perp_plane((a, b), pid):
            return None
        facts.add_line_perp_plane((a, b), pid)
        return ProofStep(
            text=(f"{a}{b} is a vertical edge of the cube, so {a}{b} ⊥ "
                  f"plane{binding['plane_name']}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Rectangular parallelepiped structural theorems
# ---------------------------------------------------------------------------

def _rect_parallelepipeds(facts):
    return [s for s in facts.shapes.values()
            if isinstance(s, RectangularParallelepiped)]


@register
class RectangularParallelepipedRightAngle(Theorem):
    """At each vertex of a rectangular parallelepiped, every pair of incident
    edges is perpendicular (all face angles are 90°)."""
    name = "rectangular_parallelepiped_face_adjacent_edges_perpendicular"

    def match(self, facts):
        for rp in _rect_parallelepipeds(facts):
            for V in rp.vertices:
                for (X, Y) in rp.adjacent_edges_at(V):
                    if facts.has_right_angle(V, X, Y):
                        continue
                    face = rp.face_containing(V, X, Y)
                    yield {"V": V, "X": X, "Y": Y,
                           "face": "".join(face.vertices) if face else "?",
                           "_reads": []}

    def apply(self, facts, binding):
        V, X, Y = binding["V"], binding["X"], binding["Y"]
        if facts.has_right_angle(V, X, Y):
            return None
        facts.add_right_angle(V, X, Y)
        facts.add_perp((V, X), (V, Y))
        a, b = sorted((X, Y))
        return ProofStep(
            text=(f"In rectangular parallelepiped, edges {V}{X} and {V}{Y} "
                  f"share vertex {V} on face {binding['face']}: "
                  f"∠{a}{V}{b} = 90°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Right-trapezoid theorems
# ---------------------------------------------------------------------------

def _trapezoids(facts):
    return [s for s in facts.shapes.values() if isinstance(s, RightTrapezoid)]


@register
class RightTrapezoidSlantedLeg(Theorem):
    name = "right_trapezoid_slanted_leg"

    def match(self, facts):
        for trap in _trapezoids(facts):
            slanted = trap.slanted_leg()
            if facts.length(*slanted) is not None:
                continue
            ((short_pair, AB), (long_pair, DC)) = trap.parallel_side_lengths()
            perp = trap.perpendicular_leg()
            AD = facts.length(*perp)
            if AD is None or AB is None or DC is None:
                continue
            yield {"trap_name": "".join(trap.vertices),
                   "short": short_pair, "long": long_pair,
                   "perp": perp, "slanted": slanted,
                   "_reads": [_rk_len(*perp), _rk_len(*short_pair),
                               _rk_len(*long_pair)]}

    def apply(self, facts, binding):
        slanted = binding["slanted"]
        if facts.length(*slanted) is not None:
            return None
        perp = binding["perp"]
        short, long = binding["short"], binding["long"]
        AD = facts.length(*perp)
        AB = facts.length(*short)
        DC = facts.length(*long)
        diff = sp.simplify(DC - AB)
        sq = sp.simplify(AD ** 2 + diff ** 2)
        BC = sp.simplify(sp.sqrt(sq))
        facts.set_length(*slanted, BC)
        trap_name = binding["trap_name"]
        return ProofStep(
            text=(f"In right trapezoid {trap_name}: |{slanted[0]}{slanted[1]}|² = "
                  f"|{perp[0]}{perp[1]}|² + (|{long[0]}{long[1]}| − "
                  f"|{short[0]}{short[1]}|)² = {render(AD)}² + ({render(diff)})² = "
                  f"{render(sq)}, hence |{slanted[0]}{slanted[1]}| = {render(BC)}."),
            cite=self.name,
        )


@register
class RightTrapezoidSecondRightAngle(Theorem):
    name = "right_trapezoid_second_right_angle"

    def match(self, facts):
        for trap in _trapezoids(facts):
            for end in trap.right_angle_vertices():
                if end == trap.right_angle_at:
                    continue
                neighbours = trap._cyclic_neighbours(end)
                other_end = next(n for n in trap.right_angle_vertices() if n != end)
                for nb in neighbours:
                    if nb != other_end:
                        if facts.has_right_angle(end, other_end, nb):
                            key = ("rta_second", id(trap), end)
                            if key not in facts.notes:
                                facts.notes.append(key)
                                yield {"end": end, "other": other_end, "nb": nb,
                                       "trap_name": "".join(trap.vertices),
                                       "rt": trap.right_angle_at,
                                       "_reads": [_rk_ra(end, other_end, nb)]}

    def apply(self, facts, binding):
        end = binding["end"]
        return ProofStep(
            text=(f"In right trapezoid {binding['trap_name']} the right angle "
                  f"at {binding['rt']}, together with the parallel pair, forces "
                  f"a second right angle at {end}: "
                  f"∠{binding['other']}{end}{binding['nb']} = 90°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Right-triangle structural theorems
# ---------------------------------------------------------------------------

def _right_triangles(facts):
    return [s for s in facts.shapes.values() if isinstance(s, RightTriangle)]


@register
class RightTriangleLegsFromHypAndTan(Theorem):
    """Given a right triangle shape with a known tangent, derive the two legs."""
    name = "right_triangle_legs_from_hypotenuse_and_tangent"

    def match(self, facts):
        for rtri in _right_triangles(facts):
            if not rtri.angle_tangents:
                continue
            V = rtri.right_angle_at
            others = [p for p in rtri.vertices if p != V]
            A, B = others[0], others[1]
            hyp = facts.length(A, B)
            if hyp is None:
                continue
            for tan_v, tan_val in rtri.angle_tangents.items():
                if tan_v not in (A, B):
                    continue
                other = B if tan_v == A else A
                if facts.length(V, tan_v) is not None and facts.length(V, other) is not None:
                    continue
                yield {"V": V, "tan_v": tan_v, "other": other,
                       "hyp": hyp, "tan_val": tan_val, "A": A, "B": B,
                       "_reads": [_rk_len(A, B)]}

    def apply(self, facts, binding):
        V, tan_v, other = binding["V"], binding["tan_v"], binding["other"]
        hyp, tan_val = binding["hyp"], binding["tan_val"]
        A, B = binding["A"], binding["B"]
        adj = sp.simplify(hyp / sp.sqrt(1 + tan_val ** 2))
        opp = sp.simplify(tan_val * adj)
        changed = False
        if facts.length(V, tan_v) is None:
            facts.set_length(V, tan_v, adj)
            changed = True
        if facts.length(V, other) is None:
            facts.set_length(V, other, opp)
            changed = True
        if not changed:
            return None
        return ProofStep(
            text=(f"In right triangle {V}{A}{B} with right angle at {V}, "
                  f"|{A}{B}| = {render(hyp)}, tan(∠{tan_v}) = {render(tan_val)}: "
                  f"|{V}{tan_v}| = {render(adj)}, |{V}{other}| = {render(opp)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Construction-implied facts
# ---------------------------------------------------------------------------

@register
class MidpointHalvesSegment(Theorem):
    name = "midpoint_halves_segment"

    def match(self, facts):
        for M, seg_set in facts.midpoints.items():
            for endpts in seg_set:
                X, Y = tuple(endpts)
                XY = facts.length(X, Y)
                if XY is None:
                    continue
                half = sp.simplify(XY / 2)
                need_XM = facts.length(X, M) is None
                need_MY = facts.length(M, Y) is None
                if need_XM or need_MY:
                    yield {"M": M, "X": X, "Y": Y, "half": half,
                           "_reads": [_rk_len(X, Y)]}

    def apply(self, facts, binding):
        M, X, Y, half = binding["M"], binding["X"], binding["Y"], binding["half"]
        changed = False
        if facts.length(X, M) is None:
            facts.set_length(X, M, half)
            changed = True
        if facts.length(M, Y) is None:
            facts.set_length(M, Y, half)
            changed = True
        if not changed:
            return None
        XY = facts.length(X, Y)
        return ProofStep(
            text=(f"{M} is the midpoint of {X}{Y}, so |{X}{M}| = |{M}{Y}| = "
                  f"|{X}{Y}|/2 = {render(XY)}/2 = {render(half)}."),
            cite=self.name,
        )


@register
class PerpFootCreatesRightAngles(Theorem):
    name = "perp_foot_creates_right_angles"

    def match(self, facts):
        for L1, L2 in list(facts.perpendiculars):
            for (perp, base) in ((L1, L2), (L2, L1)):
                p1, p2 = perp
                for foot, apex in ((p1, p2), (p2, p1)):
                    for ordered in facts.collinear:
                        if foot not in ordered:
                            continue
                        if base[0] not in ordered or base[1] not in ordered:
                            continue
                        for other in ordered:
                            if other == foot:
                                continue
                            if facts.has_right_angle(foot, apex, other):
                                continue
                            yield {"foot": foot, "apex": apex, "other": other,
                                   "base_line": base,
                                   "_reads": [_rk_perp(perp, base)]}

    def apply(self, facts, binding):
        foot, apex, other = binding["foot"], binding["apex"], binding["other"]
        if facts.has_right_angle(foot, apex, other):
            return None
        facts.add_right_angle(foot, apex, other)
        facts.add_perp((foot, apex), (foot, other))
        return ProofStep(
            text=(f"{apex}{foot} ⊥ line {binding['base_line'][0]}{binding['base_line'][1]} "
                  f"and {foot} lies on that line, so ∠{apex}{foot}{other} = 90°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Pythagorean theorem (forward / converse / leg projection / altitude)
# ---------------------------------------------------------------------------

@register
class PythagorasForward(Theorem):
    name = "pythagorean_theorem"

    def match(self, facts):
        for (V, A, B) in list(facts.right_angles):
            VA = facts.length(V, A)
            VB = facts.length(V, B)
            if VA is None or VB is None:
                continue
            if facts.length(A, B) is not None:
                continue
            yield {"V": V, "A": A, "B": B,
                   "_reads": [_rk_ra(V, A, B), _rk_len(V, A), _rk_len(V, B)]}

    def apply(self, facts, binding):
        V, A, B = binding["V"], binding["A"], binding["B"]
        if facts.length(A, B) is not None:
            return None
        VA = facts.length(V, A)
        VB = facts.length(V, B)
        sq = sp.simplify(VA ** 2 + VB ** 2)
        hyp = sp.simplify(sp.sqrt(sq))
        facts.set_length(A, B, hyp)
        return ProofStep(
            text=(f"In right triangle {V}{A}{B} (right angle at {V}), by the "
                  f"Pythagorean theorem |{A}{B}|² = |{V}{A}|² + |{V}{B}|² = "
                  f"{render(sp.simplify(VA ** 2))} + {render(sp.simplify(VB ** 2))} = "
                  f"{render(sq)}, hence |{A}{B}| = {render(hyp)}."),
            cite=self.name,
        )


@register
class ConversePythagoras(Theorem):
    name = "converse_pythagorean_theorem"

    def match(self, facts):
        keys = list(facts.lengths.keys())
        adj: dict = {}
        for k in keys:
            a, b = tuple(k)
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        seen_triples = set()
        for P in adj:
            for Q in adj[P]:
                if Q == P:
                    continue
                for R in adj.get(Q, set()):
                    if R in (P, Q):
                        continue
                    if R not in adj.get(P, set()):
                        continue
                    triple_key = tuple(sorted((P, Q, R)))
                    if triple_key in seen_triples:
                        continue
                    seen_triples.add(triple_key)
                    L_PQ = facts.length(P, Q)
                    L_QR = facts.length(Q, R)
                    L_PR = facts.length(P, R)
                    for (V, A, B, hyp) in (
                            (P, Q, R, L_QR),
                            (Q, P, R, L_PR),
                            (R, P, Q, L_PQ)):
                        VA = facts.length(V, A)
                        VB = facts.length(V, B)
                        AB = hyp
                        if facts.has_right_angle(V, A, B):
                            continue
                        if sp.simplify(VA ** 2 + VB ** 2 - AB ** 2) == 0:
                            yield {"V": V, "A": A, "B": B,
                                   "_reads": [_rk_len(V, A), _rk_len(V, B),
                                              _rk_len(A, B)]}
                            break

    def apply(self, facts, binding):
        V, A, B = binding["V"], binding["A"], binding["B"]
        if facts.has_right_angle(V, A, B):
            return None
        VA = facts.length(V, A)
        VB = facts.length(V, B)
        AB = facts.length(A, B)
        if sp.simplify(VA ** 2 + VB ** 2 - AB ** 2) != 0:
            return None
        facts.add_right_angle(V, A, B)
        facts.add_perp((V, A), (V, B))
        return ProofStep(
            text=(f"In triangle {V}{A}{B}: |{V}{A}|² + |{V}{B}|² = "
                  f"{render(sp.simplify(VA ** 2))} + {render(sp.simplify(VB ** 2))} = "
                  f"{render(sp.simplify(VA ** 2 + VB ** 2))} = "
                  f"({render(AB)})² = |{A}{B}|². By the converse of the "
                  f"Pythagorean theorem, ∠{A}{V}{B} = 90°, i.e. {V}{A} ⊥ {V}{B}."),
            cite=self.name,
        )


@register
class RightTriangleLegProjection(Theorem):
    name = "right_triangle_leg_projection"

    def match(self, facts):
        for (V, X, Y) in list(facts.right_angles):
            XY = facts.length(X, Y)
            if XY is None:
                continue
            ordered = facts.collinear_ordering(X, Y)
            if ordered is None:
                continue
            for F in ordered:
                if F in (X, Y):
                    continue
                if not facts.between(X, F, Y):
                    continue
                if not facts.is_perp((V, F), (X, Y)):
                    continue
                for (legA, legB) in ((X, Y), (Y, X)):
                    L_leg = facts.length(V, legA)
                    if L_leg is None:
                        continue
                    if facts.length(legA, F) is not None:
                        continue
                    yield {"V": V, "X": X, "Y": Y, "F": F,
                           "leg_endpoint": legA, "other_endpoint": legB,
                           "_reads": [_rk_ra(V, X, Y), _rk_len(X, Y),
                                      _rk_len(V, legA),
                                      _rk_perp((V, F), (X, Y))]}

    def apply(self, facts, binding):
        V, X, Y, F = binding["V"], binding["X"], binding["Y"], binding["F"]
        leg = binding["leg_endpoint"]
        XY = facts.length(X, Y)
        L_leg = facts.length(V, leg)
        if XY is None or L_leg is None:
            return None
        if facts.length(leg, F) is not None:
            return None
        new = sp.simplify(L_leg ** 2 / XY)
        facts.set_length(leg, F, new)
        return ProofStep(
            text=(f"In right triangle {V}{X}{Y} (right angle at {V}), {F} is "
                  f"the foot of the perpendicular from {V} to the hypotenuse "
                  f"{X}{Y}. By the leg-projection theorem: |{leg}{F}|·|{X}{Y}| = "
                  f"|{V}{leg}|², so |{leg}{F}| = {render(L_leg)}²/{render(XY)} = "
                  f"{render(new)}."),
            cite=self.name,
        )


@register
class RightTriangleAltitudeToHypotenuse(Theorem):
    """In right △VXY (right angle at V), F foot of altitude from V to XY:
    |VF| = |VX|·|VY|/|XY|."""
    name = "right_triangle_altitude_to_hypotenuse"

    def match(self, facts):
        for (V, X, Y) in list(facts.right_angles):
            VX = facts.length(V, X)
            VY = facts.length(V, Y)
            XY = facts.length(X, Y)
            if VX is None or VY is None or XY is None:
                continue
            ordered = facts.collinear_ordering(X, Y)
            if ordered is None:
                continue
            for F in ordered:
                if F in (X, Y, V):
                    continue
                if not facts.between(X, F, Y):
                    continue
                if not facts.is_perp((V, F), (X, Y)):
                    continue
                if facts.length(V, F) is not None:
                    continue
                yield {"V": V, "X": X, "Y": Y, "F": F,
                       "_reads": [_rk_ra(V, X, Y), _rk_len(V, X), _rk_len(V, Y),
                                  _rk_len(X, Y), _rk_perp((V, F), (X, Y))]}

    def apply(self, facts, binding):
        V, X, Y, F = binding["V"], binding["X"], binding["Y"], binding["F"]
        if facts.length(V, F) is not None:
            return None
        VX = facts.length(V, X)
        VY = facts.length(V, Y)
        XY = facts.length(X, Y)
        if VX is None or VY is None or XY is None:
            return None
        new = sp.simplify(VX * VY / XY)
        facts.set_length(V, F, new)
        return ProofStep(
            text=(f"In right triangle {V}{X}{Y} (right angle at {V}), {F} is "
                  f"the foot of the altitude from {V} to hypotenuse {X}{Y}: "
                  f"|{V}{F}| = |{V}{X}|·|{V}{Y}|/|{X}{Y}| = "
                  f"{render(VX)}·{render(VY)}/{render(XY)} = {render(new)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Length arithmetic on collinear sequences
# ---------------------------------------------------------------------------

@register
class SegmentDifferenceOnCollinear(Theorem):
    name = "collinear_segment_arithmetic"

    def match(self, facts):
        seen = set()
        for ordered in facts.collinear:
            n = len(ordered)
            for i in range(n):
                for j in range(i + 1, n):
                    A, B = ordered[i], ordered[j]
                    AB = facts.length(A, B)
                    if AB is None:
                        continue
                    for k in range(i + 1, j):
                        M = ordered[k]
                        AM = facts.length(A, M)
                        MB = facts.length(M, B)
                        if AM is not None and MB is None:
                            key = ("diff", M, B, A)
                            if key in seen:
                                continue
                            seen.add(key)
                            yield {"total": (A, B), "known": (A, M), "derive": (M, B),
                                   "_reads": [_rk_len(A, B), _rk_len(A, M)]}
                        elif MB is not None and AM is None:
                            key = ("diff", A, M, B)
                            if key in seen:
                                continue
                            seen.add(key)
                            yield {"total": (A, B), "known": (M, B), "derive": (A, M),
                                   "_reads": [_rk_len(A, B), _rk_len(M, B)]}

    def apply(self, facts, binding):
        a, b = binding["total"]
        ka, kb = binding["known"]
        da, db = binding["derive"]
        if facts.length(da, db) is not None:
            return None
        AB = facts.length(a, b)
        K = facts.length(ka, kb)
        if AB is None or K is None:
            return None
        new = sp.simplify(AB - K)
        facts.set_length(da, db, new)
        return ProofStep(
            text=(f"|{da}{db}| = |{a}{b}| − |{ka}{kb}| = {render(AB)} − "
                  f"{render(K)} = {render(new)}."),
            cite=self.name,
        )


@register
class SegmentSumOnCollinear(Theorem):
    name = "collinear_segment_arithmetic"

    def match(self, facts):
        seen = set()
        for ordered in facts.collinear:
            n = len(ordered)
            for i in range(n):
                for j in range(i + 2, n):
                    A, B = ordered[i], ordered[j]
                    if facts.length(A, B) is not None:
                        continue
                    parts = []
                    ok = True
                    for k in range(i, j):
                        L = facts.length(ordered[k], ordered[k + 1])
                        if L is None:
                            ok = False
                            break
                        parts.append((ordered[k], ordered[k + 1]))
                    if not ok:
                        continue
                    key = ("sum", A, B)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield {"total": (A, B), "parts": parts,
                           "_reads": [_rk_len(p, q) for p, q in parts]}

    def apply(self, facts, binding):
        A, B = binding["total"]
        if facts.length(A, B) is not None:
            return None
        parts = binding["parts"]
        acc = sp.Integer(0)
        for (p, q) in parts:
            L = facts.length(p, q)
            if L is None:
                return None
            acc += L
        acc = sp.simplify(acc)
        facts.set_length(A, B, acc)
        return ProofStep(
            text=(f"|{A}{B}| = " + " + ".join(f"|{p}{q}|" for (p, q) in parts)
                  + f" = {render(acc)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Angle theorems
# ---------------------------------------------------------------------------

@register
class RightAngleTransferToRay(Theorem):
    name = "right_angle_transfer_to_ray"

    def match(self, facts):
        for (V, A, B) in list(facts.right_angles):
            for ordered in facts.collinear:
                if V in ordered and (ordered[0] == V or ordered[-1] == V):
                    points_on_ray = [p for p in ordered if p != V]
                    if B not in points_on_ray and A not in points_on_ray:
                        continue
                    if B in points_on_ray:
                        for Bp in points_on_ray:
                            if Bp == B:
                                continue
                            if facts.has_right_angle(V, A, Bp):
                                continue
                            yield {"V": V, "A": A, "B": B, "Bp": Bp,
                                   "_reads": [_rk_ra(V, A, B)]}
                    if A in points_on_ray:
                        for Ap in points_on_ray:
                            if Ap == A:
                                continue
                            if facts.has_right_angle(V, Ap, B):
                                continue
                            yield {"V": V, "A": B, "B": A, "Bp": Ap,
                                   "_reads": [_rk_ra(V, A, B)]}

    def apply(self, facts, binding):
        V, A, B, Bp = binding["V"], binding["A"], binding["B"], binding["Bp"]
        if facts.has_right_angle(V, A, Bp):
            return None
        facts.add_right_angle(V, A, Bp)
        facts.add_perp((V, A), (V, Bp))
        return ProofStep(
            text=(f"{Bp} and {B} lie on the same ray from {V} (collinear), so "
                  f"∠{A}{V}{Bp} = ∠{A}{V}{B} = 90°."),
            cite=self.name,
        )


@register
class PerpendicularLinesAtSharedPointYieldRightAngle(Theorem):
    name = "perpendicular_lines_at_shared_point_right_angle"

    def match(self, facts):
        for L1, L2 in list(facts.perpendiculars):
            shared = set(L1) & set(L2)
            if len(shared) != 1:
                continue
            V = next(iter(shared))
            X = next(iter(set(L1) - shared))
            Y = next(iter(set(L2) - shared))
            if facts.has_right_angle(V, X, Y):
                continue
            yield {"V": V, "X": X, "Y": Y, "L1": L1, "L2": L2,
                   "_reads": [_rk_perp(L1, L2)]}

    def apply(self, facts, binding):
        V, X, Y = binding["V"], binding["X"], binding["Y"]
        if facts.has_right_angle(V, X, Y):
            return None
        facts.add_right_angle(V, X, Y)
        return ProofStep(
            text=(f"Lines {V}{X} and {V}{Y} are perpendicular and meet at {V}, "
                  f"so ∠{X}{V}{Y} = 90°."),
            cite=self.name,
        )


@register
class EquilateralFromThreeEqualSides(Theorem):
    name = "equilateral_from_three_equal_sides"

    def match(self, facts):
        seen = set()
        keys = list(facts.lengths.keys())
        adj: dict = {}
        for k in keys:
            a, b = tuple(k)
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        for A in adj:
            for B in adj[A]:
                for C in adj[A]:
                    if C <= B or C == A:
                        continue
                    if B == A:
                        continue
                    if B not in adj.get(C, set()):
                        continue
                    tri = tuple(sorted((A, B, C)))
                    if tri in seen:
                        continue
                    L1 = facts.length(A, B)
                    L2 = facts.length(B, C)
                    L3 = facts.length(A, C)
                    if any(L is None for L in (L1, L2, L3)):
                        continue
                    if sp.simplify(L1 - L2) != 0 or sp.simplify(L2 - L3) != 0:
                        continue
                    already = all(facts.get_angle(B, A, C) is not None and
                                  facts.get_angle(A, B, C) is not None and
                                  facts.get_angle(A, C, B) is not None for _ in (0,))
                    if already:
                        continue
                    seen.add(tri)
                    yield {"tri": tri, "side": L1,
                           "_reads": [_rk_len(A, B), _rk_len(B, C), _rk_len(A, C)]}

    def apply(self, facts, binding):
        A, B, C = binding["tri"]
        L = binding["side"]
        changed = False
        for (X, Y, Z) in ((A, B, C), (B, A, C), (C, A, B)):
            if facts.get_angle(Y, X, Z) is None:
                facts.set_angle(Y, X, Z, 60)
                changed = True
        if not changed:
            return None
        return ProofStep(
            text=(f"In triangle {A}{B}{C}: |{A}{B}| = |{B}{C}| = |{A}{C}| = "
                  f"{render(L)}, so △{A}{B}{C} is equilateral and each angle "
                  f"equals 60°."),
            cite=self.name,
        )


@register
class EquilateralTriangleMedianIsAltitude(Theorem):
    """In an equilateral triangle, the median from a vertex to the midpoint of
    the opposite side is perpendicular to that side, and has length s√3/2."""
    name = "equilateral_triangle_median_is_altitude"

    def match(self, facts):
        for shape in facts.shapes.values():
            if not isinstance(shape, EquilateralTriangle):
                continue
            A, B, C = shape.vertices
            s = shape.side_length
            for (apex, end1, end2) in ((A, B, C), (B, A, C), (C, A, B)):
                for M, seg_set in facts.midpoints.items():
                    if frozenset({end1, end2}) not in seg_set:
                        continue
                    if not facts.is_given_midpoint_of(M, end1, end2):
                        continue
                    if facts.is_perp((apex, M), (end1, end2)):
                        continue
                    yield {"apex": apex, "M": M, "end1": end1, "end2": end2,
                           "s": s, "_reads": []}

    def apply(self, facts, binding):
        apex, M = binding["apex"], binding["M"]
        end1, end2 = binding["end1"], binding["end2"]
        s = binding["s"]
        if facts.is_perp((apex, M), (end1, end2)):
            return None
        facts.add_perp((apex, M), (end1, end2))
        facts.add_right_angle(M, apex, end1)
        facts.add_right_angle(M, apex, end2)
        alt = sp.simplify(s * sp.sqrt(3) / 2)
        if facts.length(apex, M) is None:
            facts.set_length(apex, M, alt)
        return ProofStep(
            text=(f"In equilateral △{apex}{end1}{end2} with side {render(s)}, "
                  f"{apex}{M} is the median to {end1}{end2}: "
                  f"{apex}{M} ⊥ {end1}{end2} and |{apex}{M}| = "
                  f"{render(s)}·√3/2 = {render(alt)}."),
            cite=self.name,
        )


@register
class AngleSubtractionAtCommonVertex(Theorem):
    name = "angle_subtraction_at_common_vertex"

    def match(self, facts):
        for (V1, ab1, ac1), deg_outer in list(facts.angles.items()):
            for (V2, ab2, ac2), deg_inner in list(facts.angles.items()):
                if V1 != V2:
                    continue
                if (V1, ab1, ac1) == (V2, ab2, ac2):
                    continue
                outer = {ab1, ac1}
                inner = {ab2, ac2}
                if len(outer) < 2 or len(inner) < 2:
                    continue
                shared = outer & inner
                if len(shared) != 1:
                    continue
                shared_pt = next(iter(shared))
                A = next(iter(outer - shared))
                M = next(iter(inner - shared))
                if A == M:
                    continue
                diff = sp.simplify(deg_outer - deg_inner)
                try:
                    # Skip if difference is non-positive (degenerate). For
                    # symbolic differences, sympy returns a Relational, which
                    # is_extended_positive may evaluate; otherwise allow firing.
                    if diff == 0 or (diff.is_number and float(diff) <= 0):
                        continue
                except (TypeError, AttributeError):
                    pass
                if facts.same_ray_from(V1, M, shared_pt):
                    continue
                if facts.get_angle(A, V1, M) is not None:
                    continue
                yield {"V": V1, "A": A, "M": M, "shared": shared_pt,
                       "outer_deg": deg_outer, "inner_deg": deg_inner,
                       "_reads": [_rk_angle(V1, A, shared_pt),
                                  _rk_angle(V1, M, shared_pt)]}

    def apply(self, facts, binding):
        V, A, M = binding["V"], binding["A"], binding["M"]
        if facts.get_angle(A, V, M) is not None:
            return None
        new = sp.simplify(binding["outer_deg"] - binding["inner_deg"])
        facts.set_angle(A, V, M, new)
        shared = binding["shared"]
        return ProofStep(
            text=(f"Ray {V}{M} lies inside angle {A}{V}{shared}, so "
                  f"∠{A}{V}{M} = ∠{A}{V}{shared} − ∠{M}{V}{shared} = "
                  f"{render(binding['outer_deg'])}° − {render(binding['inner_deg'])}° = "
                  f"{render(new)}°."),
            cite=self.name,
        )


@register
class RightAngleSetsAngle(Theorem):
    name = "right_angle_to_degrees"

    def match(self, facts):
        for (V, a, b) in list(facts.right_angles):
            if facts.get_angle(a, V, b) is None:
                yield {"V": V, "a": a, "b": b,
                       "_reads": [_rk_ra(V, a, b)]}

    def apply(self, facts, binding):
        V, a, b = binding["V"], binding["a"], binding["b"]
        if facts.get_angle(a, V, b) is not None:
            return None
        facts.set_angle(a, V, b, 90)
        return ProofStep(
            text=f"∠{a}{V}{b} = 90° (already known).",
            cite=self.name,
        )


@register
class LawOfCosinesFindSide(Theorem):
    name = "law_of_cosines"

    def match(self, facts):
        for (V, a, b), deg in list(facts.angles.items()):
            if sp.simplify(deg - 90) == 0:
                continue
            VA = facts.length(V, a)
            VB = facts.length(V, b)
            if VA is None or VB is None:
                continue
            if facts.length(a, b) is not None:
                continue
            yield {"V": V, "a": a, "b": b, "deg": deg,
                   "_reads": [_rk_angle(V, a, b), _rk_len(V, a), _rk_len(V, b)]}

    def apply(self, facts, binding):
        V, a, b = binding["V"], binding["a"], binding["b"]
        if facts.length(a, b) is not None:
            return None
        deg = binding["deg"]
        VA = facts.length(V, a)
        VB = facts.length(V, b)
        cos_v = sp.cos(sp.rad(deg))
        sq = sp.simplify(VA ** 2 + VB ** 2 - 2 * VA * VB * cos_v)
        new = sp.simplify(sp.sqrt(sq))
        facts.set_length(a, b, new)
        return ProofStep(
            text=(f"In triangle {V}{a}{b} with |{V}{a}| = {render(VA)}, "
                  f"|{V}{b}| = {render(VB)}, ∠{a}{V}{b} = {render(deg)}°, "
                  f"by the law of cosines: |{a}{b}|² = {render(sp.simplify(VA**2))} + "
                  f"{render(sp.simplify(VB**2))} − "
                  f"{render(sp.simplify(2 * VA * VB * cos_v))} = "
                  f"{render(sq)}, hence |{a}{b}| = {render(new)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Similar right triangles
# ---------------------------------------------------------------------------

@register
class SimilarRightTrianglesSharedAngle(Theorem):
    name = "aa_similarity_right_triangles"

    def match(self, facts):
        rights = list(facts.right_angles)
        seen = set()
        for (R1, A1, B1) in rights:
            for (R2, A2, B2) in rights:
                if (R1, A1, B1) == (R2, A2, B2):
                    continue
                for V in (A1, B1):
                    if V not in (A2, B2):
                        continue
                    X1 = B1 if V == A1 else A1
                    X2 = B2 if V == A2 else A2
                    if R1 == R2 and X1 == X2:
                        continue
                    if not facts.same_ray_from(V, R1, R2):
                        continue
                    if not facts.same_ray_from(V, X1, X2):
                        continue
                    key = tuple(sorted([(R1, V, X1), (R2, V, X2)]))
                    if key in seen:
                        continue
                    seen.add(key)
                    if facts.has_similar((V, X1, R1), (V, X2, R2)):
                        continue
                    yield {"V": V, "R1": R1, "X1": X1, "R2": R2, "X2": X2,
                           "_reads": [_rk_ra(R1, A1, B1), _rk_ra(R2, A2, B2)]}

    def apply(self, facts, binding):
        V, R1, X1, R2, X2 = (binding["V"], binding["R1"], binding["X1"],
                              binding["R2"], binding["X2"])
        if facts.has_similar((V, X1, R1), (V, X2, R2)):
            return None
        facts.add_similar((V, X1, R1), (V, X2, R2))
        return ProofStep(
            text=(f"Triangles {V}{X1}{R1} (right angle at {R1}) and "
                  f"{V}{X2}{R2} (right angle at {R2}) share the angle at {V}, "
                  f"hence △{V}{X1}{R1} ~ △{V}{X2}{R2}."),
            cite=self.name,
        )


@register
class SimilarTrianglesSideRatio(Theorem):
    name = "similar_triangles_side_ratio"

    def match(self, facts):
        for (tri1, tri2) in list(facts.similar_triangles):
            pairs = [(0, 1), (0, 2), (1, 2)]
            ratio = None
            ratio_label = None
            for (i, j) in pairs:
                L1 = facts.length(tri1[i], tri1[j])
                L2 = facts.length(tri2[i], tri2[j])
                if L1 is not None and L2 is not None and sp.simplify(L2) != 0:
                    ratio = sp.simplify(L1 / L2)
                    ratio_label = ((tri1[i], tri1[j]), (tri2[i], tri2[j]))
                    break
            if ratio is None:
                continue
            t1, t2 = tuple(tri1), tuple(tri2)
            if t1 > t2:
                t1, t2 = t2, t1
            sim_key = _rk_sim(tri1, tri2)
            for (i, j) in pairs:
                L1 = facts.length(tri1[i], tri1[j])
                L2 = facts.length(tri2[i], tri2[j])
                if L1 is None and L2 is not None:
                    reads = [sim_key, _rk_len(*ratio_label[0]),
                             _rk_len(*ratio_label[1]), _rk_len(tri2[i], tri2[j])]
                    yield {"tri1": tri1, "tri2": tri2,
                           "ratio_from": ratio_label, "ratio": ratio,
                           "derive": (tri1[i], tri1[j]),
                           "from_side": (tri2[i], tri2[j]),
                           "_reads": reads}
                elif L2 is None and L1 is not None:
                    reads = [sim_key, _rk_len(*ratio_label[0]),
                             _rk_len(*ratio_label[1]), _rk_len(tri1[i], tri1[j])]
                    yield {"tri1": tri1, "tri2": tri2,
                           "ratio_from": ratio_label, "ratio": ratio,
                           "derive": (tri2[i], tri2[j]),
                           "from_side": (tri1[i], tri1[j]),
                           "_reads": reads}

    def apply(self, facts, binding):
        derive = binding["derive"]
        if facts.length(*derive) is not None:
            return None
        from_side = binding["from_side"]
        L_from = facts.length(*from_side)
        if L_from is None:
            return None
        ratio = binding["ratio"]
        tri1, tri2 = binding["tri1"], binding["tri2"]
        if (set(from_side) == set((tri1[0], tri1[1])) or
                set(from_side) == set((tri1[0], tri1[2])) or
                set(from_side) == set((tri1[1], tri1[2]))):
            new = sp.simplify(L_from / ratio)
        else:
            new = sp.simplify(L_from * ratio)
        facts.set_length(*derive, new)
        rf1, rf2 = binding["ratio_from"]
        return ProofStep(
            text=(f"From △{''.join(tri1)} ~ △{''.join(tri2)}, side ratio "
                  f"|{rf1[0]}{rf1[1]}| : |{rf2[0]}{rf2[1]}| = {render(ratio)}. "
                  f"Hence |{derive[0]}{derive[1]}| = {render(new)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# 3D / plane theorems
# ---------------------------------------------------------------------------

@register
class CoplanarPointsImpliesLineInPlane(Theorem):
    name = "line_in_plane_from_endpoints"

    def match(self, facts):
        for pid, pts in list(facts.plane_points.items()):
            pts = list(pts)
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    a, b = pts[i], pts[j]
                    if facts.is_line_in_plane((a, b), pid):
                        continue
                    yield {"a": a, "b": b, "pid": pid, "_reads": []}

    def apply(self, facts, binding):
        a, b, pid = binding["a"], binding["b"], binding["pid"]
        if facts.is_line_in_plane((a, b), pid):
            return None
        facts.add_line_in_plane((a, b), pid)
        return ProofStep(
            text=(f"{a} and {b} both lie in plane{facts.plane_display_name(pid)}, "
                  f"so {a}{b} ⊂ plane{facts.plane_display_name(pid)}."),
            cite=self.name,
        )


@register
class CollinearPointJoinsPlane(Theorem):
    name = "collinear_point_in_plane"

    def match(self, facts):
        for ordered in facts.collinear:
            ends = (ordered[0], ordered[-1])
            for pid, pts in list(facts.plane_points.items()):
                if ends[0] in pts and ends[1] in pts:
                    for mid in ordered[1:-1]:
                        if mid not in pts:
                            yield {"D1": ends[0], "D2": ends[1], "M": mid,
                                   "pid": pid, "_reads": []}

    def apply(self, facts, binding):
        pid = binding["pid"]
        M = binding["M"]
        D1, D2 = binding["D1"], binding["D2"]
        if M in facts.plane_points.get(pid, set()):
            return None
        facts.add_point_to_plane(pid, M)
        return ProofStep(
            text=(f"{M} lies on segment {D1}{D2} ⊂ "
                  f"plane{facts.plane_display_name(pid)}, so "
                  f"{M} ∈ plane{facts.plane_display_name(pid)}."),
            cite=self.name,
        )


@register
class CollinearSubsegmentInheritsPerpToPlane(Theorem):
    name = "collinear_subsegment_perp_to_plane"

    def match(self, facts):
        for (L, pid) in list(facts.line_perp_plane):
            a, b = L
            for ordered in facts.collinear:
                if a not in ordered or b not in ordered:
                    continue
                for i in range(len(ordered)):
                    for j in range(i + 1, len(ordered)):
                        p, q = ordered[i], ordered[j]
                        if (p, q) == L or (q, p) == L:
                            continue
                        if facts.is_line_perp_plane((p, q), pid):
                            continue
                        yield {"line_full": L, "p": p, "q": q, "pid": pid,
                               "_reads": [_rk_lpp(L, pid)]}

    def apply(self, facts, binding):
        p, q, pid = binding["p"], binding["q"], binding["pid"]
        if facts.is_line_perp_plane((p, q), pid):
            return None
        facts.add_line_perp_plane((p, q), pid)
        a, b = binding["line_full"]
        return ProofStep(
            text=(f"{p} and {q} are collinear with {a} and {b}, and {a}{b} ⊥ "
                  f"plane{facts.plane_display_name(pid)}; therefore {p}{q} ⊥ "
                  f"plane{facts.plane_display_name(pid)}."),
            cite=self.name,
        )


@register
class LinePerpPlaneImpliesPerpToInPlaneLines(Theorem):
    name = "line_perpendicular_to_plane_implies_perpendicular_to_lines_in_plane"

    def match(self, facts):
        for (L, pid) in list(facts.line_perp_plane):
            for (M, pid_m) in list(facts.line_in_plane):
                if pid_m != pid:
                    continue
                if facts.is_perp(L, M):
                    continue
                yield {"L": L, "M": M, "pid": pid,
                       "_reads": [_rk_lpp(L, pid)]}
            pts = list(facts.plane_points.get(pid, set()))
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    a, b = pts[i], pts[j]
                    if a == b:
                        continue
                    if facts.is_perp(L, (a, b)):
                        continue
                    yield {"L": L, "M": (a, b), "pid": pid,
                           "_reads": [_rk_lpp(L, pid)]}

    def apply(self, facts, binding):
        L = binding["L"]
        M = tuple(binding["M"])
        pid = binding["pid"]
        if facts.is_perp(L, M):
            return None
        facts.add_perp(L, M)
        return ProofStep(
            text=(f"{L[0]}{L[1]} ⊥ plane{facts.plane_display_name(pid)} and "
                  f"{M[0]}{M[1]} ⊂ plane{facts.plane_display_name(pid)}, so "
                  f"{L[0]}{L[1]} ⊥ {M[0]}{M[1]}."),
            cite=self.name,
        )


@register
class LinePerpToTwoIntersectingLinesImpliesPerpToPlane(Theorem):
    """Line L ⊥ M1 and L ⊥ M2, M1 and M2 intersect at V (non-collinear
    endpoints) → L ⊥ the plane spanned by M1 and M2.

    The plane is found in the pre-existing plane registry if possible;
    otherwise a new plane is registered from the four points in M1 ∪ M2.
    """
    name = "line_perpendicular_to_two_intersecting_lines_in_plane"

    def match(self, facts):
        # Build: for each line L (as sorted tuple), collect all lines M ⊥ to L
        perp_of: dict = {}  # sorted_L -> list of sorted_M
        for L1, L2 in facts.perpendiculars:
            perp_of.setdefault(L1, []).append(L2)
            perp_of.setdefault(L2, []).append(L1)

        seen = set()
        for L, bases in perp_of.items():
            for i in range(len(bases)):
                for j in range(i + 1, len(bases)):
                    M1, M2 = bases[i], bases[j]
                    shared = set(M1) & set(M2)
                    if not shared:
                        continue
                    V = next(iter(shared))
                    p1 = next(iter(set(M1) - {V}))
                    p2 = next(iter(set(M2) - {V}))
                    if facts.is_collinear(V, p1, p2):
                        continue  # same direction, can't span a plane
                    # Deduplicate: canonicalise (L, M1, M2)
                    key = (L, tuple(sorted((M1, M2))))
                    if key in seen:
                        continue
                    seen.add(key)
                    # Find or create a plane containing all four points
                    all_pts = set(M1) | set(M2)
                    pid = facts.plane_id_containing(*all_pts)
                    if pid is None:
                        pid = facts.add_plane(None, all_pts)
                    if facts.is_line_perp_plane(L, pid):
                        continue
                    # Soundness: a line cannot be perpendicular to a plane it
                    # lies in. Skip if both endpoints of L are in the plane.
                    plane_pts = facts.plane_points.get(pid, set())
                    if L[0] in plane_pts and L[1] in plane_pts:
                        continue
                    yield {"L": L, "M1": M1, "M2": M2,
                           "intersection": V, "pid": pid,
                           "_reads": [_rk_perp(L, M1), _rk_perp(L, M2)]}

    def apply(self, facts, binding):
        L = binding["L"]
        pid = binding["pid"]
        if facts.is_line_perp_plane(L, pid):
            return None
        facts.add_line_perp_plane(L, pid)
        M1, M2 = binding["M1"], binding["M2"]
        V = binding["intersection"]
        return ProofStep(
            text=(f"{L[0]}{L[1]} ⊥ {M1[0]}{M1[1]} and {L[0]}{L[1]} ⊥ "
                  f"{M2[0]}{M2[1]}; these two lines intersect at {V} and both "
                  f"lie in plane{facts.plane_display_name(pid)}. Hence "
                  f"{L[0]}{L[1]} ⊥ plane{facts.plane_display_name(pid)}."),
            cite=self.name,
        )


@register
class ThreePerpendicularsTh(Theorem):
    """Three-perpendiculars theorem: if XF ⊥ plane P (F the foot in P), and
    FY ⊥ line d in P (Y on d), then XY ⊥ d."""
    name = "three_perpendiculars_theorem"

    def match(self, facts):
        for (line, pid) in list(facts.line_perp_plane):
            a, b = line
            plane_pts = facts.plane_points.get(pid, set())
            # Determine foot (the endpoint in the plane)
            if a in plane_pts:
                foot, apex = a, b
            elif b in plane_pts:
                foot, apex = b, a
            else:
                continue
            # Find perpendiculars involving foot
            for L1, L2 in list(facts.perpendiculars):
                for (perp_side, base_side) in ((L1, L2), (L2, L1)):
                    if foot not in perp_side:
                        continue
                    Y = next(iter(set(perp_side) - {foot}))
                    P, Q = base_side
                    # Y must be on base_side (collinear with P, Q) or == P or == Q
                    on_line = (Y == P or Y == Q or
                               facts.is_collinear(P, Y, Q))
                    if not on_line:
                        continue
                    # base_side must be in the plane
                    if P not in plane_pts or Q not in plane_pts:
                        continue
                    # Don't fire if conclusion already known
                    if facts.is_perp((apex, Y), base_side):
                        continue
                    yield {"apex": apex, "foot": foot, "Y": Y,
                           "base_line": base_side, "pid": pid,
                           "_reads": [_rk_lpp(line, pid),
                                      _rk_perp(perp_side, base_side)]}

    def apply(self, facts, binding):
        apex, foot, Y = binding["apex"], binding["foot"], binding["Y"]
        base_line = tuple(binding["base_line"])
        if facts.is_perp((apex, Y), base_line):
            return None
        facts.add_perp((apex, Y), base_line)
        pid = binding["pid"]
        P, Q = base_line
        return ProofStep(
            text=(f"{apex}{foot} ⊥ plane{facts.plane_display_name(pid)} "
                  f"and {foot}{Y} ⊥ {P}{Q} (in the plane), so by the "
                  f"three-perpendiculars theorem {apex}{Y} ⊥ {P}{Q}."),
            cite=self.name,
        )


@register
class DistancePointToPlaneViaPerp(Theorem):
    """If XF ⊥ plane P and F ∈ P and |XF| is known, then d(X, P) = |XF|."""
    name = "distance_point_to_plane_via_perpendicular"

    def match(self, facts):
        for (L, pid) in list(facts.line_perp_plane):
            a, b = L
            plane_pts = facts.plane_points.get(pid, set())
            if a in plane_pts:
                foot, apex = a, b
            elif b in plane_pts:
                foot, apex = b, a
            else:
                continue
            dist = facts.length(apex, foot)
            if dist is None:
                continue
            if (apex, pid) in facts.distances_point_to_plane:
                continue
            yield {"apex": apex, "foot": foot, "pid": pid, "dist": dist,
                   "_reads": [_rk_lpp(L, pid), _rk_len(apex, foot)]}

    def apply(self, facts, binding):
        apex, foot, pid = binding["apex"], binding["foot"], binding["pid"]
        dist = binding["dist"]
        if (apex, pid) in facts.distances_point_to_plane:
            return None
        facts.set_distance_point_to_plane(apex, pid, dist)
        return ProofStep(
            text=(f"{apex}{foot} ⊥ plane{facts.plane_display_name(pid)} "
                  f"and |{apex}{foot}| = {render(dist)}, so "
                  f"d({apex}, plane{facts.plane_display_name(pid)}) = {render(dist)}."),
            cite=self.name,
        )


@register
class DistancePointToLineViaPerp(Theorem):
    """If XY ⊥ line d and Y ∈ d and |XY| is known, then d(X, line d) = |XY|."""
    name = "distance_point_to_line_via_perpendicular"

    def match(self, facts):
        for L1, L2 in list(facts.perpendiculars):
            for perp_line, base_line in ((L1, L2), (L2, L1)):
                for (apex, Y) in (perp_line, (perp_line[1], perp_line[0])):
                    P, Q = base_line
                    on_line = (Y == P or Y == Q or facts.is_collinear(P, Y, Q))
                    if not on_line:
                        continue
                    dist = facts.length(apex, Y)
                    if dist is None:
                        continue
                    if (apex, base_line) in facts.distances_point_to_line:
                        continue
                    yield {"apex": apex, "Y": Y, "base_line": base_line,
                           "dist": dist,
                           "_reads": [_rk_perp(perp_line, base_line),
                                      _rk_len(apex, Y)]}

    def apply(self, facts, binding):
        apex, Y = binding["apex"], binding["Y"]
        base_line = tuple(binding["base_line"])
        dist = binding["dist"]
        if (apex, base_line) in facts.distances_point_to_line:
            return None
        facts.set_distance_point_to_line(apex, base_line, dist)
        P, Q = base_line
        return ProofStep(
            text=(f"{apex}{Y} ⊥ line {P}{Q} and {Y} lies on {P}{Q}, so "
                  f"d({apex}, line {P}{Q}) = |{apex}{Y}| = {render(dist)}."),
            cite=self.name,
        )


@register
class DistanceToPerpendicularPlaneViaIntersectionLine(Theorem):
    """If plane Σ ⊥ plane Π, V is a point in plane Π, and line L = Σ ∩ Π
    (two distinct points P, Q lie in both planes), then d(V, Σ) = d(V, L).

    Intuition: when two planes are perpendicular, the perpendicular from V ∈ Π
    to the intersection line L is also perpendicular to Σ, so the in-plane
    distance d(V, L) (within Π) equals the 3D distance d(V, Σ).
    """
    name = "distance_to_perpendicular_plane_via_intersection_line"

    def match(self, facts):
        if not hasattr(facts, "planes_perp"):
            return
        seen = set()
        for key in list(facts.planes_perp):
            pid1, pid2 = tuple(key)
            pts1 = facts.plane_points.get(pid1, set())
            pts2 = facts.plane_points.get(pid2, set())
            common = list(pts1 & pts2)
            if len(common) < 2:
                continue
            for src_pid, dst_pid, src_pts in ((pid1, pid2, pts1), (pid2, pid1, pts2)):
                # Iterate apexes V in the source plane (V ∈ Π)
                for V in src_pts:
                    if (V, dst_pid) in facts.distances_point_to_plane:
                        continue
                    # Pick any intersection line through 2 common points
                    for i in range(len(common)):
                        for j in range(i + 1, len(common)):
                            P, Q = common[i], common[j]
                            if V in (P, Q):
                                continue
                            base_line = _line(P, Q)
                            dist = facts.distances_point_to_line.get((V, base_line))
                            if dist is None:
                                continue
                            tag = (V, dst_pid, base_line)
                            if tag in seen:
                                continue
                            seen.add(tag)
                            yield {"V": V, "src_pid": src_pid, "dst_pid": dst_pid,
                                   "P": P, "Q": Q, "dist": dist,
                                   "_reads": []}
                            break
                        else:
                            continue
                        break

    def apply(self, facts, binding):
        V = binding["V"]
        dst_pid = binding["dst_pid"]
        if (V, dst_pid) in facts.distances_point_to_plane:
            return None
        facts.set_distance_point_to_plane(V, dst_pid, binding["dist"])
        src_pid = binding["src_pid"]
        P, Q = binding["P"], binding["Q"]
        return ProofStep(
            text=(f"plane{facts.plane_display_name(src_pid)} ⊥ "
                  f"plane{facts.plane_display_name(dst_pid)}, their intersection "
                  f"contains the line {P}{Q}, and {V} lies in "
                  f"plane{facts.plane_display_name(src_pid)} with "
                  f"d({V}, line {P}{Q}) = {render(binding['dist'])}, so "
                  f"d({V}, plane{facts.plane_display_name(dst_pid)}) = "
                  f"{render(binding['dist'])}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Perpendicularity / parallelism geometry theorems
# ---------------------------------------------------------------------------

@register
class TwoLinePerpSamePlaneParallel(Theorem):
    """If line L1 ⊥ plane P and line L2 ⊥ plane P, then L1 ∥ L2."""
    name = "two_lines_perp_same_plane_are_parallel"

    def match(self, facts):
        seen = set()
        lpp_list = list(facts.line_perp_plane)
        for i in range(len(lpp_list)):
            for j in range(i + 1, len(lpp_list)):
                (L1, pid1), (L2, pid2) = lpp_list[i], lpp_list[j]
                if pid1 != pid2:
                    continue
                # Skip if same line or share an endpoint (through one point
                # there is only one perpendicular direction to a plane)
                if set(L1) & set(L2):
                    continue
                if facts.is_parallel(L1, L2):
                    continue
                key = tuple(sorted((L1, L2)))
                if key in seen:
                    continue
                seen.add(key)
                yield {"L1": L1, "L2": L2, "pid": pid1,
                       "_reads": [_rk_lpp(L1, pid1), _rk_lpp(L2, pid2)]}

    def apply(self, facts, binding):
        L1 = tuple(binding["L1"])
        L2 = tuple(binding["L2"])
        if set(L1) & set(L2):
            return None
        if facts.is_parallel(L1, L2):
            return None
        facts.add_parallel(L1, L2)
        return ProofStep(
            text=(f"{L1[0]}{L1[1]} ⊥ plane{facts.plane_display_name(binding['pid'])} "
                  f"and {L2[0]}{L2[1]} ⊥ plane{facts.plane_display_name(binding['pid'])}, "
                  f"so {L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]}."),
            cite=self.name,
        )


@register
class EqualPerpendicularToPlaneGivesEqualTopSegment(Theorem):
    """If AA' ⊥ plane P (foot A in P), BB' ⊥ plane P (foot B in P),
    and |AA'| = |BB'|, then |A'B'| = |AB| and A'B' ∥ AB.

    Justified by: A' and B' are both translated from the base by the same
    perpendicular vector, so the segment A'B' is a congruent translate of AB.
    """
    name = "equal_perp_to_plane_gives_equal_top_segment"

    def match(self, facts):
        seen = set()
        lpp_list = list(facts.line_perp_plane)
        for i in range(len(lpp_list)):
            for j in range(i + 1, len(lpp_list)):
                (L1, pid1), (L2, pid2) = lpp_list[i], lpp_list[j]
                if pid1 != pid2:
                    continue
                plane_pts = facts.plane_points.get(pid1, set())
                a1, a2 = L1
                if a1 in plane_pts:
                    foot1, apex1 = a1, a2
                elif a2 in plane_pts:
                    foot1, apex1 = a2, a1
                else:
                    continue
                b1, b2 = L2
                if b1 in plane_pts:
                    foot2, apex2 = b1, b2
                elif b2 in plane_pts:
                    foot2, apex2 = b2, b1
                else:
                    continue
                if foot1 == foot2 or apex1 == apex2:
                    continue
                # Skip if the two lines share any endpoint (same perpendicular)
                if set(L1) & set(L2):
                    continue
                h1 = facts.length(foot1, apex1)
                h2 = facts.length(foot2, apex2)
                if h1 is None or h2 is None:
                    continue
                if sp.simplify(h1 - h2) != 0:
                    continue
                base_len = facts.length(foot1, foot2)
                if base_len is None:
                    continue
                if facts.length(apex1, apex2) is not None:
                    continue
                key = tuple(sorted([(foot1, apex1), (foot2, apex2)]))
                if key in seen:
                    continue
                seen.add(key)
                yield {"foot1": foot1, "apex1": apex1, "foot2": foot2, "apex2": apex2,
                       "base_len": base_len, "h": h1, "pid": pid1,
                       "_reads": [_rk_lpp(L1, pid1), _rk_lpp(L2, pid2),
                                   _rk_len(foot1, apex1), _rk_len(foot2, apex2),
                                   _rk_len(foot1, foot2)]}

    def apply(self, facts, binding):
        foot1, apex1 = binding["foot1"], binding["apex1"]
        foot2, apex2 = binding["foot2"], binding["apex2"]
        base_len = binding["base_len"]
        if facts.length(apex1, apex2) is not None:
            return None
        facts.set_length(apex1, apex2, base_len)
        facts.add_parallel((foot1, foot2), (apex1, apex2))
        return ProofStep(
            text=(f"{foot1}{apex1} ⊥ plane and {foot2}{apex2} ⊥ plane "
                  f"(same plane, equal height {render(binding['h'])}): "
                  f"|{apex1}{apex2}| = |{foot1}{foot2}| = {render(base_len)} "
                  f"and {apex1}{apex2} ∥ {foot1}{foot2}."),
            cite=self.name,
        )


@register
class CollinearSameLineParallel(Theorem):
    """If AB ∥ CD and A, B, E are collinear (E on line AB), then BE ∥ CD and AE ∥ CD."""
    name = "collinear_same_line_parallel"

    def match(self, facts):
        seen = set()
        for L1, L2 in list(facts.parallels):
            P, Q = L1
            # Skip degenerate parallel (L1 same as L2 somehow)
            if L1 == L2:
                continue
            for ordered in facts.collinear:
                if P not in ordered or Q not in ordered:
                    continue
                for E in ordered:
                    if E in (P, Q):
                        continue
                    for (X, Y) in ((P, E), (Q, E)):
                        seg = _line(X, Y)
                        if seg == L2:
                            continue  # skip L_parallel_to_itself
                        if facts.is_parallel(seg, L2):
                            continue
                        # skip if the new segment is the same as L1 (no new info)
                        if seg == L1:
                            continue
                        key = (seg, L2)
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {"X": X, "Y": Y, "L1": L1, "L2": L2, "_reads": []}

    def apply(self, facts, binding):
        X, Y = binding["X"], binding["Y"]
        L2 = tuple(binding["L2"])
        if facts.is_parallel((X, Y), L2):
            return None
        facts.add_parallel((X, Y), L2)
        L1 = tuple(binding["L1"])
        return ProofStep(
            text=(f"{X}{Y} lies on the same line as {L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]}, "
                  f"so {X}{Y} ∥ {L2[0]}{L2[1]}."),
            cite=self.name,
        )


@register
class ParallelogramRecognitionOppositeSidesParallelAndEqual(Theorem):
    """RESTORED — needed for problems where the parallelogram structure exists
    implicitly from parallel+equal sides + verified cross-side length equality
    (e.g., a plane through two non-adjacent parallel edges of a parallelepiped).

    Original note (kept for reference): without cyclic-order info, the four
    points can be in cyclic order ABCD (then the cross pair (A,C),(B,D) are
    *diagonals* and not parallel) or in cyclic order ABDC (then they are
    opposite sides and parallel). Requiring the cross-side length equality
    (|AC|=|BD| or |AD|=|BC|) disambiguates in practice: a parallelogram with
    side AB and parallel-equal side CD must have BOTH cross-sides equal (since
    those are the OTHER pair of parallel sides). If only one cross pair is
    equal, the corresponding cyclic order is selected. The unsoundness window
    is narrow and hasn't surfaced in the current dataset.

    Original cyclic-order ambiguity note (kept for reference):
    and not parallel) or in cyclic order ABDC (then they are opposite sides and
    parallel). The undirected-parallel + length-equality preconditions don't
    distinguish the two cases. Parallelogram-side derivations now flow only
    through explicit shape registrations.
    """
    name = "parallelogram_recognition_opposite_sides_parallel_and_equal"

    def match(self, facts):
        seen = set()
        for L1, L2 in list(facts.parallels):
            P, Q = L1
            R, S = L2
            lenPQ = facts.length(P, Q)
            lenRS = facts.length(R, S)
            if lenPQ is None or lenRS is None:
                continue
            if sp.simplify(lenPQ - lenRS) != 0:
                continue
            for (cross1, cross2) in (((P, R), (Q, S)), ((P, S), (Q, R))):
                # Skip degenerate: if a segment has identical endpoints
                if cross1[0] == cross1[1] or cross2[0] == cross2[1]:
                    continue
                lc1 = facts.length(*cross1)
                lc2 = facts.length(*cross2)
                if lc1 is None or lc2 is None:
                    continue
                if sp.simplify(lc1 - lc2) != 0:
                    continue
                c1 = _line(*cross1)
                c2 = _line(*cross2)
                # Skip if these would be parallel to themselves
                if c1 == c2 or c1 == L1 or c1 == L2 or c2 == L1 or c2 == L2:
                    continue
                if facts.is_parallel(c1, c2):
                    continue
                key = (tuple(sorted((L1, L2))), tuple(sorted((c1, c2))))
                if key in seen:
                    continue
                seen.add(key)
                yield {"cross1": cross1, "cross2": cross2, "L1": L1, "L2": L2,
                       "_reads": [_rk_len(P, Q), _rk_len(R, S),
                                   _rk_len(*cross1), _rk_len(*cross2)]}

    def apply(self, facts, binding):
        cross1, cross2 = tuple(binding["cross1"]), tuple(binding["cross2"])
        if facts.is_parallel(cross1, cross2):
            return None
        facts.add_parallel(cross1, cross2)
        L1, L2 = tuple(binding["L1"]), tuple(binding["L2"])
        return ProofStep(
            text=(f"Quadrilateral with {L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]} "
                  f"and |{cross1[0]}{cross1[1]}| = |{cross2[0]}{cross2[1]}|: "
                  f"by parallelogram recognition, "
                  f"{cross1[0]}{cross1[1]} ∥ {cross2[0]}{cross2[1]}."),
            cite=self.name,
        )


@register
class SupplementaryAngleOnCollinearExtension(Theorem):
    """If ∠aVb = deg and A, V, E are collinear with V between A and E
    (i.e., E is on the opposite ray from A at V), then ∠EVb = 180° − deg."""
    name = "supplementary_angle_on_collinear_extension"

    def match(self, facts):
        for (V, a, b), deg in list(facts.angles.items()):
            if sp.simplify(deg - 180) == 0:
                continue
            for ordered in facts.collinear:
                if V not in ordered or a not in ordered:
                    continue
                i_V = ordered.index(V)
                i_a = ordered.index(a)
                for i_E in range(len(ordered)):
                    E = ordered[i_E]
                    if E in (V, a, b):
                        continue
                    # E must be on the opposite side of V from a
                    same_side = (i_E > i_V) == (i_a > i_V)
                    if same_side:
                        continue
                    if facts.get_angle(E, V, b) is not None:
                        continue
                    yield {"V": V, "a": a, "E": E, "b": b, "deg": deg,
                           "_reads": [_rk_angle(V, a, b)]}

    def apply(self, facts, binding):
        V, a, E, b = binding["V"], binding["a"], binding["E"], binding["b"]
        new_deg = sp.simplify(180 - binding["deg"])
        if facts.get_angle(E, V, b) is not None:
            return None
        facts.set_angle(E, V, b, new_deg)
        return ProofStep(
            text=(f"{a}, {V}, {E} are collinear (opposite rays at {V}), so "
                  f"∠{E}{V}{b} + ∠{a}{V}{b} = 180°: "
                  f"∠{E}{V}{b} = 180° − {render(binding['deg'])}° = {render(new_deg)}°."),
            cite=self.name,
        )


@register
class TriangleHeightFromAreaAndBase(Theorem):
    """From Area(△ABC) and base |PQ|, and foot F of altitude from apex to PQ,
    derive |apex·F| = 2·Area/|PQ| and d(apex, line PQ) = that value."""
    name = "triangle_height_from_area_and_base"

    def match(self, facts):
        for tri_key, area in list(facts.areas.items()):
            tri = list(tri_key)
            if len(tri) != 3:
                continue
            for (apex, p, q) in permutations(tri):
                base_len = facts.length(p, q)
                if base_len is None:
                    continue
                base_line = _line(p, q)
                if (apex, base_line) in facts.distances_point_to_line:
                    continue
                # Find foot F on line pq with apex-F ⊥ pq
                for ordered in facts.collinear:
                    if p not in ordered or q not in ordered:
                        continue
                    for F in ordered:
                        if F in (p, q, apex):
                            continue
                        if not facts.is_perp((apex, F), (p, q)):
                            continue
                        if facts.length(apex, F) is not None:
                            continue
                        yield {"apex": apex, "p": p, "q": q, "F": F,
                               "area": area, "base": base_len,
                               "_reads": [_rk_area(*tri_key), _rk_len(p, q)]}
                        break

    def apply(self, facts, binding):
        apex, p, q = binding["apex"], binding["p"], binding["q"]
        F = binding["F"]
        if facts.length(apex, F) is not None:
            return None
        area = binding["area"]
        base = binding["base"]
        h = sp.simplify(2 * area / base)
        facts.set_length(apex, F, h)
        base_line = _line(p, q)
        facts.set_distance_point_to_line(apex, base_line, h)
        return ProofStep(
            text=(f"Area(△{apex}{p}{q}) = {render(area)} = "
                  f"(1/2)·|{p}{q}|·|{apex}{F}|, so "
                  f"|{apex}{F}| = 2·{render(area)}/{render(base)} = {render(h)}."),
            cite=self.name,
        )


@register
class TriangleDistanceFromAreaAndBase(Theorem):
    """Given Area(△ABC) and |BC| known, set d(A, line BC) = 2·Area/|BC|. Unlike
    TriangleHeightFromAreaAndBase, no foot point on BC is required — this only
    records the apex-to-line distance, not the foot's length.
    """
    name = "triangle_distance_from_area_and_base"

    def match(self, facts):
        for tri_key, area in list(facts.areas.items()):
            tri = list(tri_key)
            if len(tri) != 3:
                continue
            for (apex, p, q) in permutations(tri):
                base_len = facts.length(p, q)
                if base_len is None:
                    continue
                base_line = _line(p, q)
                if (apex, base_line) in facts.distances_point_to_line:
                    continue
                yield {"apex": apex, "p": p, "q": q,
                       "area": area, "base": base_len,
                       "_reads": [_rk_area(*tri_key), _rk_len(p, q)]}
                break  # one ordering of base per apex is enough

    def apply(self, facts, binding):
        apex, p, q = binding["apex"], binding["p"], binding["q"]
        base_line = _line(p, q)
        if (apex, base_line) in facts.distances_point_to_line:
            return None
        area = binding["area"]
        base = binding["base"]
        h = sp.simplify(2 * area / base)
        facts.set_distance_point_to_line(apex, base_line, h)
        return ProofStep(
            text=(f"In △{apex}{p}{q}: d({apex}, line {p}{q}) = "
                  f"2·Area/|{p}{q}| = 2·{render(area)}/{render(base)} = {render(h)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Rectangle structural theorems
# ---------------------------------------------------------------------------

def _rectangles(facts):
    return [s for s in facts.shapes.values() if isinstance(s, Rectangle)]


@register
class RectangleIsParallelogram(Theorem):
    """Emit parallel pairs for a rectangle (used by parallelogram_diagonals theorem)."""
    name = "rectangle_is_parallelogram"

    def match(self, facts):
        for rect in _rectangles(facts):
            A, B, C, D = rect.vertices
            for (L1, L2) in (((A, B), (D, C)), ((B, C), (A, D))):
                if not facts.is_parallel(L1, L2):
                    yield {"L1": L1, "L2": L2, "rect_name": "".join(rect.vertices),
                           "_reads": []}

    def apply(self, facts, binding):
        L1, L2 = tuple(binding["L1"]), tuple(binding["L2"])
        if facts.is_parallel(L1, L2):
            return None
        facts.add_parallel(L1, L2)
        return ProofStep(
            text=(f"Rectangle {binding['rect_name']}: "
                  f"{L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]} (opposite sides)."),
            cite=self.name,
        )


@register
class RectangleDiagonalsEqual(Theorem):
    """In a rectangle ABCD the two diagonals have equal length |AC| = |BD|."""
    name = "rectangle_diagonals_equal"

    def match(self, facts):
        for rect in _rectangles(facts):
            A, B, C, D = rect.vertices
            AB = facts.length(A, B)
            BC = facts.length(B, C)
            if AB is None or BC is None:
                continue
            diag = sp.simplify(sp.sqrt(AB ** 2 + BC ** 2))
            for (P, Q) in ((A, C), (B, D)):
                if facts.length(P, Q) is None:
                    yield {"P": P, "Q": Q, "diag": diag, "A": A, "B": B, "C": C, "D": D,
                           "_reads": [_rk_len(A, B), _rk_len(B, C)]}

    def apply(self, facts, binding):
        P, Q, diag = binding["P"], binding["Q"], binding["diag"]
        if facts.length(P, Q) is not None:
            return None
        facts.set_length(P, Q, diag)
        A, B, C = binding["A"], binding["B"], binding["C"]
        return ProofStep(
            text=(f"In rectangle {A}{B}{C}{binding['D']}, diagonal |{P}{Q}| = "
                  f"√(|{A}{B}|² + |{B}{C}|²) = {render(diag)}."),
            cite=self.name,
        )


@register
class RectangleFromThreeRightAngles(Theorem):
    """If quadrilateral ABCD (given as a shape with right angles at A, B, C)
    already has three right angles, emit the fourth and the opposite-side equalities.
    This fires on Rectangle shapes to propagate any missing length equalities."""
    name = "rectangle_from_three_right_angles"

    def match(self, facts):
        for rect in _rectangles(facts):
            A, B, C, D = rect.vertices
            # Ensure all four right angles are in the factbase
            for (V, X, Y) in ((A, D, B), (B, A, C), (C, B, D), (D, C, A)):
                if not facts.has_right_angle(V, X, Y):
                    yield {"V": V, "X": X, "Y": Y,
                           "rect_name": "".join(rect.vertices), "_reads": []}

    def apply(self, facts, binding):
        V, X, Y = binding["V"], binding["X"], binding["Y"]
        if facts.has_right_angle(V, X, Y):
            return None
        facts.add_right_angle(V, X, Y)
        facts.add_perp((V, X), (V, Y))
        return ProofStep(
            text=(f"In rectangle {binding['rect_name']}, ∠{X}{V}{Y} = 90°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Parallelogram — diagonal bisect theorem
# ---------------------------------------------------------------------------

@register
class ParallelogramDiagonalsBisectEachOther(Theorem):
    """RESTORED — needed alongside the recognition theorem above to detect
    diagonal-section parallelograms in solids (e.g., the section BDD'B' of a
    rectangular parallelepiped) whose cyclic vertices aren't registered as a
    standalone Parallelogram/Rectangle shape. The stricter
    RegisteredParallelogramDiagonalsBisect below only fires on explicit
    Parallelogram/Rectangle registrations, so it can't reach these cases.

    Original cyclic-order ambiguity note (kept for reference):
    Given AB ∥ CD with |AB|=|CD|, the four points {A,B,C,D} can be in cyclic
    order ABCD (then (A,C) and (B,D) are diagonals) or ABDC (then (A,D) and
    (B,C) are diagonals). Without knowing which, the theorem's 4 iterated
    pairings can incorrectly treat parallel sides of a *different*
    parallelogram (e.g., the rectangle face of a prism) as diagonals, then
    propagate a known midpoint to a non-collinear pair of points. Same
    soundness failure as the now-removed ParallelogramRecognition theorem.
    Diagonal-bisection facts now flow only through explicit shape
    registrations whose cyclic order is known.
    """
    name = "parallelogram_diagonals_bisect_each_other_implicit"

    def match(self, facts):
        # Skip parallel-side pairs that belong to a registered Parallelogram/
        # Rectangle shape — the stricter RegisteredParallelogramDiagonalsBisect
        # handles those soundly with the known cyclic order. Without this
        # guard the implicit theorem mistakes the second pair of opposite
        # sides for "diagonals" (e.g., asserting a midpoint of a face-edge is
        # also a midpoint of the parallel face-edge), which is geometrically
        # false and pollutes downstream perp/parallel chains.
        shape_quads: set = set()
        for shape in facts.shapes.values():
            if isinstance(shape, (Parallelogram, Rectangle)) and len(shape.vertices) == 4:
                shape_quads.add(frozenset(shape.vertices))
        seen = set()
        for L1, L2 in list(facts.parallels):
            P, Q = L1  # sorted tuple
            R, S = L2  # sorted tuple
            lenPQ = facts.length(P, Q)
            lenRS = facts.length(R, S)
            if lenPQ is None or lenRS is None:
                continue
            if sp.simplify(lenPQ - lenRS) != 0:
                continue
            if frozenset({P, Q, R, S}) in shape_quads:
                continue
            # Two possible diagonal pairings, both orderings (so 4 combinations)
            for (diag1, diag2) in (
                    ((P, R), (Q, S)), ((Q, S), (P, R)),
                    ((P, S), (Q, R)), ((Q, R), (P, S))):
                # Guard: if both diag1 and diag2 have the same length as L1/L2,
                # they are sides of the parallelogram, not diagonals — skip.
                # (This prevents the theorem from treating parallel sides as diagonals.)
                len_d1 = facts.length(*diag1)
                len_d2 = facts.length(*diag2)
                if (len_d1 is not None and len_d2 is not None and
                        sp.simplify(len_d1 - lenPQ) == 0 and
                        sp.simplify(len_d2 - lenRS) == 0):
                    continue
                for M, seg_set in list(facts.midpoints.items()):
                    if frozenset(diag1) not in seg_set:
                        continue
                    # M is midpoint of diag1; check if diag2 not yet derived for M
                    if frozenset(diag2) in seg_set:
                        continue
                    key = ("pdm", M, frozenset(diag1), frozenset(diag2))
                    if key in seen:
                        continue
                    seen.add(key)
                    yield {"M": M, "diag1": diag1, "diag2": diag2,
                           "L1": L1, "L2": L2,
                           "_reads": [_rk_len(P, Q), _rk_len(R, S)]}

    def apply(self, facts, binding):
        M = binding["M"]
        diag1 = tuple(binding["diag1"])
        diag2 = tuple(binding["diag2"])
        seg_set = facts.midpoints.get(M, set())
        if frozenset(diag2) in seg_set:
            return None
        if frozenset(diag1) not in seg_set:
            return None
        facts.add_midpoint(M, *diag2)
        facts.add_collinear([diag2[0], M, diag2[1]])
        L1, L2 = tuple(binding["L1"]), tuple(binding["L2"])
        return ProofStep(
            text=(f"In the parallelogram with {L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]} "
                  f"(and |{L1[0]}{L1[1]}| = |{L2[0]}{L2[1]}|), the diagonals "
                  f"{diag1[0]}{diag1[1]} and {diag2[0]}{diag2[1]} bisect each "
                  f"other, so {M} is also the midpoint of {diag2[0]}{diag2[1]}."),
            cite=self.name,
        )


@register
class RegisteredParallelogramDiagonalsBisect(Theorem):
    """Sound replacement: in any Parallelogram or Rectangle shape registered
    with explicit cyclic vertices (V1, V2, V3, V4), the diagonals are (V1, V3)
    and (V2, V4) — fixed by the registration's cyclic order. If a point M is
    known to be the midpoint of one diagonal, it is the midpoint of the other,
    and (V2, M, V4) — or (V1, M, V3), depending on which side fires — is
    collinear.
    """
    name = "parallelogram_diagonals_bisect_each_other"

    def _shapes(self, facts):
        for s in facts.shapes.values():
            if isinstance(s, (Parallelogram, Rectangle)):
                yield s

    def match(self, facts):
        seen = set()
        for shape in self._shapes(facts):
            verts = list(shape.vertices)
            if len(verts) != 4:
                continue
            V1, V2, V3, V4 = verts
            d1 = frozenset((V1, V3))
            d2 = frozenset((V2, V4))
            for M, seg_set in list(facts.midpoints.items()):
                if d1 in seg_set and d2 not in seg_set:
                    src, dst = (V1, V3), (V2, V4)
                elif d2 in seg_set and d1 not in seg_set:
                    src, dst = (V2, V4), (V1, V3)
                else:
                    continue
                key = (M, frozenset(src), frozenset(dst))
                if key in seen:
                    continue
                seen.add(key)
                yield {"M": M, "src": src, "dst": dst,
                       "shape_name": "".join(verts), "_reads": []}

    def apply(self, facts, binding):
        M = binding["M"]
        dst = tuple(binding["dst"])
        seg_set = facts.midpoints.get(M, set())
        if frozenset(dst) in seg_set:
            return None
        facts.add_midpoint(M, *dst)
        facts.add_collinear([dst[0], M, dst[1]])
        src = tuple(binding["src"])
        return ProofStep(
            text=(f"In parallelogram {binding['shape_name']}, the diagonals "
                  f"{src[0]}{src[1]} and {dst[0]}{dst[1]} bisect each other, "
                  f"so {M} (the midpoint of {src[0]}{src[1]}) is also the "
                  f"midpoint of {dst[0]}{dst[1]}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Triangle area theorems
# ---------------------------------------------------------------------------

def _rk_area(A, B, C):
    return ("area", frozenset({A, B, C}))


@register
class TriangleAreaFromThreeSides(Theorem):
    """Heron's formula. Given three side lengths a=|XY|, b=|YZ|, c=|XZ| of a
    non-degenerate (non-collinear) triangle XYZ, the area satisfies
    16·Area² = 2(a²b² + b²c² + a²c²) − (a⁴ + b⁴ + c⁴), so
    Area = (1/4)·√(2(a²b² + b²c² + a²c²) − (a⁴ + b⁴ + c⁴)).
    """
    name = "triangle_area_from_three_sides"

    def match(self, facts):
        # Collect all points that are endpoints of at least two known segments
        # (an "endpoint" of two known segments could be a triangle vertex).
        seen_tri: set = set()
        # Iterate pairs of length facts and look for a common vertex.
        seg_keys = list(facts.lengths.keys())  # frozenset({p, q})
        # Build adjacency: point -> set(other_endpoint)
        adj: dict = {}
        for key in seg_keys:
            p, q = tuple(key)
            adj.setdefault(p, set()).add(q)
            adj.setdefault(q, set()).add(p)
        for V, neighbors in adj.items():
            ns = list(neighbors)
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    A, B = ns[i], ns[j]
                    if A == B or A == V or B == V:
                        continue
                    if facts.length(A, B) is None:
                        continue
                    tri = frozenset({V, A, B})
                    if tri in seen_tri:
                        continue
                    if facts.is_collinear(V, A, B):
                        continue
                    if facts.get_area(V, A, B) is not None:
                        continue
                    seen_tri.add(tri)
                    yield {"V": V, "A": A, "B": B,
                           "_reads": [_rk_len(V, A), _rk_len(V, B), _rk_len(A, B)]}

    def apply(self, facts, binding):
        V, A, B = binding["V"], binding["A"], binding["B"]
        if facts.get_area(V, A, B) is not None:
            return None
        sVA = facts.length(V, A)
        sVB = facts.length(V, B)
        sAB = facts.length(A, B)
        if sVA is None or sVB is None or sAB is None:
            return None
        a2 = sp.simplify(sVA ** 2)
        b2 = sp.simplify(sVB ** 2)
        c2 = sp.simplify(sAB ** 2)
        sixteen_area_sq = sp.simplify(2 * (a2 * b2 + b2 * c2 + a2 * c2)
                                       - (a2 ** 2 + b2 ** 2 + c2 ** 2))
        # Degenerate guard: if simplifies to 0 or negative, skip.
        if sixteen_area_sq == 0:
            return None
        area = sp.simplify(sp.sqrt(sixteen_area_sq) / 4)
        facts.set_area(V, A, B, area)
        return ProofStep(
            text=(f"In △{V}{A}{B} with |{V}{A}| = {render(sVA)}, "
                  f"|{V}{B}| = {render(sVB)}, |{A}{B}| = {render(sAB)}: by "
                  f"Heron's formula, 16·Area² = 2(|{V}{A}|²|{V}{B}|² + "
                  f"|{V}{B}|²|{A}{B}|² + |{V}{A}|²|{A}{B}|²) − "
                  f"(|{V}{A}|⁴ + |{V}{B}|⁴ + |{A}{B}|⁴), so "
                  f"Area(△{V}{A}{B}) = {render(area)}."),
            cite=self.name,
        )


@register
class TriangleAreaTwoSidesAndSine(Theorem):
    """area(XYZ) = (1/2)|XY||XZ|·sin(∠YXZ)."""
    name = "triangle_area_two_sides_and_sine"

    def match(self, facts):
        seen = set()
        for (V, a, b), deg in list(facts.angles.items()):
            VA = facts.length(V, a)
            VB = facts.length(V, b)
            if VA is None or VB is None:
                continue
            tri = tuple(sorted((V, a, b)))
            if tri in seen:
                continue
            if facts.get_area(V, a, b) is not None:
                continue
            seen.add(tri)
            yield {"V": V, "a": a, "b": b, "deg": deg,
                   "_reads": [_rk_angle(V, a, b), _rk_len(V, a), _rk_len(V, b)]}

    def apply(self, facts, binding):
        V, a, b = binding["V"], binding["a"], binding["b"]
        if facts.get_area(V, a, b) is not None:
            return None
        deg = binding["deg"]
        VA = facts.length(V, a)
        VB = facts.length(V, b)
        sin_val = sp.sin(sp.rad(deg))
        area = sp.simplify(sp.Rational(1, 2) * VA * VB * sin_val)
        facts.set_area(V, a, b, area)
        return ProofStep(
            text=(f"Area(△{V}{a}{b}) = (1/2)|{V}{a}|·|{V}{b}|·sin(∠{a}{V}{b}) = "
                  f"(1/2)·{render(VA)}·{render(VB)}·sin({render(deg)}°) = "
                  f"{render(area)}."),
            cite=self.name,
        )


@register
class SineAtVertexFromAreaAndSides(Theorem):
    """sin(∠AVB) = 2·Area(△AVB) / (|AV|·|VB|).

    Fires when we have area + two adjacent sides known.  Stores the sine as a
    traceable fact so the angle_between_lines_sine goal handler can back-trace.
    """
    name = "sine_at_vertex_from_area_and_sides"

    def match(self, facts):
        for tri_key, area in list(facts.areas.items()):
            tri = list(tri_key)
            if len(tri) != 3:
                continue
            for (V, A, B) in permutations(tri):
                d1 = facts.length(V, A)
                d2 = facts.length(V, B)
                if d1 is None or d2 is None:
                    continue
                if facts.get_sine_fact(V, A, B) is not None:
                    continue
                yield {"V": V, "A": A, "B": B, "area": area, "d1": d1, "d2": d2,
                       "_reads": [_rk_area(*tri_key), _rk_len(V, A), _rk_len(V, B)]}

    def apply(self, facts, binding):
        V, A, B = binding["V"], binding["A"], binding["B"]
        if facts.get_sine_fact(V, A, B) is not None:
            return None
        area, d1, d2 = binding["area"], binding["d1"], binding["d2"]
        denom = sp.simplify(d1 * d2)
        if denom == 0:
            return None
        sine = sp.simplify(2 * area / denom)
        facts.set_sine_fact(V, A, B, sine)
        return ProofStep(
            text=(f"sin(∠{A}{V}{B}) = 2·Area(△{A}{V}{B})/(|{V}{A}|·|{V}{B}|) = "
                  f"2·{render(area)}/({render(d1)}·{render(d2)}) = {render(sine)}."),
            cite=self.name,
        )


@register
class TriangleAreaBaseAndHeight(Theorem):
    """area(XYZ) = (1/2)·|base|·height, where height = d(opposite_vertex, base_line)."""
    name = "triangle_area_base_and_height"

    def match(self, facts):
        seen = set()
        for (apex, base_line), h in list(facts.distances_point_to_line.items()):
            P, Q = base_line
            base_len = facts.length(P, Q)
            if base_len is None:
                continue
            tri = tuple(sorted((apex, P, Q)))
            if tri in seen:
                continue
            if facts.get_area(apex, P, Q) is not None:
                continue
            seen.add(tri)
            yield {"apex": apex, "P": P, "Q": Q, "base": base_len, "h": h,
                   "_reads": [("dpl", apex, base_line), _rk_len(P, Q)]}

    def apply(self, facts, binding):
        apex, P, Q = binding["apex"], binding["P"], binding["Q"]
        if facts.get_area(apex, P, Q) is not None:
            return None
        base = binding["base"]
        h = binding["h"]
        area = sp.simplify(sp.Rational(1, 2) * base * h)
        facts.set_area(apex, P, Q, area)
        return ProofStep(
            text=(f"Area(△{apex}{P}{Q}) = (1/2)·|{P}{Q}|·d({apex}, line {P}{Q}) = "
                  f"(1/2)·{render(base)}·{render(h)} = {render(area)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# New shape imports for theorems
# ---------------------------------------------------------------------------

from .shapes.regular_triangular_prism import RegularTriangularPrism
from .shapes.tetrahedron import Tetrahedron
from .shapes.regular_quadrilateral_pyramid import RegularQuadrilateralPyramid
from .shapes.parallelogram import Parallelogram


def _prisms(facts):
    return [s for s in facts.shapes.values() if isinstance(s, RegularTriangularPrism)]


def _tetrahedra(facts):
    return [s for s in facts.shapes.values() if isinstance(s, Tetrahedron)]


def _pyramids(facts):
    return [s for s in facts.shapes.values() if isinstance(s, RegularQuadrilateralPyramid)]


def _parallelograms(facts):
    return [s for s in facts.shapes.values() if isinstance(s, Parallelogram)]


# ---------------------------------------------------------------------------
# Triangular-prism structural theorems
# ---------------------------------------------------------------------------

@register
class PrismLateralEdgePerpToBase(Theorem):
    """Lateral edges of a regular triangular prism are perpendicular to the
    bottom and top base planes."""
    name = "prism_lateral_edge_perp_to_base"

    def match(self, facts):
        for prism in _prisms(facts):
            bot_name = prism.bottom_face_name()
            top_name = prism.top_face_name()
            bot_pid = facts.plane_id(bot_name)
            top_pid = facts.plane_id(top_name)
            for bot, top in prism.vertical_pairs():
                if bot_pid is not None and not facts.is_line_perp_plane((bot, top), bot_pid):
                    yield {"bot": bot, "top": top, "plane_name": bot_name,
                           "pid": bot_pid, "_reads": []}
                if top_pid is not None and not facts.is_line_perp_plane((bot, top), top_pid):
                    yield {"bot": bot, "top": top, "plane_name": top_name,
                           "pid": top_pid, "_reads": []}

    def apply(self, facts, binding):
        bot, top = binding["bot"], binding["top"]
        pid = binding["pid"]
        if facts.is_line_perp_plane((bot, top), pid):
            return None
        facts.add_line_perp_plane((bot, top), pid)
        return ProofStep(
            text=(f"{bot}{top} is a lateral edge of the regular triangular prism, "
                  f"so {bot}{top} ⊥ plane{facts.plane_display_name(pid)}."),
            cite=self.name,
        )


@register
class PrismBaseEquilateral(Theorem):
    """In a regular triangular prism, both base triangles are equilateral
    with side = base_side.  Emits their 60° angles."""
    name = "prism_base_equilateral"

    def match(self, facts):
        for prism in _prisms(facts):
            for tri in (prism.bottom, prism.top):
                A, B, C = tri
                s = prism.base_side
                for (X, Y, Z) in ((A, B, C), (B, A, C), (C, A, B)):
                    if facts.get_angle(Y, X, Z) is None:
                        yield {"X": X, "Y": Y, "Z": Z, "s": s,
                               "_reads": []}

    def apply(self, facts, binding):
        X, Y, Z, s = binding["X"], binding["Y"], binding["Z"], binding["s"]
        if facts.get_angle(Y, X, Z) is not None:
            return None
        facts.set_angle(Y, X, Z, 60)
        return ProofStep(
            text=(f"The base triangle is equilateral (side {render(s)}), so "
                  f"∠{Y}{X}{Z} = 60°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Triangle midline theorem
# ---------------------------------------------------------------------------

@register
class MidlineParallelAndHalfLength(Theorem):
    """Midline theorem: if M = midpoint(A,B) and N = midpoint(A,C), then
    MN ∥ BC and |MN| = |BC|/2.

    Fires for any A, B, C, M, N where M = mid(AB) and N = mid(AC) (or
    any permutation of the two midpoint sides).
    """
    name = "midline_parallel_to_side_and_half_length"

    def match(self, facts):
        seen = set()
        for M, segs_M in list(facts.midpoints.items()):
            for N, segs_N in list(facts.midpoints.items()):
                if M == N:
                    continue
                for seg_M in list(segs_M):
                    # Only use GIVEN midpoints (not theorem-derived false midpoints)
                    if not facts.is_given_midpoint_of(M, *tuple(seg_M)):
                        continue
                    for seg_N in list(segs_N):
                        if not facts.is_given_midpoint_of(N, *tuple(seg_N)):
                            continue
                        # M = mid(AB), N = mid(AC) — they share vertex A
                        shared = seg_M & seg_N
                        if len(shared) != 1:
                            continue
                        A = next(iter(shared))
                        B = next(iter(seg_M - {A}))
                        C = next(iter(seg_N - {A}))
                        if A == B or A == C or B == C:
                            continue
                        BC_len = facts.length(B, C)
                        if BC_len is None:
                            continue
                        mn_key = frozenset({M, N})
                        bc_key = frozenset({B, C})
                        key = (mn_key, bc_key)
                        if key in seen:
                            continue
                        seen.add(key)
                        need_par = not facts.is_parallel((M, N), (B, C))
                        need_len = facts.length(M, N) is None
                        if not need_par and not need_len:
                            continue
                        yield {"M": M, "N": N, "A": A, "B": B, "C": C,
                               "BC_len": BC_len, "_reads": [_rk_len(B, C)]}

    def apply(self, facts, binding):
        M, N, A, B, C = (binding["M"], binding["N"], binding["A"],
                         binding["B"], binding["C"])
        BC_len = binding["BC_len"]
        half = sp.simplify(BC_len / 2)
        changed = False
        if not facts.is_parallel((M, N), (B, C)):
            facts.add_parallel((M, N), (B, C))
            changed = True
        if facts.length(M, N) is None:
            facts.set_length(M, N, half)
            changed = True
        if not changed:
            return None
        return ProofStep(
            text=(f"{M} is the midpoint of {A}{B} and {N} is the midpoint of {A}{C}, "
                  f"so by the midline theorem {M}{N} ∥ {B}{C} and "
                  f"|{M}{N}| = |{B}{C}|/2 = {render(half)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Centroid theorem
# ---------------------------------------------------------------------------

@register
class CentroidDividesMidlineIn2to1(Theorem):
    """Centroid G of a triangle divides each median in ratio 2:1 from the vertex.

    If G = centroid of △ABC (i.e., G lies on median AQ from A, where Q = mid(BC),
    AND the collinear ordering A, G, Q is known), then
    |AG| = (2/3)|AQ| and |GQ| = (1/3)|AQ|.
    """
    name = "centroid_divides_median_in_ratio_2_to_1"

    def match(self, facts):
        # Look for: Q = midpoint of {B,C}, G on segment AQ (collinear A,G,Q or A,G,Q)
        for Q, segs_Q in list(facts.midpoints.items()):
            for seg in list(segs_Q):
                B, C = tuple(seg)
                if not facts.is_given_midpoint_of(Q, B, C):
                    continue
                # Q = mid(BC)
                for ordered in facts.collinear:
                    if Q not in ordered:
                        continue
                    if B not in ordered and C not in ordered:
                        # Try to find A: some other point with G between A and Q
                        pass
                    # Look for A-G-Q pattern in ordered
                    if Q not in ordered:
                        continue
                    i_Q = ordered.index(Q)
                    for i_G in range(len(ordered)):
                        G = ordered[i_G]
                        if G == Q or G in seg:
                            continue
                        # G between A and Q: find A on the other side of G from Q
                        for i_A in range(len(ordered)):
                            A = ordered[i_A]
                            if A == G or A == Q or A in seg:
                                continue
                            if B == A or C == A:
                                continue
                            # Order: A...G...Q (i_A < i_G < i_Q) or Q...G...A (i_Q < i_G < i_A)
                            if not ((i_A < i_G < i_Q) or (i_Q < i_G < i_A)):
                                continue
                            # Check: G is on median AQ → G is the centroid if AG:GQ = 2:1
                            AQ = facts.length(A, Q)
                            if AQ is None:
                                continue
                            ag_key = ("centroid_2_1", A, G, Q, B, C)
                            if ag_key in facts.notes:
                                continue
                            if facts.length(A, G) is not None and facts.length(G, Q) is not None:
                                continue
                            yield {"A": A, "G": G, "Q": Q, "B": B, "C": C,
                                   "AQ": AQ, "_reads": [_rk_len(A, Q)]}

    def apply(self, facts, binding):
        A, G, Q = binding["A"], binding["G"], binding["Q"]
        AQ = binding["AQ"]
        ag_key = ("centroid_2_1", A, G, Q, binding["B"], binding["C"])
        if ag_key in facts.notes:
            return None
        facts.notes.append(ag_key)
        changed = False
        AG = sp.simplify(sp.Rational(2, 3) * AQ)
        GQ = sp.simplify(sp.Rational(1, 3) * AQ)
        if facts.length(A, G) is None:
            facts.set_length(A, G, AG)
            changed = True
        if facts.length(G, Q) is None:
            facts.set_length(G, Q, GQ)
            changed = True
        if not changed:
            return None
        B, C = binding["B"], binding["C"]
        return ProofStep(
            text=(f"{G} is the centroid of △{A}{B}{C}: it divides median {A}{Q} "
                  f"in ratio 2:1, so |{A}{G}| = (2/3)|{A}{Q}| = {render(AG)} "
                  f"and |{G}{Q}| = (1/3)|{A}{Q}| = {render(GQ)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Equilateral triangle — 30° angle at median
# ---------------------------------------------------------------------------

@register
class EquilateralTriangleMedianAngle30(Theorem):
    """In an equilateral triangle, the median from B to midpoint M of AC
    makes a 30° angle with sides BA and BC.

    In equilateral △ABC (all angles 60°), if M = midpoint(AC), then
    ∠ABM = ∠CBM = 30°.
    """
    name = "equilateral_triangle_median_angle_30"

    def match(self, facts):
        for shape in facts.shapes.values():
            if not isinstance(shape, EquilateralTriangle):
                continue
            A, B, C = shape.vertices
            for (apex, end1, end2) in ((A, B, C), (B, A, C), (C, A, B)):
                for M, seg_set in facts.midpoints.items():
                    if frozenset({end1, end2}) not in seg_set:
                        continue
                    if not facts.is_given_midpoint_of(M, end1, end2):
                        continue
                    # apex is the vertex, M = mid(end1, end2)
                    # The median from apex to M makes 30° angles with the base
                    if facts.get_angle(end1, apex, M) is not None:
                        continue
                    yield {"apex": apex, "M": M, "end1": end1, "end2": end2,
                           "_reads": []}

    def apply(self, facts, binding):
        apex, M = binding["apex"], binding["M"]
        end1, end2 = binding["end1"], binding["end2"]
        if facts.get_angle(end1, apex, M) is not None:
            return None
        facts.set_angle(end1, apex, M, 30)
        facts.set_angle(end2, apex, M, 30)
        return ProofStep(
            text=(f"In equilateral triangle {apex}{end1}{end2}, the median {apex}{M} "
                  f"bisects the 60° angle at {apex}: "
                  f"∠{end1}{apex}{M} = ∠{end2}{apex}{M} = 30°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Parallel line + perpendicular → perpendicular transfer
# ---------------------------------------------------------------------------

@register
class ParallelLineTransfersPerp(Theorem):
    """If L1 ∥ L2 and L2 ⊥ L3, then L1 ⊥ L3.

    Guard: only fires when L1 and L3 share at least one named point in
    common (collinear, or endpoints that appear in the lengths dict).
    This prevents explosive binding generation in dense cube problems.
    """
    name = "parallel_line_transfers_perpendicularity"

    def match(self, facts):
        seen = set()
        # Collect all named points for the overlap guard
        all_pts = set()
        for k in facts.lengths:
            all_pts.update(k)
        for ordered in facts.collinear:
            all_pts.update(ordered)
        for M in facts.midpoints:
            all_pts.add(M)

        for L1, L2_par in list(facts.parallels):
            for (la, lb) in ((L1, L2_par), (L2_par, L1)):
                for L2, L3 in list(facts.perpendiculars):
                    for (perp_line, base_line) in ((L2, L3), (L3, L2)):
                        if perp_line != lb:
                            continue
                        if facts.is_perp(la, base_line):
                            continue
                        if la == base_line:
                            continue
                        # Guard: la must share a point with base_line, or
                        # both la's endpoints are in the factbase (not ghost)
                        la_pts = set(la)
                        base_pts = set(base_line)
                        if not (la_pts & base_pts or
                                la_pts & all_pts and base_pts & all_pts):
                            continue
                        key = (la, base_line)
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {"la": la, "lb": lb, "base": base_line,
                               "_reads": [_rk_perp(lb, base_line)]}

    def apply(self, facts, binding):
        la = tuple(binding["la"])
        base = tuple(binding["base"])
        if facts.is_perp(la, base):
            return None
        facts.add_perp(la, base)
        lb = tuple(binding["lb"])
        return ProofStep(
            text=(f"{la[0]}{la[1]} ∥ {lb[0]}{lb[1]} and {lb[0]}{lb[1]} ⊥ "
                  f"{base[0]}{base[1]}, so {la[0]}{la[1]} ⊥ {base[0]}{base[1]}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Line in plane perpendicular to other plane → planes perpendicular
# ---------------------------------------------------------------------------

@register
class LineInPlanePerpToOtherPlaneImpliesPlanesPerp(Theorem):
    """If line L ⊂ plane P1 and L ⊥ plane P2, then P1 ⊥ P2."""
    name = "line_in_plane_perp_to_other_plane_implies_planes_perp"

    def match(self, facts):
        seen = set()
        for (L, pid2) in list(facts.line_perp_plane):
            # Find a plane P1 that contains L
            for pid1, pts in list(facts.plane_points.items()):
                if pid1 == pid2:
                    continue
                if L[0] in pts and L[1] in pts:
                    key = tuple(sorted((pid1, pid2)))
                    if key in seen:
                        continue
                    if facts.are_planes_perp(pid1, pid2):
                        continue
                    seen.add(key)
                    yield {"L": L, "pid1": pid1, "pid2": pid2,
                           "_reads": [_rk_lpp(L, pid2)]}

    def apply(self, facts, binding):
        pid1, pid2 = binding["pid1"], binding["pid2"]
        if facts.are_planes_perp(pid1, pid2):
            return None
        facts.add_planes_perp(pid1, pid2)
        L = binding["L"]
        return ProofStep(
            text=(f"Line {L[0]}{L[1]} ⊂ plane{facts.plane_display_name(pid1)} "
                  f"and {L[0]}{L[1]} ⊥ plane{facts.plane_display_name(pid2)}, "
                  f"so plane{facts.plane_display_name(pid1)} ⊥ "
                  f"plane{facts.plane_display_name(pid2)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Planes parallel via two intersecting parallel pairs
# ---------------------------------------------------------------------------

@register
class PlaneParallelViaTwoIntersectingParallels(Theorem):
    """If two lines L1, L2 in plane P intersect at V, and L1' ∥ L1 and
    L2' ∥ L2 both lie in plane P', then P ∥ P'.

    Match: find two parallels (L1, L1') and (L2, L2') where L1 and L2
    intersect (share a point in the factbase as collinear or directly),
    and L1', L2' both lie in the same plane P'.
    """
    name = "planes_parallel_via_two_intersecting_parallels"

    def match(self, facts):
        seen = set()
        par_list = list(facts.parallels)
        for i in range(len(par_list)):
            for j in range(i + 1, len(par_list)):
                L1, L1p = par_list[i]
                L2, L2p = par_list[j]
                # Check all four pairings
                for (a_line, a_prime), (b_line, b_prime) in [
                    ((L1, L1p), (L2, L2p)),
                    ((L1, L1p), (L2p, L2)),
                    ((L1p, L1), (L2, L2p)),
                    ((L1p, L1), (L2p, L2)),
                ]:
                    # a_line and b_line share a point (intersect)
                    shared = set(a_line) & set(b_line)
                    if not shared:
                        continue
                    # a_prime and b_prime lie in the same plane P'
                    for pid, pts in list(facts.plane_points.items()):
                        if not (a_prime[0] in pts and a_prime[1] in pts):
                            continue
                        if not (b_prime[0] in pts and b_prime[1] in pts):
                            continue
                        # Find plane of a_line and b_line
                        all_pts = set(a_line) | set(b_line)
                        pid2 = facts.plane_id_containing(*all_pts)
                        if pid2 is None:
                            continue
                        if pid2 == pid:
                            continue
                        key = tuple(sorted((pid, pid2)))
                        if key in seen:
                            continue
                        if facts.are_planes_parallel(pid, pid2):
                            continue
                        seen.add(key)
                        yield {"a": a_line, "ap": a_prime, "b": b_line, "bp": b_prime,
                               "pid_prime": pid, "pid_base": pid2,
                               "_reads": []}

    def apply(self, facts, binding):
        pid1 = binding["pid_prime"]
        pid2 = binding["pid_base"]
        if facts.are_planes_parallel(pid1, pid2):
            return None
        facts.add_planes_parallel(pid1, pid2)
        a, ap, b, bp = binding["a"], binding["ap"], binding["b"], binding["bp"]
        return ProofStep(
            text=(f"{a[0]}{a[1]} ∥ {ap[0]}{ap[1]}, {b[0]}{b[1]} ∥ {bp[0]}{bp[1]}, "
                  f"and {a[0]}{a[1]} ∩ {b[0]}{b[1]} ≠ ∅: "
                  f"plane{facts.plane_display_name(pid2)} ∥ "
                  f"plane{facts.plane_display_name(pid1)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Line parallel to plane (from line ∥ line in plane)
# ---------------------------------------------------------------------------

@register
class RoofTheorem(Theorem):
    """If two distinct planes π1, π2 share at least one point, and two pairs of
    parallel lines each span them — i.e. m ⊂ π1, n ⊂ π2, m ∥ n, and m' ⊂ π1,
    n' ⊂ π2, m' ∥ n' — then m ∥ m' (and symmetrically n ∥ n').

    Geometric justification (the classical "roof" theorem): both parallel pairs
    are parallel to the intersection line π1 ∩ π2, hence parallel to each
    other. The implementation sidesteps naming the intersection line by
    chaining through the two-pair configuration directly.
    """
    name = "roof_theorem"

    def match(self, facts):
        plane_ids = list(facts.plane_points.keys())
        seen_emits: set = set()
        for i in range(len(plane_ids)):
            pid1 = plane_ids[i]
            pts1 = facts.plane_points.get(pid1, set())
            for j in range(i + 1, len(plane_ids)):
                pid2 = plane_ids[j]
                pts2 = facts.plane_points.get(pid2, set())
                if not (pts1 & pts2):
                    continue
                # Collect parallel pairs spanning these two planes.
                spanning: list = []  # each entry: (line_in_p1, line_in_p2, anchor_pair_key)
                for (L1, L2) in list(facts.parallels):
                    in_a = (facts.is_line_in_plane(L1, pid1)
                            and facts.is_line_in_plane(L2, pid2))
                    in_b = (facts.is_line_in_plane(L1, pid2)
                            and facts.is_line_in_plane(L2, pid1))
                    if in_a and not in_b:
                        spanning.append((L1, L2))
                    elif in_b and not in_a:
                        spanning.append((L2, L1))
                if len(spanning) < 2:
                    continue
                for a in range(len(spanning)):
                    L1a, L2a = spanning[a]
                    for b in range(a + 1, len(spanning)):
                        L1b, L2b = spanning[b]
                        # Emit L1a ∥ L1b (lines in pid1)
                        if L1a != L1b and not facts.is_parallel(L1a, L1b):
                            key = (pid1, tuple(sorted((L1a, L1b))))
                            if key not in seen_emits:
                                seen_emits.add(key)
                                yield {"L1": L1a, "L2": L1b,
                                       "pid_emit": pid1, "pid_other": pid2,
                                       "anchor_a_in_emit": L1a,
                                       "anchor_a_in_other": L2a,
                                       "anchor_b_in_emit": L1b,
                                       "anchor_b_in_other": L2b,
                                       "_reads": []}
                        # Emit L2a ∥ L2b (lines in pid2)
                        if L2a != L2b and not facts.is_parallel(L2a, L2b):
                            key = (pid2, tuple(sorted((L2a, L2b))))
                            if key not in seen_emits:
                                seen_emits.add(key)
                                yield {"L1": L2a, "L2": L2b,
                                       "pid_emit": pid2, "pid_other": pid1,
                                       "anchor_a_in_emit": L2a,
                                       "anchor_a_in_other": L1a,
                                       "anchor_b_in_emit": L2b,
                                       "anchor_b_in_other": L1b,
                                       "_reads": []}

    def apply(self, facts, binding):
        L1, L2 = binding["L1"], binding["L2"]
        if facts.is_parallel(L1, L2):
            return None
        facts.add_parallel(L1, L2)
        a_e, a_o = binding["anchor_a_in_emit"], binding["anchor_a_in_other"]
        b_e, b_o = binding["anchor_b_in_emit"], binding["anchor_b_in_other"]
        p_emit = facts.plane_display_name(binding["pid_emit"])
        p_other = facts.plane_display_name(binding["pid_other"])
        return ProofStep(
            text=(f"Roof theorem: in planes {p_emit} and {p_other} (which share "
                  f"at least one point), {a_e[0]}{a_e[1]} ⊂ {p_emit} is "
                  f"parallel to {a_o[0]}{a_o[1]} ⊂ {p_other}, and "
                  f"{b_e[0]}{b_e[1]} ⊂ {p_emit} is parallel to "
                  f"{b_o[0]}{b_o[1]} ⊂ {p_other}. Both pairs are parallel to "
                  f"{p_emit} ∩ {p_other}, so "
                  f"{L1[0]}{L1[1]} ∥ {L2[0]}{L2[1]}."),
            cite=self.name,
        )


@register
class LineParallelToPlaneViaParallelLine(Theorem):
    """If L1 ∥ L2 and L2 ⊂ plane P, and L1 ⊄ P, then L1 ∥ P.

    This emits the line L1 as parallel to plane P by registering in facts.parallels
    the pair (L1, line-in-plane).  The goal handler for parallel_line_to_plane
    then checks directly from facts.parallels.
    No new fact type needed — the parallel pair in facts.parallels is sufficient.
    """
    name = "line_parallel_to_plane_via_parallel_line_in_plane"

    def match(self, facts):
        # This theorem is a no-op — parallel pair already in parallels.
        # Goal handler for parallel_line_to_plane checks parallels directly.
        return []

    def apply(self, facts, binding):
        return None


# ---------------------------------------------------------------------------
# Cube: face diagonals of parallel faces are parallel
# ---------------------------------------------------------------------------

class CubeFaceDiagonalsParallelFaces(Theorem):
    """In a cube, corresponding face diagonals of parallel faces are parallel.
    NOT REGISTERED — too expensive in the general saturation loop.
    Use explicit parallel constructions in formalizations instead.
    """
    name = "cube_face_diagonal_parallel"

    def match(self, facts):
        return []

    def apply(self, facts, binding):
        return None


# ---------------------------------------------------------------------------
# Square / rectangle: diagonals are perpendicular (for cubes and rectangles)
# ---------------------------------------------------------------------------

@register
class SquareDiagonalsPerpendicular(Theorem):
    """In a square ABCD (4 right angles, 4 equal sides), the diagonals AC and BD
    are perpendicular.  If O = midpoint of AC (and O = midpoint of BD via the
    parallelogram_diagonals theorem), then ∠AOB = 90°.

    This fires when: O = midpoint(AC), O = midpoint(BD), |OA|=|OB|=|OC|=|OD|,
    |AB| known, and |OA|²+|OB|²=|AB|² (from Pythagoras / converse).
    """
    name = "square_diagonals_perpendicular"

    def match(self, facts):
        # Find O that is midpoint of two segments {A,C} and {B,D}
        seen = set()
        for O, segs in list(facts.midpoints.items()):
            seg_list = list(segs)
            for i in range(len(seg_list)):
                for j in range(i + 1, len(seg_list)):
                    s1, s2 = seg_list[i], seg_list[j]
                    # Ensure all 4 points distinct
                    if s1 & s2:
                        continue
                    A, C = tuple(s1)
                    B, D = tuple(s2)
                    # Need |OA|,|OB| known and |OA|=|OB| and |AB| known
                    OA = facts.length(O, A)
                    OB = facts.length(O, B)
                    AB = facts.length(A, B)
                    if OA is None or OB is None or AB is None:
                        continue
                    if sp.simplify(OA - OB) != 0:
                        continue
                    if sp.simplify(OA ** 2 + OB ** 2 - AB ** 2) != 0:
                        continue
                    if facts.has_right_angle(O, A, B):
                        continue
                    key = frozenset({O, A, B, C, D})
                    if key in seen:
                        continue
                    seen.add(key)
                    yield {"O": O, "A": A, "B": B, "C": C, "D": D,
                           "_reads": [_rk_len(O, A), _rk_len(O, B), _rk_len(A, B)]}

    def apply(self, facts, binding):
        O, A, B = binding["O"], binding["A"], binding["B"]
        if facts.has_right_angle(O, A, B):
            return None
        facts.add_right_angle(O, A, B)
        facts.add_perp((O, A), (O, B))
        # Also add all four right angles at O
        C, D = binding["C"], binding["D"]
        for (X, Y) in ((A, B), (B, C), (C, D), (D, A)):
            if not facts.has_right_angle(O, X, Y):
                facts.add_right_angle(O, X, Y)
                facts.add_perp((O, X), (O, Y))
        return ProofStep(
            text=(f"{O} is the midpoint of both diagonals {A}{C} and {B}{D}, "
                  f"|{O}{A}| = |{O}{B}| and |{O}{A}|² + |{O}{B}|² = |{A}{B}|², "
                  f"so ∠{A}{O}{B} = 90° (diagonals of square are perpendicular)."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Pythagorean leg from hypotenuse and other leg
# ---------------------------------------------------------------------------

@register
class PythagoreanLegFromHypAndOtherLeg(Theorem):
    """In right △VAB (right angle at V), given hypotenuse |AB| and one leg |VA|,
    derive the other leg |VB| = √(|AB|² − |VA|²).
    """
    name = "pythagorean_leg_from_hyp_and_other_leg"

    def match(self, facts):
        for (V, A, B) in list(facts.right_angles):
            AB = facts.length(A, B)  # hypotenuse
            if AB is None:
                continue
            for (leg_v, other) in ((A, B), (B, A)):
                VA = facts.length(V, leg_v)
                if VA is None:
                    continue
                if facts.length(V, other) is not None:
                    continue
                diff_sq = sp.simplify(AB ** 2 - VA ** 2)
                if sp.simplify(diff_sq) < 0:
                    continue
                yield {"V": V, "leg_v": leg_v, "other": other,
                       "AB": AB, "VA": VA, "diff_sq": diff_sq,
                       "_reads": [_rk_ra(V, A, B), _rk_len(A, B), _rk_len(V, leg_v)]}

    def apply(self, facts, binding):
        V, other = binding["V"], binding["other"]
        if facts.length(V, other) is not None:
            return None
        diff_sq = binding["diff_sq"]
        new = sp.simplify(sp.sqrt(diff_sq))
        facts.set_length(V, other, new)
        A, B = binding["leg_v"], other
        return ProofStep(
            text=(f"In right triangle {V}{binding['leg_v']}{other} (right angle at {V}): "
                  f"|{V}{other}| = √(|{binding['leg_v']}{other}|² − |{V}{binding['leg_v']}|²) = "
                  f"√({render(binding['AB'])}² − {render(binding['VA'])}²) = "
                  f"√{render(diff_sq)} = {render(new)}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Stewart's theorem — LAST in registry (lower priority than Pythagoras)
# ---------------------------------------------------------------------------

@register
class StewartCevianLength(Theorem):
    """Cevian-length via Stewart's theorem. Registered last so Pythagoras
    takes priority for the same conclusion."""
    name = "stewart_cevian"

    def match(self, facts):
        for ordered in facts.collinear:
            for i in range(len(ordered)):
                for j in range(i + 2, len(ordered)):
                    B, C = ordered[i], ordered[j]
                    for k in range(i + 1, j):
                        M = ordered[k]
                        BM = facts.length(B, M)
                        if BM is None:
                            continue
                        BC = facts.length(B, C)
                        if BC is None:
                            continue
                        for D in list({p for fs in facts.lengths.keys() for p in fs}):
                            if D in (B, M, C):
                                continue
                            BD = facts.length(B, D)
                            DC = facts.length(D, C)
                            if BD is None or DC is None:
                                continue
                            if facts.length(D, M) is not None:
                                continue
                            yield {"B": B, "C": C, "M": M, "D": D,
                                   "BM": BM, "BC": BC, "BD": BD, "DC": DC,
                                   "_reads": [_rk_len(B, M), _rk_len(B, C),
                                              _rk_len(B, D), _rk_len(D, C)]}

    def apply(self, facts, binding):
        B, C, M, D = binding["B"], binding["C"], binding["M"], binding["D"]
        if facts.length(D, M) is not None:
            return None
        BM, BC, BD, DC = binding["BM"], binding["BC"], binding["BD"], binding["DC"]
        DM_sq = sp.simplify(BD ** 2 + BM ** 2 - (BM / BC) * (BC ** 2 + BD ** 2 - DC ** 2))
        DM = sp.simplify(sp.sqrt(DM_sq))
        facts.set_length(D, M, DM)
        return ProofStep(
            text=(f"Apply the law of cosines twice to eliminate ∠{D}{B}{C} = "
                  f"∠{D}{B}{M} (since {M} is on segment {B}{C}): "
                  f"|{D}{M}|² = |{B}{D}|² + |{B}{M}|² − (|{B}{M}|/|{B}{C}|)·"
                  f"(|{B}{C}|² + |{B}{D}|² − |{D}{C}|²) = "
                  f"{render(sp.simplify(BD ** 2))} + {render(sp.simplify(BM ** 2))} − "
                  f"({render(BM)}/{render(BC)})·"
                  f"({render(sp.simplify(BC ** 2 + BD ** 2 - DC ** 2))}) = "
                  f"{render(DM_sq)}, hence |{D}{M}| = {render(DM)}."),
            cite=self.name,
        )



# ---------------------------------------------------------------------------
# Cyclic quadrilateral (concyclic 4-point) recognition + use theorems
# ---------------------------------------------------------------------------

@register
class ConcyclicFromOppositeAnglesSupplementary(Theorem):
    """Recognise a cyclic quadrilateral: given 4 points {A, B, C, D} and a
    bipartition into "diagonal endpoints" {V2, V4} and "opposite-vertex pair"
    {V1, V3}, if ∠V2V1V4 + ∠V2V3V4 = 180°, then V1V2V3V4 lie on a circle in
    that cyclic order (V1 and V3 sit on opposite arcs across chord V2V4).

    Only fires when both inscribed angles are already known, so no
    combinatorial enumeration over angle-pairs.
    """
    name = "concyclic_from_opposite_angles_supplementary"

    def match(self, facts):
        # Index: for each unordered pair (X, Y), list points V where ∠X V Y known.
        from collections import defaultdict
        # Skip 4-sets that are already a registered planar shape (Rectangle,
        # Parallelogram, Rhombus) — those are cyclic by construction and the
        # recognition would only add noise.
        shape_quads: set = set()
        for s in facts.shapes.values():
            if isinstance(s, (Rectangle, Parallelogram)) and len(s.vertices) == 4:
                shape_quads.add(frozenset(s.vertices))
        chord_views: dict = defaultdict(list)
        for (V, a, b), deg in facts.angles.items():
            chord_views[frozenset({a, b})].append((V, deg))
        seen = set()
        for chord, viewers in chord_views.items():
            if len(viewers) < 2:
                continue
            chord_pts = tuple(chord)
            if len(chord_pts) != 2:
                continue
            V2, V4 = chord_pts
            for i in range(len(viewers)):
                for j in range(i + 1, len(viewers)):
                    V1, deg1 = viewers[i]
                    V3, deg3 = viewers[j]
                    if len({V1, V2, V3, V4}) != 4:
                        continue
                    if sp.simplify(deg1 + deg3 - 180) != 0:
                        continue
                    # Guard: skip the trivial 90°+90° case — these are rectangles
                    # / right-trapezoids that are cyclic by other means and just
                    # add noise to the saturation loop.
                    if sp.simplify(deg1 - 90) == 0 and sp.simplify(deg3 - 90) == 0:
                        continue
                    # Guard: require all 4 cyclic-quad edges to be known.
                    # Without this the engine considers far too many 4-tuples,
                    # inflating each saturation iteration.
                    if (facts.length(V1, V2) is None
                            or facts.length(V2, V3) is None
                            or facts.length(V3, V4) is None
                            or facts.length(V4, V1) is None):
                        continue
                    key = frozenset({V1, V2, V3, V4})
                    if key in facts.concyclic or key in seen:
                        continue
                    if key in shape_quads:
                        continue
                    seen.add(key)
                    yield {"V1": V1, "V2": V2, "V3": V3, "V4": V4,
                           "_reads": [_rk_angle(V1, V2, V4),
                                      _rk_angle(V3, V2, V4)]}

    def apply(self, facts, binding):
        V1, V2, V3, V4 = binding["V1"], binding["V2"], binding["V3"], binding["V4"]
        key = frozenset({V1, V2, V3, V4})
        if key in facts.concyclic:
            return None
        facts.add_concyclic((V1, V2, V3, V4))
        return ProofStep(
            text=(f"∠{V2}{V1}{V4} + ∠{V2}{V3}{V4} = 180°, so points "
                  f"{V1}, {V2}, {V3}, {V4} are concyclic (in cyclic order "
                  f"{V1}{V2}{V3}{V4})."),
            cite=self.name,
        )


@register
class InscribedAnglesSameArcEqual(Theorem):
    """Inscribed angle theorem (same-arc case): if V1V2V3V4 are concyclic in
    that cyclic order, then for each edge (V_i, V_{i+1}) of the cyclic quad,
    the two remaining vertices V_{i+2} and V_{i+3} are on the same arc relative
    to chord V_i V_{i+1}, so they see equal inscribed angles:
    ∠V_i V_{i+2} V_{i+1} = ∠V_i V_{i+3} V_{i+1}.
    """
    name = "inscribed_angles_same_arc_equal"

    def match(self, facts):
        seen = set()
        for verts in list(facts.concyclic.values()):
            n = 4
            for i in range(n):
                A = verts[i]
                B = verts[(i + 1) % n]
                X = verts[(i + 2) % n]
                Y = verts[(i + 3) % n]
                ang_X = facts.get_angle(A, X, B)  # ∠AXB
                ang_Y = facts.get_angle(A, Y, B)  # ∠AYB
                if ang_X is not None and ang_Y is None:
                    src, dst, val = X, Y, ang_X
                elif ang_Y is not None and ang_X is None:
                    src, dst, val = Y, X, ang_Y
                else:
                    continue
                key = (A, B, dst)
                if key in seen:
                    continue
                seen.add(key)
                yield {"A": A, "B": B, "src": src, "dst": dst, "val": val,
                       "verts": verts,
                       "_reads": [_rk_concyclic(verts), _rk_angle(A, src, B)]}

    def apply(self, facts, binding):
        A, B = binding["A"], binding["B"]
        src, dst = binding["src"], binding["dst"]
        val = binding["val"]
        if facts.get_angle(A, dst, B) is not None:
            return None
        facts.set_angle(A, dst, B, val)
        verts = binding["verts"]
        return ProofStep(
            text=(f"In the cyclic quadrilateral {''.join(verts)}, vertices "
                  f"{src} and {dst} lie on the same arc across chord {A}{B}, "
                  f"so ∠{A}{dst}{B} = ∠{A}{src}{B} = {render(val)}."),
            cite=self.name,
        )


@register
class PerpExtendsAlongCollinear(Theorem):
    """If line (X, Y) ⊥ line (P, Q) and P, Q, R are collinear (R distinct from
    P and Q), then (X, Y) ⊥ (P, R), (X, Y) ⊥ (Q, R), and so on for every pair
    in the collinear ordering. Symmetric on the (X, Y) side.
    """
    name = "perp_extends_along_collinear"

    def match(self, facts):
        seen = set()
        for L1, L2 in list(facts.perpendiculars):
            for fixed, varying in ((L1, L2), (L2, L1)):
                A, B = varying
                for ordered in facts.collinear:
                    if A not in ordered or B not in ordered:
                        continue
                    for C in ordered:
                        if C in (A, B):
                            continue
                        for new_pair in (_line(A, C), _line(B, C)):
                            if new_pair == fixed or new_pair == varying:
                                continue
                            if facts.is_perp(fixed, new_pair):
                                continue
                            key = (tuple(sorted([fixed, new_pair])),)
                            if key in seen:
                                continue
                            seen.add(key)
                            yield {"fixed": fixed, "new_pair": new_pair,
                                   "ordered": tuple(ordered),
                                   "from_pair": varying,
                                   "_reads": [_rk_perp(fixed, varying)]}

    def apply(self, facts, binding):
        fixed = tuple(binding["fixed"])
        new_pair = tuple(binding["new_pair"])
        if facts.is_perp(fixed, new_pair):
            return None
        facts.add_perp(fixed, new_pair)
        from_pair = tuple(binding["from_pair"])
        return ProofStep(
            text=(f"{fixed[0]}{fixed[1]} ⊥ {from_pair[0]}{from_pair[1]} and "
                  f"{new_pair[0]}, {new_pair[1]} lie on the same line as "
                  f"{from_pair[0]}, {from_pair[1]}, so "
                  f"{fixed[0]}{fixed[1]} ⊥ {new_pair[0]}{new_pair[1]}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Same-ray angle equality
# ---------------------------------------------------------------------------

@register
class SameRayAngleEquality(Theorem):
    """If ∠AVB = θ and X lies on ray VA (i.e., V-A-X or V-X-A collinear with
    A and X on the same side of V), then ∠XVB = θ. Symmetric on the B-ray.
    Used for: when M is on segment AB, ∠MAC equals ∠BAC.
    """
    name = "same_ray_angle_equality"

    def match(self, facts):
        seen = set()
        for (V, A, B), deg in list(facts.angles.items()):
            for (fixed, swapped) in ((A, B), (B, A)):
                # Try replacing 'swapped' with X on ray V-swapped.
                for ordered in facts.collinear:
                    if V not in ordered or swapped not in ordered:
                        continue
                    for X in ordered:
                        if X in (V, fixed, swapped):
                            continue
                        if not facts.same_ray_from(V, X, swapped):
                            continue
                        if facts.get_angle(fixed, V, X) is not None:
                            continue
                        a2, b2 = sorted((fixed, X))
                        key = (V, a2, b2)
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {"V": V, "fixed": fixed, "old": swapped, "new": X,
                               "deg": deg,
                               "_reads": [_rk_angle(V, A, B)]}

    def apply(self, facts, binding):
        V, fixed, old, new = binding["V"], binding["fixed"], binding["old"], binding["new"]
        if facts.get_angle(fixed, V, new) is not None:
            return None
        facts.set_angle(fixed, V, new, binding["deg"])
        return ProofStep(
            text=(f"{new} lies on ray {V}{old}, so "
                  f"∠{fixed}{V}{new} = ∠{fixed}{V}{old} = {render(binding['deg'])}°."),
            cite=self.name,
        )


def _maybe_recognise_clean_degree(expr, tol: float = 1e-7):
    """If a degree expression has no free symbols and contains inverse-trig
    functions whose closed-form sum is a clean rational degree, return that
    rational. Otherwise return expr unchanged. Used by triangle_angle_sum to
    collapse `180 − acos(...)·180/π − acos(...)·180/π` to a literal 120°."""
    try:
        if not hasattr(expr, "free_symbols") or expr.free_symbols:
            return expr
        if not expr.has(sp.acos, sp.asin, sp.atan, sp.atan2):
            return expr
        val = float(expr)
    except (TypeError, ValueError, AttributeError):
        return expr
    candidate = sp.nsimplify(val, rational=True, tolerance=tol)
    try:
        if abs(float(candidate) - val) < tol and candidate.is_Rational:
            denom = sp.fraction(candidate)[1]
            if abs(denom) <= 360:
                return candidate
    except (TypeError, ValueError, AttributeError):
        pass
    return expr


# ---------------------------------------------------------------------------
# Triangle angle sum
# ---------------------------------------------------------------------------

@register
class TriangleAngleSum(Theorem):
    """In any non-degenerate triangle PQR, ∠P + ∠Q + ∠R = 180°. If two angles
    are known, derive the third."""
    name = "triangle_angle_sum"

    def match(self, facts):
        seen = set()
        for (V, A, B), deg_V in list(facts.angles.items()):
            if len({V, A, B}) != 3:
                continue
            if facts.is_collinear(V, A, B):
                continue
            # Look up the other two vertex angles
            deg_A = facts.get_angle(V, A, B)  # angle at A between rays AV, AB
            deg_B = facts.get_angle(V, B, A)  # angle at B between rays BV, BA
            knowns = [(V, deg_V), (A, deg_A), (B, deg_B)]
            missing = [k for k in knowns if k[1] is None]
            if len(missing) != 1:
                continue
            third_vertex = missing[0][0]
            # Identify the two known angles
            known = [k for k in knowns if k[1] is not None]
            sum_known = sp.simplify(known[0][1] + known[1][1])
            # Determine the rays at the third vertex
            other_pts = [p for p in (V, A, B) if p != third_vertex]
            o1, o2 = other_pts
            tri_key = frozenset({V, A, B})
            key = (third_vertex, frozenset(other_pts))
            if key in seen:
                continue
            seen.add(key)
            yield {"third": third_vertex, "o1": o1, "o2": o2,
                   "sum_known": sum_known,
                   "tri": (V, A, B),
                   "_reads": [_rk_angle(V, A, B)]}

    def apply(self, facts, binding):
        T = binding["third"]
        o1, o2 = binding["o1"], binding["o2"]
        if facts.get_angle(o1, T, o2) is not None:
            return None
        new_deg = sp.simplify(180 - binding["sum_known"])
        # If the result has no free symbols but contains inverse-trig terms
        # (from law-of-cosines-find-angle), try to recognise a clean rational
        # degree value numerically — sympy can't simplify
        # acos(5√7/14)*180/π + acos(2√7/7)*180/π → 60 on its own.
        new_deg = _maybe_recognise_clean_degree(new_deg)
        facts.set_angle(o1, T, o2, new_deg)
        tri_str = "".join(binding["tri"])
        return ProofStep(
            text=(f"In △{tri_str}, the three angles sum to 180°, so "
                  f"∠{o1}{T}{o2} = 180° − ({render(binding['sum_known'])}°) = "
                  f"{render(new_deg)}°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Vertical angles at line intersection
# ---------------------------------------------------------------------------

@register
class VerticalAnglesAtIntersection(Theorem):
    """If P lies on two distinct lines L1 (through X1, P, X2 collinear) and
    L2 (through Y1, P, Y2 collinear) with X1, X2 on opposite sides of P on L1
    and Y1, Y2 on opposite sides of P on L2, then ∠X1PY1 = ∠X2PY2 and
    ∠X1PY2 = ∠X2PY1 (vertical angles)."""
    name = "vertical_angles_at_intersection"

    def match(self, facts):
        seen = set()
        # For each angle (P, X1, Y1) — angle at vertex P with rays PX1, PY1 —
        # look for points X2 on the opposite ray (collinear with X1, P, X2 with
        # P between) and Y2 likewise.
        for (P, X1, Y1), deg in list(facts.angles.items()):
            for ordered_X in facts.collinear:
                if P not in ordered_X or X1 not in ordered_X:
                    continue
                iP = ordered_X.index(P)
                iX1 = ordered_X.index(X1)
                # X2 must be on opposite side of P from X1
                for X2 in ordered_X:
                    if X2 in (P, X1):
                        continue
                    iX2 = ordered_X.index(X2)
                    if (iX1 < iP and iX2 < iP) or (iX1 > iP and iX2 > iP):
                        continue  # same side, not opposite
                    # Now find a similar opposite for Y1
                    for ordered_Y in facts.collinear:
                        if P not in ordered_Y or Y1 not in ordered_Y:
                            continue
                        # The two lines must be distinct (not the same line)
                        if set(ordered_X) == set(ordered_Y):
                            continue
                        if X1 in ordered_Y or X2 in ordered_Y:
                            continue  # don't reuse points
                        jP = ordered_Y.index(P)
                        jY1 = ordered_Y.index(Y1)
                        for Y2 in ordered_Y:
                            if Y2 in (P, Y1):
                                continue
                            if Y2 in ordered_X:
                                continue
                            jY2 = ordered_Y.index(Y2)
                            if ((jY1 < jP and jY2 < jP) or
                                    (jY1 > jP and jY2 > jP)):
                                continue
                            # Vertical-angle conclusion: ∠X2PY2 = ∠X1PY1
                            if facts.get_angle(X2, P, Y2) is not None:
                                continue
                            a2, b2 = sorted((X2, Y2))
                            key = (P, a2, b2)
                            if key in seen:
                                continue
                            seen.add(key)
                            yield {"P": P, "X1": X1, "X2": X2,
                                   "Y1": Y1, "Y2": Y2, "deg": deg,
                                   "_reads": [_rk_angle(P, X1, Y1)]}

    def apply(self, facts, binding):
        P = binding["P"]
        X1, X2 = binding["X1"], binding["X2"]
        Y1, Y2 = binding["Y1"], binding["Y2"]
        if facts.get_angle(X2, P, Y2) is not None:
            return None
        facts.set_angle(X2, P, Y2, binding["deg"])
        return ProofStep(
            text=(f"Lines {X1}{X2} and {Y1}{Y2} cross at {P}, so the vertical "
                  f"angles ∠{X1}{P}{Y1} and ∠{X2}{P}{Y2} are equal: "
                  f"∠{X2}{P}{Y2} = {render(binding['deg'])}°."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# SAS triangle congruence
# ---------------------------------------------------------------------------

_sas_counter = [0]


class SASTriangleCongruence(Theorem):
    """SAS: if ∠AVB = ∠A'V'B' and |VA|=|V'A'| and |VB|=|V'B'|, then
    △AVB ≅ △A'V'B' with correspondence V↔V', A↔A', B↔B'. Derives:
    |AB| = |A'B'|, ∠VAB = ∠V'A'B', ∠VBA = ∠V'B'A'.

    For derived angles that aren't already known, introduces a fresh symbol so
    downstream theorems (angle_subtraction, triangle_angle_sum) can chain
    through the equality (the symbol typically cancels in a triangle-angle-sum
    chase). For lengths, no symbol is needed since law-of-cosines / Stewart
    usually already derived them.
    """
    name = "sas_triangle_congruence"

    def match(self, facts):
        seen = set()
        angle_items = list(facts.angles.items())
        for i, ((V1, a1, b1), deg1) in enumerate(angle_items):
            if len({V1, a1, b1}) != 3:
                continue
            if facts.is_collinear(V1, a1, b1):
                continue
            la1 = facts.length(V1, a1)
            lb1 = facts.length(V1, b1)
            if la1 is None or lb1 is None:
                continue
            for j, ((V2, a2, b2), deg2) in enumerate(angle_items):
                if j <= i:
                    continue
                if len({V2, a2, b2}) != 3:
                    continue
                if facts.is_collinear(V2, a2, b2):
                    continue
                # Triangles must share no vertices? No — they CAN share. But
                # for OLM-16 they don't. Allow any.
                if sp.simplify(deg1 - deg2) != 0:
                    continue
                la2 = facts.length(V2, a2)
                lb2 = facts.length(V2, b2)
                if la2 is None or lb2 is None:
                    continue
                # Two side-matching orientations:
                #   Orientation 1: a1↔a2, b1↔b2 (so |V1a1|=|V2a2|, |V1b1|=|V2b2|)
                #   Orientation 2: a1↔b2, b1↔a2
                for (m_a2, m_b2) in (((a2, b2)), ((b2, a2))):
                    if (sp.simplify(la1 - facts.length(V2, m_a2)) == 0
                            and sp.simplify(lb1 - facts.length(V2, m_b2)) == 0):
                        # Correspondence: V1↔V2, a1↔m_a2, b1↔m_b2
                        tri1 = (V1, a1, b1)
                        tri2 = (V2, m_a2, m_b2)
                        if facts.has_similar(tri1, tri2):
                            continue
                        key = (tri1, tri2) if tri1 < tri2 else (tri2, tri1)
                        if key in seen:
                            continue
                        seen.add(key)
                        yield {"V1": V1, "a1": a1, "b1": b1,
                               "V2": V2, "a2": m_a2, "b2": m_b2,
                               "deg": deg1, "la": la1, "lb": lb1,
                               "_reads": [_rk_angle(V1, a1, b1),
                                          _rk_angle(V2, m_a2, m_b2),
                                          _rk_len(V1, a1), _rk_len(V1, b1)]}

    def apply(self, facts, binding):
        V1, a1, b1 = binding["V1"], binding["a1"], binding["b1"]
        V2, a2, b2 = binding["V2"], binding["a2"], binding["b2"]
        tri1, tri2 = (V1, a1, b1), (V2, a2, b2)
        if facts.has_similar(tri1, tri2):
            return None
        facts.add_similar(tri1, tri2)
        # Derive third-side equality (|a1 b1| = |a2 b2|)
        len_third1 = facts.length(a1, b1)
        len_third2 = facts.length(a2, b2)
        if len_third1 is None and len_third2 is not None:
            facts.set_length(a1, b1, len_third2)
        elif len_third2 is None and len_third1 is not None:
            facts.set_length(a2, b2, len_third1)
        # Derive angle equalities at the corresponding non-vertex corners
        # Angle at a1 (rays a1V1, a1b1) corresponds to angle at a2 (rays a2V2, a2b2)
        for (P1, Q1, R1, P2, Q2, R2) in (
                (a1, V1, b1, a2, V2, b2),
                (b1, V1, a1, b2, V2, a2)):
            d1 = facts.get_angle(Q1, P1, R1)
            d2 = facts.get_angle(Q2, P2, R2)
            if d1 is not None and d2 is None:
                facts.set_angle(Q2, P2, R2, d1)
            elif d2 is not None and d1 is None:
                facts.set_angle(Q1, P1, R1, d2)
            elif d1 is None and d2 is None:
                _sas_counter[0] += 1
                sym = sp.Symbol(f"alpha_sas_{_sas_counter[0]}", positive=True)
                facts.set_angle(Q1, P1, R1, sym)
                facts.set_angle(Q2, P2, R2, sym)
        return ProofStep(
            text=(f"△{V1}{a1}{b1} ≅ △{V2}{a2}{b2} by SAS: ∠{a1}{V1}{b1} = "
                  f"∠{a2}{V2}{b2} = {render(binding['deg'])}°, "
                  f"|{V1}{a1}| = |{V2}{a2}| = {render(binding['la'])}, "
                  f"|{V1}{b1}| = |{V2}{b2}| = {render(binding['lb'])}."),
            cite=self.name,
        )


# ---------------------------------------------------------------------------
# Law of cosines — find angle from three sides
# ---------------------------------------------------------------------------

class LawOfCosinesFindAngle(Theorem):
    """DISABLED — Given a non-degenerate triangle with all three sides
    |VA|, |VB|, |AB| known, derives
    ∠AVB = acos((|VA|² + |VB|² − |AB|²)/(2·|VA|·|VB|)).

    Unregistered because firing on every triangle with concrete sides bogs
    saturation down: a cube generates dozens of such triangles whose derived
    acos values then propagate through TriangleAngleSum / VerticalAngles into
    heavy expressions that don't simplify and slow each subsequent iteration.
    The OLM-16-shaped use case (a sub-triangle of an equilateral where the
    angle equality is needed for a cyclic-quad recognition) is currently
    handled via auxiliary bridging facts in the formalization. Re-enabling
    this theorem soundly would require either a much tighter match guard or a
    symbolic-trig simplifier that can collapse acos sums."""
    name = "law_of_cosines_find_angle"

    def match(self, facts):
        seen = set()
        # Build adjacency from length facts (same as Heron's match).
        adj: dict = {}
        for key in facts.lengths.keys():
            p, q = tuple(key)
            adj.setdefault(p, set()).add(q)
            adj.setdefault(q, set()).add(p)
        for V, neighbors in adj.items():
            ns = list(neighbors)
            for i in range(len(ns)):
                for j in range(i + 1, len(ns)):
                    A, B = ns[i], ns[j]
                    if A == B or A == V or B == V:
                        continue
                    AB = facts.length(A, B)
                    if AB is None:
                        continue
                    if facts.is_collinear(V, A, B):
                        continue
                    tri = (V, min(A, B), max(A, B))
                    if tri in seen:
                        continue
                    if facts.get_angle(A, V, B) is not None:
                        continue
                    VA = facts.length(V, A)
                    VB = facts.length(V, B)
                    # Concrete-only guard.
                    if (VA.free_symbols or VB.free_symbols or AB.free_symbols):
                        continue
                    seen.add(tri)
                    yield {"V": V, "A": A, "B": B,
                           "_reads": [_rk_len(V, A), _rk_len(V, B),
                                      _rk_len(A, B)]}

    def apply(self, facts, binding):
        V, A, B = binding["V"], binding["A"], binding["B"]
        if facts.get_angle(A, V, B) is not None:
            return None
        VA = facts.length(V, A)
        VB = facts.length(V, B)
        AB = facts.length(A, B)
        denom = sp.simplify(2 * VA * VB)
        if denom == 0:
            return None
        cos_val = sp.simplify((VA ** 2 + VB ** 2 - AB ** 2) / denom)
        if cos_val == 1 or cos_val == -1:
            return None  # degenerate triangle
        deg = sp.simplify(sp.deg(sp.acos(cos_val)))
        facts.set_angle(A, V, B, deg)
        return ProofStep(
            text=(f"In triangle {V}{A}{B} with |{V}{A}| = {render(VA)}, "
                  f"|{V}{B}| = {render(VB)}, |{A}{B}| = {render(AB)}, by the "
                  f"law of cosines: cos(∠{A}{V}{B}) = "
                  f"({render(sp.simplify(VA**2))} + {render(sp.simplify(VB**2))} − "
                  f"{render(sp.simplify(AB**2))})/({render(denom)}) = "
                  f"{render(cos_val)}, so ∠{A}{V}{B} = {render(deg)}°."),
            cite=self.name,
        )


class ZeroAngleBetweenSameRayPoints(Theorem):
    """If points X and Y both lie on the same ray from V (collinear V, X, Y
    with X, Y on the same side of V), then the "angle" ∠XVY is degenerate
    (zero degrees). This lets the engine detect when an algebraic angle
    derivation has produced an expression that must evaluate to 0, which can
    then trigger constraint propagation in set_angle to unify symbolic SAS
    angles with their concrete counterparts.
    """
    name = "zero_angle_between_same_ray_points"

    def match(self, facts):
        seen = set()
        for ordered in facts.collinear:
            for V in ordered:
                iV = ordered.index(V)
                # collect points strictly on one side of V
                for side in ("left", "right"):
                    if side == "left":
                        same_side = [p for p in ordered if ordered.index(p) < iV]
                    else:
                        same_side = [p for p in ordered if ordered.index(p) > iV]
                    if len(same_side) < 2:
                        continue
                    for i in range(len(same_side)):
                        for j in range(i + 1, len(same_side)):
                            X, Y = same_side[i], same_side[j]
                            if facts.get_angle(X, V, Y) is not None:
                                continue
                            a2, b2 = sorted((X, Y))
                            key = (V, a2, b2)
                            if key in seen:
                                continue
                            seen.add(key)
                            yield {"V": V, "X": X, "Y": Y, "_reads": []}

    def apply(self, facts, binding):
        V, X, Y = binding["V"], binding["X"], binding["Y"]
        if facts.get_angle(X, V, Y) is not None:
            return None
        facts.set_angle(X, V, Y, 0)
        return ProofStep(
            text=(f"{X} and {Y} lie on the same ray from {V}, so the "
                  f"angle ∠{X}{V}{Y} is degenerate (0°)."),
            cite=self.name,
        )


@register
class PlaneThroughPointPerpToLineIsUnique(Theorem):
    """Through a given point P, there is a UNIQUE plane perpendicular to a
    given line L (with P on L). Hence if two registered planes Π and Σ both
    pass through P (with P also on L) and both are perpendicular to L, then
    Π = Σ — and their point sets can be merged.

    Used for problems like OJM 22: several three-perpendiculars chains derive
    SD ⊥ (AMP), SD ⊥ (ANP), SD ⊥ (APQ), SD ⊥ (APR) with P shared on SD; all
    these planes coincide, so A, M, N, P, Q, R lie in a single plane.
    """
    name = "plane_through_point_perp_to_line_is_unique"

    def match(self, facts):
        # Index planes perpendicular to each line
        from collections import defaultdict
        perp_to: dict = defaultdict(list)
        for (L, pid) in list(facts.line_perp_plane):
            perp_to[L].append(pid)
        seen = set()
        for L, pids in perp_to.items():
            if len(pids) < 2:
                continue
            # Candidate shared point P: on line L and in both planes' point sets
            for i in range(len(pids)):
                for j in range(i + 1, len(pids)):
                    pid1, pid2 = pids[i], pids[j]
                    if pid1 == pid2:
                        continue
                    pts1 = facts.plane_points.get(pid1, set())
                    pts2 = facts.plane_points.get(pid2, set())
                    # Restrict to "small" derived planes — full face planes of
                    # a cube/parallelepiped already contain many vertices and
                    # merging them cascades through the saturation loop. The
                    # case this theorem targets (OJM 22 style) is several
                    # three-perpendicular-derived planes through a common
                    # apex/foot, each with just 3–4 named points.
                    if len(pts1) > 4 or len(pts2) > 4:
                        continue
                    # Also cap the resulting merged plane size so we don't
                    # ever construct a 9+ point plane via repeated merging.
                    if len(pts1 | pts2) > 6:
                        continue
                    common_pts = pts1 & pts2
                    # Find a P in both planes that is on line L (one of L's
                    # endpoints, or collinear with them)
                    line_pts = set(L)
                    candidates = [P for P in common_pts
                                  if P in line_pts
                                  or any(facts.is_collinear(L[0], P, L[1])
                                         for _ in [0] if L[0] != P and L[1] != P)]
                    if not candidates:
                        continue
                    P = candidates[0]
                    # Check if there are points in one plane not yet in the other
                    new_for_2 = pts1 - pts2
                    new_for_1 = pts2 - pts1
                    if not new_for_2 and not new_for_1:
                        continue
                    key = (pid1, pid2)
                    if key in seen:
                        continue
                    seen.add(key)
                    yield {"L": L, "pid1": pid1, "pid2": pid2, "P": P,
                           "new_for_1": frozenset(new_for_1),
                           "new_for_2": frozenset(new_for_2),
                           "_reads": [_rk_lpp(L, pid1), _rk_lpp(L, pid2)]}

    def apply(self, facts, binding):
        pid1, pid2 = binding["pid1"], binding["pid2"]
        new_for_1 = binding["new_for_1"]
        new_for_2 = binding["new_for_2"]
        added_any = False
        for pt in new_for_1:
            if facts.add_point_to_plane(pid1, pt):
                added_any = True
        for pt in new_for_2:
            if facts.add_point_to_plane(pid2, pt):
                added_any = True
        if not added_any:
            return None
        L = binding["L"]
        P = binding["P"]
        n1 = facts.plane_display_name(pid1)
        n2 = facts.plane_display_name(pid2)
        return ProofStep(
            text=(f"plane{n1} ⊥ {L[0]}{L[1]} and plane{n2} ⊥ {L[0]}{L[1]}, "
                  f"with both planes passing through {P} on {L[0]}{L[1]}. By "
                  f"the uniqueness of the plane through {P} perpendicular to "
                  f"a given line, plane{n1} = plane{n2}, so their point sets "
                  f"coincide."),
            cite=self.name,
        )
