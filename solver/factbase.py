"""Shared fact base for a single proof run."""

from __future__ import annotations

from typing import Iterable, Optional

import sympy as sp


def _seg(p, q):
    return frozenset({p, q})


def _line(p, q):
    return tuple(sorted((p, q)))


class FactBase:
    def __init__(self) -> None:
        self.points: set[str] = set()
        self.lengths: dict = {}
        self.length_relations: list[tuple[str, sp.Expr, sp.Expr]] = []
        self.length_symbol_bindings: dict[sp.Symbol, sp.Expr] = {}
        self.angles: dict = {}
        self.right_angles: set = set()
        self.perpendiculars: set = set()
        self.parallels: set = set()
        self.collinear: list = []
        # Point-sets per line: two stored collinear tuples that share ≥2 points
        # describe the same line, and their point sets merge here. Used by
        # is_collinear() to recognise collinearity that spans multiple tuples.
        self.collinear_lines: list[set] = []
        self._next_plane_id: int = 0
        self.plane_points: dict[int, set] = {}
        self.plane_names: dict[str, int] = {}
        self.line_perp_plane: set = set()
        self.line_parallel_plane: set = set()
        self.line_in_plane: set = set()
        self.midpoints: dict = {}
        self.centroids: set[tuple[str, frozenset]] = set()
        self.similar_triangles: list = []
        self.shapes: dict = {}
        self.notes: list[str] = []
        # Distance facts
        self.distances_point_to_plane: dict = {}  # (point, pid) -> expr
        self.distances_point_to_line: dict = {}   # (point, sorted_line) -> expr
        # Triangle areas: frozenset({A,B,C}) -> expr
        self.areas: dict = {}
        # Sine facts: ("sine", V, frozenset({A,B})) -> expr  (sin(∠AVB))
        self.sine_facts: dict = {}
        # Concyclic 4-point sets. Stored as: frozenset({A,B,C,D}) -> cyclic_order
        # where cyclic_order is the tuple (V1, V2, V3, V4) in cyclic traversal
        # (so diagonals are V1V3 and V2V4, and opposite vertices are V1↔V3 and
        # V2↔V4). Used by the inscribed-angle theorems.
        self.concyclic: dict = {}
        # Origin tracking for back-trace
        self.fact_origins: dict = {}   # fact_key -> step_num or "given"
        self._current_step = "given"   # set by engine during each apply()

    # ---- points ----
    def register_point(self, point: str) -> None:
        self.points.add(point)

    def register_points(self, points) -> None:
        for point in points:
            self.register_point(point)

    # ---- lengths ----
    def set_length(self, p, q, expr) -> bool:
        self.register_points((p, q))
        key = _seg(p, q)
        expr = self._canonicalize_length_symbols(sp.sympify(expr))
        expr = self._substitute_length_bindings(expr)
        if key in self.lengths:
            existing = self._substitute_length_bindings(self.lengths[key])
            if sp.simplify(existing - expr) != 0:
                if self._try_bind_symbolic_edge_length(key, existing, expr):
                    return False
                raise ValueError(f"conflicting length for {p}{q}: existing "
                                 f"{existing} vs new {expr}")
            self.lengths[key] = existing
            return False
        self.lengths[key] = expr
        self.fact_origins[("len", key)] = self._current_step
        return True

    def length(self, p, q) -> Optional[sp.Expr]:
        if p == q:
            return sp.Integer(0)
        length = self.lengths.get(_seg(p, q))
        if length is None:
            return None
        return self._substitute_length_bindings(length)

    def _substitute_length_bindings(self, expr) -> sp.Expr:
        expr = self._canonicalize_length_symbols(sp.sympify(expr))
        if not self.length_symbol_bindings:
            return expr
        return sp.simplify(expr.subs(self.length_symbol_bindings))

    def _canonicalize_length_symbols(self, expr) -> sp.Expr:
        expr = sp.sympify(expr)
        known = {}
        for existing in self.lengths.values():
            for symbol in existing.free_symbols:
                known.setdefault(symbol.name, symbol)
        for symbol in self.length_symbol_bindings:
            known.setdefault(symbol.name, symbol)
        if not known:
            return expr
        replacements = {
            symbol: known[symbol.name]
            for symbol in expr.free_symbols
            if symbol.name in known and symbol != known[symbol.name]
        }
        if not replacements:
            return expr
        return expr.xreplace(replacements)

    def _try_bind_symbolic_edge_length(self, key, existing, expr) -> bool:
        symbol, value = self._symbol_numeric_pair(existing, expr)
        if symbol is None:
            return False
        self.bind_length_symbol(symbol, value)
        self.lengths[key] = self._substitute_length_bindings(expr)
        return True

    def bind_length_symbol(self, symbol: sp.Symbol, value) -> None:
        value = self._substitute_length_bindings(value)
        if symbol in value.free_symbols:
            raise ValueError(f"cyclic binding for length symbol {symbol}: {value}")
        bound = self.length_symbol_bindings.get(symbol)
        if bound is not None and sp.simplify(bound - value) != 0:
            raise ValueError(f"conflicting binding for length symbol {symbol}: "
                             f"{bound} vs {value}")
        if bound is None:
            self.add_length_relation(symbol, value)
        self.length_symbol_bindings[symbol] = value
        for seg, current in list(self.lengths.items()):
            self.lengths[seg] = self._substitute_length_bindings(current)

    @staticmethod
    def _symbol_numeric_pair(lhs, rhs):
        if lhs.is_Symbol and not rhs.free_symbols:
            return lhs, rhs
        if rhs.is_Symbol and not lhs.free_symbols:
            return rhs, lhs
        return None, None

    def add_length_relation(self, lhs, rhs, op: str = "=") -> bool:
        if op not in {"=", "<", ">"}:
            raise ValueError(f"unsupported length relation operator: {op}")
        lhs = self._substitute_length_bindings(lhs)
        rhs = self._substitute_length_bindings(rhs)
        relation = (op, lhs, rhs)
        if relation in self.length_relations:
            return False
        self.length_relations.append(relation)
        self.fact_origins[("lenrel", len(self.length_relations) - 1)] = self._current_step
        return True

    # ---- right angles ----
    def add_right_angle(self, V, a, b) -> bool:
        self.register_points((V, a, b))
        a, b = sorted((a, b))
        fact = (V, a, b)
        if fact in self.right_angles:
            return False
        self.right_angles.add(fact)
        self.fact_origins[("ra", V, a, b)] = self._current_step
        return True

    def has_right_angle(self, V, a, b) -> bool:
        a, b = sorted((a, b))
        return (V, a, b) in self.right_angles

    def iter_right_angles(self) -> Iterable[tuple]:
        return iter(self.right_angles)

    # ---- angles (degrees) ----
    def set_angle(self, a, V, b, degrees) -> bool:
        self.register_points((a, V, b))
        a, b = sorted((a, b))
        key = (V, a, b)
        deg = sp.sympify(degrees)
        if key in self.angles:
            existing = self.angles[key]
            diff = sp.simplify(existing - deg)
            if diff != 0:
                # Tolerate numerical-equality between concrete expressions
                # (e.g., acos(5√7/14)·180/π vs 60 − acos(2√7/7)·180/π are
                # geometrically the same angle but symbolically distinct).
                if self._numerically_equal(existing, deg):
                    return False
                raise ValueError(f"conflicting angle at {V}: existing "
                                 f"{existing} vs new {deg}")
            return False
        self.angles[key] = deg
        self.fact_origins[("angle", V, a, b)] = self._current_step
        if sp.simplify(deg - 90) == 0:
            ra_key = ("ra", V, a, b)
            if (V, a, b) not in self.right_angles:
                self.right_angles.add((V, a, b))
                if ra_key not in self.fact_origins:
                    self.fact_origins[ra_key] = self._current_step
            # Also record line perpendicularity so downstream theorems
            # (three-perpendiculars etc.) can consume it.
            self.add_perp((V, a), (V, b))
        return True

    def _numerically_equal(self, expr1, expr2, tol: float = 1e-7) -> bool:
        """Check if two angle expressions are numerically equal within
        tolerance. Returns False if either has unbound free symbols, since the
        check is meaningless then.
        """
        try:
            if expr1.free_symbols or expr2.free_symbols:
                return False
            v1 = float(expr1)
            v2 = float(expr2)
        except (TypeError, AttributeError, ValueError):
            return False
        return abs(v1 - v2) < tol

    def get_angle(self, a, V, b):
        a, b = sorted((a, b))
        return self.angles.get((V, a, b))

    # ---- perpendiculars ----
    def add_perp(self, line1, line2) -> bool:
        self.register_points(line1)
        self.register_points(line2)
        L1 = _line(*line1)
        L2 = _line(*line2)
        if L1[0] == L1[1] or L2[0] == L2[1]:
            return False  # degenerate (zero-length) line
        L1, L2 = tuple(sorted([L1, L2]))
        fact = (L1, L2)
        if fact in self.perpendiculars:
            return False
        self.perpendiculars.add(fact)
        self.fact_origins[("perp", L1, L2)] = self._current_step
        return True

    def is_perp(self, line1, line2) -> bool:
        L1 = _line(*line1)
        L2 = _line(*line2)
        L1, L2 = tuple(sorted([L1, L2]))
        return (L1, L2) in self.perpendiculars

    def iter_perpendiculars(self) -> Iterable[tuple]:
        return iter(self.perpendiculars)

    # ---- parallels ----
    def add_parallel(self, line1, line2) -> bool:
        self.register_points(line1)
        self.register_points(line2)
        L1, L2 = tuple(sorted([_line(*line1), _line(*line2)]))
        fact = (L1, L2)
        if fact in self.parallels:
            return False
        self.parallels.add(fact)
        return True

    def is_parallel(self, line1, line2) -> bool:
        L1, L2 = tuple(sorted([_line(*line1), _line(*line2)]))
        return (L1, L2) in self.parallels

    # ---- collinear ----
    def add_collinear(self, points) -> bool:
        self.register_points(points)
        t = tuple(points)
        new_pts = set(t)
        # Merge into the line-set view: any existing line group that shares
        # ≥2 points with the new tuple describes the same line. Fold them all
        # into one combined set.
        merged: set = set(new_pts)
        remaining: list[set] = []
        for group in self.collinear_lines:
            if len(group & new_pts) >= 2:
                merged |= group
            else:
                remaining.append(group)
        remaining.append(merged)
        self.collinear_lines = remaining
        for existing in self.collinear:
            if existing == t or existing[::-1] == t:
                return False
        self.collinear.append(t)
        return True

    def is_collinear(self, *points) -> bool:
        s = set(points)
        if len(s) <= 1:
            return True
        for group in self.collinear_lines:
            if s.issubset(group):
                return True
        return False

    def collinear_ordering(self, *points) -> Optional[tuple]:
        s = set(points)
        for ordered in self.collinear:
            if s.issubset(ordered):
                return ordered
        return None

    def same_ray_from(self, V, X, Y) -> bool:
        if X == V or Y == V:
            return False
        if X == Y:
            return True
        for ordered in self.collinear:
            if V not in ordered or X not in ordered or Y not in ordered:
                continue
            i = ordered.index(V)
            j = ordered.index(X)
            k = ordered.index(Y)
            if (j > i and k > i) or (j < i and k < i):
                return True
        return False

    def between(self, V, M, W) -> bool:
        for ordered in self.collinear:
            if V in ordered and M in ordered and W in ordered:
                i, j, k = ordered.index(V), ordered.index(M), ordered.index(W)
                if (i < j < k) or (k < j < i):
                    return True
        return False

    # ---- midpoints ----
    # midpoints: dict[point_name, set[frozenset]] — a point may be midpoint of
    # multiple segments (e.g. diagonals of a parallelogram).
    #
    # given_midpoints: set of (M, frozenset({X,Y})) for midpoints from explicit
    # constructions (not theorem-derived). Used by midline theorem for soundness.
    def add_midpoint(self, M, X, Y, given: bool = False) -> bool:
        self.register_points((M, X, Y))
        seg = frozenset({X, Y})
        existing = self.midpoints.get(M)
        if existing is None:
            self.midpoints[M] = {seg}
        elif seg in existing:
            if given:
                if not hasattr(self, "given_midpoints"):
                    self.given_midpoints: set = set()
                self.given_midpoints.add((M, seg))
            return False
        else:
            existing.add(seg)
        if given:
            if not hasattr(self, "given_midpoints"):
                self.given_midpoints: set = set()
            self.given_midpoints.add((M, seg))
        return True

    def is_given_midpoint_of(self, M, X, Y) -> bool:
        if not hasattr(self, "given_midpoints"):
            return False
        return (M, frozenset({X, Y})) in self.given_midpoints

    def is_midpoint_of(self, M, X, Y) -> bool:
        segs = self.midpoints.get(M)
        return segs is not None and frozenset({X, Y}) in segs

    # ---- centroids ----
    def add_centroid(self, point: str, triangle) -> bool:
        self.register_point(point)
        self.register_points(triangle)
        fact = (point, frozenset(triangle))
        if fact in self.centroids:
            return False
        self.centroids.add(fact)
        self.fact_origins[("centroid", point, frozenset(triangle))] = self._current_step
        return True

    def is_centroid(self, point: str, triangle) -> bool:
        return (point, frozenset(triangle)) in self.centroids

    # ---- planes ----
    def add_plane(self, name: Optional[str], points) -> int:
        self.register_points(points)
        pts = set(points)
        if name is not None and name in self.plane_names:
            pid = self.plane_names[name]
            self.plane_points[pid].update(pts)
            return pid
        for pid, existing in self.plane_points.items():
            shared = existing & pts
            if len(shared) >= 3 and self._has_non_collinear_triple(shared):
                # 3 shared non-collinear points pin down the same plane;
                # safe to merge. 3 collinear points do NOT — they only fix
                # a line, and any point off that line could be in a
                # different plane through the same line.
                self.plane_points[pid].update(pts)
                if name is not None:
                    self.plane_names[name] = pid
                return pid
        pid = self._next_plane_id
        self._next_plane_id += 1
        self.plane_points[pid] = pts
        if name is not None:
            self.plane_names[name] = pid
        return pid

    def _has_non_collinear_triple(self, points) -> bool:
        """True if `points` (a small set) contains three points that are not
        all collinear in any registered collinear group. Conservative: if
        the engine hasn't established collinearity, the triple is assumed
        non-collinear."""
        pts = list(points)
        n = len(pts)
        if n < 3:
            return False
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    a, b, c = pts[i], pts[j], pts[k]
                    if not self.is_collinear(a, b, c):
                        return True
        return False

    def plane_id(self, name: str) -> Optional[int]:
        return self.plane_names.get(name)

    def plane_id_containing(self, *points) -> Optional[int]:
        s = set(points)
        for pid, existing in self.plane_points.items():
            if s.issubset(existing):
                return pid
        return None

    def add_point_to_plane(self, pid: int, point: str) -> bool:
        self.register_point(point)
        if pid not in self.plane_points:
            return False
        if point in self.plane_points[pid]:
            return False
        self.plane_points[pid].add(point)
        return True

    def plane_display_name(self, pid: int) -> str:
        names = [n for n, p in self.plane_names.items() if p == pid]
        if names:
            return names[0]
        return "(" + "".join(sorted(self.plane_points[pid])) + ")"

    def is_in_plane(self, point, pid_or_name) -> bool:
        pid = pid_or_name if isinstance(pid_or_name, int) else self.plane_id(pid_or_name)
        if pid is None:
            return False
        return point in self.plane_points.get(pid, set())

    # ---- line perpendicular to plane ----
    def add_line_perp_plane(self, line, pid: int) -> bool:
        self.register_points(line)
        L = _line(*line)
        fact = (L, pid)
        if fact in self.line_perp_plane:
            return False
        self.line_perp_plane.add(fact)
        self.fact_origins[("lpp", L, pid)] = self._current_step
        return True

    def is_line_perp_plane(self, line, pid_or_name) -> bool:
        L = _line(*line)
        pid = pid_or_name if isinstance(pid_or_name, int) else self.plane_id(pid_or_name)
        if pid is None:
            return False
        return (L, pid) in self.line_perp_plane

    # ---- line parallel to plane ----
    def add_line_parallel_plane(self, line, pid: int) -> bool:
        self.register_points(line)
        L = _line(*line)
        fact = (L, pid)
        if fact in self.line_parallel_plane:
            return False
        self.line_parallel_plane.add(fact)
        return True

    def is_line_parallel_plane(self, line, pid_or_name) -> bool:
        L = _line(*line)
        pid = pid_or_name if isinstance(pid_or_name, int) else self.plane_id(pid_or_name)
        if pid is None:
            return False
        return (L, pid) in self.line_parallel_plane

    # ---- line in plane ----
    def add_line_in_plane(self, line, pid: int) -> bool:
        self.register_points(line)
        L = _line(*line)
        fact = (L, pid)
        if fact in self.line_in_plane:
            return False
        self.line_in_plane.add(fact)
        return True

    def is_line_in_plane(self, line, pid_or_name) -> bool:
        L = _line(*line)
        pid = pid_or_name if isinstance(pid_or_name, int) else self.plane_id(pid_or_name)
        if pid is None:
            return False
        if (L, pid) in self.line_in_plane:
            return True
        pts = self.plane_points.get(pid, set())
        return L[0] in pts and L[1] in pts

    # ---- named lines ----
    def add_named_line_in_plane(self, line_name: str, pid: int) -> bool:
        if not hasattr(self, "named_line_planes"):
            self.named_line_planes: dict[str, set[int]] = {}
        planes = self.named_line_planes.setdefault(line_name, set())
        if pid in planes:
            return False
        planes.add(pid)
        return True

    def add_point_on_named_line(self, point: str, line_name: str) -> bool:
        self.register_point(point)
        if not hasattr(self, "points_on_named_lines"):
            self.points_on_named_lines: set[tuple[str, str]] = set()
        fact = (point, line_name)
        if fact in self.points_on_named_lines:
            return False
        self.points_on_named_lines.add(fact)
        return True

    # ---- similar triangles ----
    def add_similar(self, tri1, tri2) -> bool:
        key = (tuple(tri1), tuple(tri2))
        rev = (tuple(tri2), tuple(tri1))
        if key in self.similar_triangles or rev in self.similar_triangles:
            return False
        self.similar_triangles.append(key)
        t1, t2 = tuple(tri1), tuple(tri2)
        if t1 > t2:
            t1, t2 = t2, t1
        self.fact_origins[("sim", t1, t2)] = self._current_step
        return True

    def has_similar(self, tri1, tri2) -> bool:
        return ((tuple(tri1), tuple(tri2)) in self.similar_triangles or
                (tuple(tri2), tuple(tri1)) in self.similar_triangles)

    # ---- distance facts ----
    def set_distance_point_to_plane(self, point: str, pid: int, expr) -> bool:
        if (point, pid) in self.distances_point_to_plane:
            return False
        self.distances_point_to_plane[(point, pid)] = sp.simplify(sp.sympify(expr))
        self.fact_origins[("dpp", point, pid)] = self._current_step
        return True

    # ---- triangle areas ----
    def set_sine_fact(self, V, A, B, expr) -> bool:
        key = ("sine", V, frozenset({A, B}))
        expr = sp.simplify(sp.sympify(expr))
        if key in self.sine_facts:
            return False
        self.sine_facts[key] = expr
        self.fact_origins[key] = self._current_step
        return True

    def get_sine_fact(self, V, A, B):
        return self.sine_facts.get(("sine", V, frozenset({A, B})))

    def set_area(self, A, B, C, expr) -> bool:
        key = frozenset({A, B, C})
        if len(key) != 3:
            return False  # degenerate: two vertices coincide
        expr = sp.simplify(sp.sympify(expr))
        if key in self.areas:
            if sp.simplify(self.areas[key] - expr) != 0:
                raise ValueError(f"conflicting area for {A}{B}{C}: "
                                 f"{self.areas[key]} vs {expr}")
            return False
        self.areas[key] = expr
        self.fact_origins[("area", key)] = self._current_step
        return True

    def get_area(self, A, B, C):
        return self.areas.get(frozenset({A, B, C}))

    # ---- concyclic ----
    def add_concyclic(self, cyclic_order) -> bool:
        """Record 4 points as concyclic. cyclic_order = (V1, V2, V3, V4) in
        traversal order; diagonals are V1V3 and V2V4. Returns True if new.
        """
        verts = tuple(cyclic_order)
        if len(set(verts)) != 4:
            return False
        key = frozenset(verts)
        if key in self.concyclic:
            return False
        self.concyclic[key] = verts
        self.fact_origins[("concyclic", key)] = self._current_step
        return True

    def get_concyclic_order(self, pts):
        """Return the stored cyclic order tuple for the 4-set, or None."""
        return self.concyclic.get(frozenset(pts))

    def set_distance_point_to_line(self, point: str, line, expr) -> bool:
        L = tuple(sorted(line))
        if (point, L) in self.distances_point_to_line:
            return False
        self.distances_point_to_line[(point, L)] = sp.simplify(sp.sympify(expr))
        self.fact_origins[("dpl", point, L)] = self._current_step
        return True

    # ---- perpendicular planes ----
    def add_planes_perp(self, pid1: int, pid2: int) -> bool:
        key = tuple(sorted((pid1, pid2)))
        if not hasattr(self, "planes_perp"):
            self.planes_perp: set = set()
        if key in self.planes_perp:
            return False
        self.planes_perp.add(key)
        self.fact_origins[("pp_perp", key[0], key[1])] = self._current_step
        return True

    def are_planes_perp(self, pid1: int, pid2: int) -> bool:
        if not hasattr(self, "planes_perp"):
            return False
        key = tuple(sorted((pid1, pid2)))
        return key in self.planes_perp

    # ---- parallel planes ----
    def add_planes_parallel(self, pid1: int, pid2: int) -> bool:
        key = tuple(sorted((pid1, pid2)))
        if not hasattr(self, "planes_parallel"):
            self.planes_parallel: set = set()
        if key in self.planes_parallel:
            return False
        self.planes_parallel.add(key)
        self.fact_origins[("pp_par", key[0], key[1])] = self._current_step
        return True

    def are_planes_parallel(self, pid1: int, pid2: int) -> bool:
        if not hasattr(self, "planes_parallel"):
            return False
        key = tuple(sorted((pid1, pid2)))
        return key in self.planes_parallel

    # ---- cosine facts: ("cos", V, frozenset({A,B})) -> expr  (cos(∠AVB)) ----
    def set_cosine_fact(self, V, A, B, expr) -> bool:
        key = ("cos", V, frozenset({A, B}))
        expr = sp.simplify(sp.sympify(expr))
        if not hasattr(self, "cosine_facts"):
            self.cosine_facts: dict = {}
        if key in self.cosine_facts:
            return False
        self.cosine_facts[key] = expr
        self.fact_origins[key] = self._current_step
        return True

    def get_cosine_fact(self, V, A, B):
        if not hasattr(self, "cosine_facts"):
            return None
        return self.cosine_facts.get(("cos", V, frozenset({A, B})))
