"""Forward-chaining saturation engine with origin-tracking and back-trace pruning."""

from __future__ import annotations

import time
from typing import Callable, Iterable, Optional

from .factbase import FactBase
from .proof import ProofStep
from .theorems import REGISTRY

# Proved problems (1-5, 7-11) reach fixed point in at most 5 iterations
# (measured: 2-4 for problems 1-4; generous headroom × 2 = 10).
# Problems hitting this cap without a goal are reported STUCK.
MAX_SATURATION_ITERATIONS: int = 10

# Defensive wall-clock cap: each iteration pass can be expensive when
# idempotency failures (e.g. problem 6) generate unbounded sympy work.
# Raised from 20s after hex-prism/hexagon fact additions made some
# previously-passing proofs (OJM 22) need ~50-80s; OJM 24 needs ~60s.
MAX_WALL_SECONDS: float = 90.0


def _snapshot(facts: FactBase) -> dict:
    return {
        "lengths": dict(facts.lengths),
        "right_angles": set(facts.right_angles),
        "angles": dict(facts.angles),
        "perpendiculars": set(facts.perpendiculars),
        "parallels": set(facts.parallels),
        "line_perp_plane": set(facts.line_perp_plane),
        "line_parallel_plane": set(facts.line_parallel_plane),
        "line_in_plane": set(facts.line_in_plane),
        "similar_triangles": list(facts.similar_triangles),
        "plane_points": {pid: set(pts) for pid, pts in facts.plane_points.items()},
        "distances_point_to_plane": dict(facts.distances_point_to_plane),
        "distances_point_to_line": dict(facts.distances_point_to_line),
        "areas": dict(facts.areas),
        "midpoints": dict(facts.midpoints),
        "sine_facts": dict(facts.sine_facts),
        "planes_perp": set(facts.planes_perp) if hasattr(facts, "planes_perp") else set(),
        "planes_parallel": set(facts.planes_parallel) if hasattr(facts, "planes_parallel") else set(),
        "cosine_facts": dict(facts.cosine_facts) if hasattr(facts, "cosine_facts") else {},
    }


def _diff(before: dict, after: dict) -> dict:
    out = {}
    for k, v_after in after.items():
        v_before = before.get(k, type(v_after)())
        if isinstance(v_after, dict):
            added = {kk: vv for kk, vv in v_after.items() if kk not in v_before}
            if added:
                out[k] = {str(kk): _stringify(vv) for kk, vv in added.items()}
        elif isinstance(v_after, set):
            added = v_after - v_before
            if added:
                out[k] = [_stringify(x) for x in added]
        elif isinstance(v_after, list):
            added = [x for x in v_after if x not in v_before]
            if added:
                out[k] = [_stringify(x) for x in added]
    return out


def _stringify(v):
    if isinstance(v, frozenset):
        return "".join(sorted(v))
    if isinstance(v, tuple):
        return [_stringify(x) for x in v]
    if isinstance(v, set):
        return [_stringify(x) for x in sorted(v, key=str)]
    return str(v)


def saturate(facts: FactBase,
             goal_check: Callable[[FactBase], bool],
             max_iter: int = MAX_SATURATION_ITERATIONS,
             registry=None) -> tuple[list[dict], bool, int, str | None]:
    """Run forward-chaining saturation.

    Returns (trace, proved, iterations_run, stuck_reason). Each trace entry
    has a '_reads' field (list of fact keys) for back-tracing; this field is
    stripped before JSON serialization.

    stuck_reason is None when proved or when fixed-point is reached without
    proving the goal. It is set to a non-empty string when a hard cap fires:
      - "iteration cap reached" — hit MAX_SATURATION_ITERATIONS
      - "wall-clock timeout"   — hit MAX_WALL_SECONDS per invocation
    """
    if registry is None:
        registry = REGISTRY
    trace: list[dict] = []
    iterations_run = 0
    fixed_point_reached = False
    deadline = time.monotonic() + MAX_WALL_SECONDS
    for it in range(1, max_iter + 1):
        iterations_run = it
        if time.monotonic() > deadline:
            return trace, False, it, "wall-clock timeout"
        new_in_iter = 0
        for theorem in registry:
            try:
                bindings = list(theorem.match(facts))
            except Exception as exc:
                facts.notes.append(
                    f"theorem {theorem.name}.match raised {type(exc).__name__}: {exc}")
                continue
            for binding in bindings:
                if time.monotonic() > deadline:
                    return trace, False, iterations_run, "wall-clock timeout"
                step_num = len(trace) + 1
                facts._current_step = step_num
                before = _snapshot(facts)
                try:
                    step = theorem.apply(facts, binding)
                except Exception as exc:
                    facts._current_step = "given"
                    facts.notes.append(
                        f"theorem {theorem.name}.apply raised {type(exc).__name__}: {exc}")
                    continue
                facts._current_step = "given"
                if step is None:
                    continue
                after = _snapshot(facts)
                outputs = _diff(before, after)
                reads = binding.get("_reads", [])
                trace.append({
                    "step": step_num,
                    "iteration": it,
                    "theorem": theorem.name,
                    "inputs": _serialize_inputs(binding),
                    "outputs": outputs,
                    "text": step.text,
                    "cite": step.cite,
                    "_reads": reads,
                })
                new_in_iter += 1
                if goal_check(facts):
                    return trace, True, it, None
        if new_in_iter == 0:
            fixed_point_reached = True
            break
    proved = goal_check(facts)
    if not proved:
        if not fixed_point_reached:
            return trace, False, iterations_run, "iteration cap reached"
        return trace, False, iterations_run, "fixed point reached, goal not derivable"
    return trace, True, iterations_run, None


def _serialize_inputs(binding: dict) -> dict:
    out = {}
    for k, v in binding.items():
        if k.startswith("_"):
            continue
        if isinstance(v, (list, tuple)):
            out[k] = "".join(str(x) for x in v) if all(
                isinstance(x, str) for x in v) else [_stringify(x) for x in v]
        elif isinstance(v, frozenset):
            out[k] = "".join(sorted(v))
        elif hasattr(v, "vertices"):
            out[k] = "".join(v.vertices)
        else:
            out[k] = str(v)
    return out


# ---- Goal handlers ----

def _all_points(facts: FactBase) -> set:
    """Collect all named points appearing anywhere in the factbase."""
    pts: set = set()
    for k in facts.lengths:
        pts.update(k)
    for (V, a, b) in facts.right_angles:
        pts.update((V, a, b))
    for ordered in facts.collinear:
        pts.update(ordered)
    for M in facts.midpoints:
        pts.add(M)
        for seg in facts.midpoints[M]:
            pts.update(seg)
    return pts


def _dihedral_planes(goal: dict) -> list[list[str]]:
    """Extract the two plane point-lists, accepting either the legacy
    `planes_through_points: [[...], [...]]` key or the per-plane
    `plane1_through_points`/`plane2_through_points` keys used by every other
    multi-plane goal in the schema."""
    if "planes_through_points" in goal:
        return [list(p) for p in goal["planes_through_points"]]
    return [list(goal["plane1_through_points"]),
            list(goal["plane2_through_points"])]


def _dihedral_expected_degrees(goal: dict):
    return goal.get("expected_degrees", goal.get("value_degrees"))


def _dihedral_edge(goal: dict, planes_pts) -> Optional[list]:
    """Edge of a dihedral is the intersection line of the two planes.
    Use the explicit `edge` key if present; otherwise infer from the two
    points the planes share by name."""
    if "edge" in goal:
        return list(goal["edge"])
    common = [p for p in planes_pts[0] if p in planes_pts[1]]
    if len(common) >= 2:
        return common[:2]
    return None


def _check_dihedral_angle(facts: FactBase, planes_pts, edge, expected_deg) -> bool:
    """Check dihedral angle between two planes along their common edge.

    Strategy: find foot F on edge such that P1F ⊥ edge and P2F ⊥ edge.
    Then dihedral angle = ∠P1FP2.  Check via angle in factbase OR law of
    cosines from known lengths.
    """
    import sympy as sp
    edge_a, edge_b = edge
    p1_candidates = [p for p in planes_pts[0] if p not in (edge_a, edge_b)]
    p2_candidates = [p for p in planes_pts[1] if p not in (edge_a, edge_b)]
    if not p1_candidates or not p2_candidates:
        return False

    expected_cos = sp.cos(sp.rad(sp.sympify(expected_deg)))

    for P1 in p1_candidates:
        for P2 in p2_candidates:
            for F in _all_points(facts):
                if F in (P1, P2):
                    continue
                # F must be on the edge line
                on_edge = (F in (edge_a, edge_b) or
                           facts.is_collinear(edge_a, F, edge_b))
                if not on_edge:
                    continue
                # P1F ⊥ edge
                p1f_perp = (facts.is_perp((P1, F), (edge_a, edge_b)) or
                            facts.is_perp((P1, F), (edge_a, F)) or
                            facts.is_perp((P1, F), (F, edge_b)))
                if not p1f_perp:
                    continue
                # P2F ⊥ edge
                p2f_perp = (facts.is_perp((P2, F), (edge_a, edge_b)) or
                            facts.is_perp((P2, F), (edge_a, F)) or
                            facts.is_perp((P2, F), (F, edge_b)))
                if not p2f_perp:
                    continue
                # Check angle P1FP2 directly
                ang = facts.get_angle(P1, F, P2)
                if ang is not None and sp.simplify(ang - expected_deg) == 0:
                    return True
                # Compute via law of cosines
                d1 = facts.length(P1, F)
                d2 = facts.length(P2, F)
                d12 = facts.length(P1, P2)
                if d1 is not None and d2 is not None and d12 is not None:
                    denom = sp.simplify(2 * d1 * d2)
                    if denom == 0:
                        continue
                    cos_val = sp.simplify((d1 ** 2 + d2 ** 2 - d12 ** 2) / denom)
                    if sp.simplify(cos_val - expected_cos) == 0:
                        return True
    return False


def _check_concurrent_lines(facts: FactBase, lines) -> bool:
    """Check whether all given lines pass through a common point.

    A point W witnesses concurrency if W is collinear with both endpoints
    of every listed line.
    """
    for W in _all_points(facts):
        if all(_point_on_line(facts, W, a, b) for (a, b) in lines):
            return True
    return False


def _point_on_line(facts: FactBase, W, A, B) -> bool:
    """True if W lies on the line through A and B (W in collinear ordering or W=A/B)."""
    if W in (A, B):
        return True
    return facts.is_collinear(A, W, B)


def _parallel_class(facts: FactBase, l1):
    """Return the set of all canonical lines parallel to l1 (including l1)."""
    parallel_class = {l1}
    for La, Lb in facts.parallels:
        if La == l1:
            parallel_class.add(Lb)
        elif Lb == l1:
            parallel_class.add(La)
    return parallel_class


def _check_angle_between_lines_sine(facts: FactBase, line1, line2, expected_val) -> bool:
    """Check if sin(angle between line1 and line2) = expected_val.

    Strategy: find a line L parallel to line1 (including line1 itself) that
    shares a point V with line2.  Check sin(∠OtherL V R2) against expected —
    first from the sine_facts dict (set by SineAtVertexFromAreaAndSides),
    then by direct computation from areas and lengths.
    """
    import sympy as sp
    expected = sp.sympify(str(expected_val))

    from .factbase import _line as _ln
    l1 = _ln(*line1)
    l2 = _ln(*line2)
    l2a, l2b = l2

    for L in _parallel_class(facts, l1):
        P, Q = L
        for (V, Other_L) in ((P, Q), (Q, P)):
            if not _point_on_line(facts, V, l2a, l2b):
                continue
            for R2 in (l2a, l2b):
                if R2 == V:
                    continue
                # Check sine_facts first (traceable)
                sv = facts.get_sine_fact(V, Other_L, R2)
                if sv is not None and sp.simplify(sp.Abs(sv) - sp.Abs(expected)) == 0:
                    return True
                # Fallback: compute from area
                sv2 = _compute_sin_at_vertex(facts, Other_L, V, R2)
                if sv2 is not None and sp.simplify(sp.Abs(sv2) - sp.Abs(expected)) == 0:
                    return True
        # Collinear extension: a point on the collinear ordering of L on line2
        for ordered in facts.collinear:
            if P not in ordered or Q not in ordered:
                continue
            for V in ordered:
                if not _point_on_line(facts, V, l2a, l2b):
                    continue
                Other_L = P if V != P else Q
                for R2 in (l2a, l2b):
                    if R2 == V:
                        continue
                    sv = facts.get_sine_fact(V, Other_L, R2)
                    if sv is not None and sp.simplify(sp.Abs(sv) - sp.Abs(expected)) == 0:
                        return True
                    sv2 = _compute_sin_at_vertex(facts, Other_L, V, R2)
                    if sv2 is not None and sp.simplify(sp.Abs(sv2) - sp.Abs(expected)) == 0:
                        return True
    return False


def _compute_sin_at_vertex(facts: FactBase, A, V, B):
    """Compute sin(∠AVB) = 2·Area(△AVB) / (|AV|·|VB|)."""
    import sympy as sp
    area = facts.get_area(A, V, B)
    if area is None:
        return None
    d1 = facts.length(A, V)
    d2 = facts.length(V, B)
    if d1 is None or d2 is None:
        return None
    denom = sp.simplify(d1 * d2)
    if denom == 0:
        return None
    return sp.simplify(2 * area / denom)


def _compute_cos_at_vertex(facts: FactBase, A, V, B):
    """Compute cos(∠AVB) from law of cosines when all three lengths are known."""
    import sympy as sp
    d1 = facts.length(A, V)
    d2 = facts.length(V, B)
    d12 = facts.length(A, B)
    if d1 is None or d2 is None or d12 is None:
        return None
    denom = sp.simplify(2 * d1 * d2)
    if denom == 0:
        return None
    return sp.simplify((d1 ** 2 + d2 ** 2 - d12 ** 2) / denom)


def _check_angle_between_lines_cosine(facts: FactBase, line1, line2, expected_val) -> bool:
    """Check if cos(angle between line1 and line2) = expected_val (or its negative).

    Strategy: find a point V lying on both line1 (or a parallel) and line2, then
    check cosine of the angle at V.  Since the angle between two lines is always
    taken as acute/right, we check |cos| = |expected|.
    """
    import sympy as sp
    expected = sp.sympify(str(expected_val))

    from .factbase import _line as _ln
    l1 = _ln(*line1)
    l2 = _ln(*line2)
    l2a, l2b = l2

    for L in _parallel_class(facts, l1):
        P, Q = L
        for (V, Other_L) in ((P, Q), (Q, P)):
            if not _point_on_line(facts, V, l2a, l2b):
                continue
            for R2 in (l2a, l2b):
                if R2 == V:
                    continue
                # Check cosine_facts first
                cv = facts.get_cosine_fact(V, Other_L, R2)
                if cv is not None and sp.simplify(sp.Abs(cv) - sp.Abs(expected)) == 0:
                    return True
                # Compute from law of cosines
                cv2 = _compute_cos_at_vertex(facts, Other_L, V, R2)
                if cv2 is not None and sp.simplify(sp.Abs(cv2) - sp.Abs(expected)) == 0:
                    return True
    # Check collinear extensions
    for ordered in facts.collinear:
        if not all(p in ordered for p in l1):
            if l1[0] not in ordered and l1[1] not in ordered:
                continue
        P = l1[0] if l1[0] in ordered else None
        Q = l1[1] if l1[1] in ordered else None
        if P is None or Q is None:
            continue
        for V in ordered:
            if not _point_on_line(facts, V, l2a, l2b):
                continue
            Other_L = P if V != P else Q
            for R2 in (l2a, l2b):
                if R2 == V:
                    continue
                cv = facts.get_cosine_fact(V, Other_L, R2)
                if cv is not None and sp.simplify(sp.Abs(cv) - sp.Abs(expected)) == 0:
                    return True
                cv2 = _compute_cos_at_vertex(facts, Other_L, V, R2)
                if cv2 is not None and sp.simplify(sp.Abs(cv2) - sp.Abs(expected)) == 0:
                    return True
    return False


def _check_line_parallel_to_plane(facts: FactBase, line, plane_pts) -> bool:
    """Check if the given line is parallel to the plane defined by plane_pts.

    A line is parallel to a plane if either:
    0. It's been directly asserted (factbase.line_parallel_plane), OR
    1. The line is not in the plane AND parallel to some line in the plane.
    """
    from .factbase import _line as _ln
    pid = facts.plane_id_containing(*plane_pts)
    if pid is None:
        return False
    L = _ln(*line)
    if (L, pid) in facts.line_parallel_plane:
        return True
    # If line is IN the plane, it's not "parallel" in the strict sense
    if facts.is_line_in_plane(L, pid):
        return False
    # Check: line is parallel to any line in the plane
    for La, Lb in list(facts.parallels):
        for (candidate, other) in ((La, Lb), (Lb, La)):
            if candidate != L:
                continue
            # other is parallel to L; check if other is in the plane
            if facts.is_line_in_plane(other, pid):
                return True
            # Check if both endpoints of other are in the plane
            if other[0] in facts.plane_points.get(pid, set()) and \
               other[1] in facts.plane_points.get(pid, set()):
                return True
    return False


def make_goal_check(goal: dict) -> Callable[[FactBase], bool]:
    t = goal["type"]
    if t == "angle_measure":
        A, V, B = goal["angle"]
        expected = goal["expected_degrees"]
        import sympy as sp

        def check(facts):
            if sp.simplify(sp.sympify(expected) - 90) == 0:
                return facts.has_right_angle(V, A, B) or facts.is_perp((V, A), (V, B))
            deg = sp.sympify(expected)
            ang = facts.get_angle(A, V, B)
            if ang is not None and sp.simplify(ang - deg) == 0:
                return True
            # Also check cosine_facts
            c = sp.cos(sp.rad(deg))
            cv = facts.get_cosine_fact(V, A, B)
            if cv is not None and sp.simplify(cv - c) == 0:
                return True
            return False
        return check

    if t == "perpendicular_line_plane":
        line = tuple(goal["line"])
        plane_pts = list(goal["plane_through_points"])

        def check(facts):
            pid = facts.plane_id_containing(*plane_pts)
            if pid is None:
                return False
            return facts.is_line_perp_plane(line, pid)
        return check

    if t == "length_value":
        segment = tuple(goal["segment"])
        expected = goal["expected_value"]
        from sympy import sympify, simplify, Symbol

        def check(facts):
            L = facts.length(*segment)
            if L is None:
                return False
            free_symbols = {s.name: s for s in L.free_symbols}
            target = sympify(expected, locals=free_symbols)
            return simplify(L - target) == 0
        return check

    if t == "distance_point_to_plane":
        point = goal["point"]
        plane_pts = list(goal["plane_through_points"])
        expected = goal["expected_value"]
        from sympy import sympify, simplify

        def check(facts):
            pid = facts.plane_id_containing(*plane_pts)
            if pid is None:
                return False
            d = facts.distances_point_to_plane.get((point, pid))
            if d is None:
                return False
            free_symbols = {s.name: s for s in d.free_symbols}
            target = sympify(expected, locals=free_symbols)
            return simplify(d - target) == 0
        return check

    if t == "distance_point_to_line":
        point = goal["point"]
        line = tuple(sorted(goal["line"]))
        expected = goal["expected_value"]
        from sympy import sympify, simplify

        def check(facts):
            d = facts.distances_point_to_line.get((point, line))
            if d is None:
                return False
            free_symbols = {s.name: s for s in d.free_symbols}
            target = sympify(expected, locals=free_symbols)
            return simplify(d - target) == 0
        return check

    if t in ("dihedral_angle", "angle_between_planes"):
        planes_pts = _dihedral_planes(goal)
        edge_pts = _dihedral_edge(goal, planes_pts)
        expected_deg = _dihedral_expected_degrees(goal)

        def check(facts):
            if expected_deg is None or edge_pts is None:
                return False
            return _check_dihedral_angle(facts, planes_pts, edge_pts, expected_deg)
        return check

    if t == "dihedral_angle_tangent":
        planes_pts = _dihedral_planes(goal)
        edge_pts = _dihedral_edge(goal, planes_pts)
        expected_tan = goal.get("expected_tangent_value",
                                goal.get("expected_value"))
        import sympy as sp

        def check(facts):
            if expected_tan is None or edge_pts is None:
                return False
            # If tangent corresponds to a finite angle, check the angle.
            try:
                deg = sp.deg(sp.atan(sp.sympify(expected_tan)))
                deg = sp.simplify(deg)
            except Exception:
                return False
            return _check_dihedral_angle(facts, planes_pts, edge_pts, deg)
        return check

    if t == "angle_line_plane":
        line = tuple(goal["line"])
        plane_pts = list(goal["plane_through"]) if "plane_through" in goal \
            else list(goal["plane_through_points"])
        expected_deg = goal.get("expected_degrees")
        import sympy as sp

        def check(facts):
            if expected_deg is None:
                return False
            pid = facts.plane_id_containing(*plane_pts)
            if pid is None:
                return False
            deg = sp.sympify(expected_deg)
            # Case: 90° ⇔ line perpendicular to plane.
            if sp.simplify(deg - 90) == 0:
                return facts.is_line_perp_plane(line, pid)
            # Case: 0° ⇔ line parallel to / in plane (out of scope here).
            # Otherwise: try via known angle the line makes with its projection.
            # An exact derivation requires the foot of the projection, which
            # isn't tracked uniformly; fall back to False so the engine times
            # out cleanly rather than crashes.
            return False
        return check

    if t == "parallel_lines":
        line1 = tuple(goal["line1"])
        line2 = tuple(goal["line2"])

        def check(facts):
            return facts.is_parallel(line1, line2)
        return check

    if t == "parallel_line":
        line1 = goal["line"]
        line2 = goal.get("line2") or goal.get("line_2")

        def check(facts):
            if not (isinstance(line1, list) and isinstance(line2, list)):
                return False
            return facts.is_parallel(tuple(line1), tuple(line2))
        return check

    if t == "point_on_one_of_lines":
        point = goal["point"]
        lines = [tuple(ln) for ln in goal["lines"]]

        def check(facts):
            for (a, b) in lines:
                if point in (a, b):
                    return True
                if facts.is_collinear(a, point, b):
                    return True
            return False
        return check

    if t == "congruent_triangles":
        from sympy import simplify
        tri1 = list(goal["triangle1"])
        tri2 = list(goal["triangle2"])
        if len(tri1) != 3 or len(tri2) != 3:
            raise ValueError("congruent_triangles needs 3 vertices per triangle")
        A1, B1, C1 = tri1
        A2, B2, C2 = tri2
        side_pairs = [((A1, B1), (A2, B2)),
                      ((B1, C1), (B2, C2)),
                      ((C1, A1), (C2, A2))]

        def check(facts):
            for (s1, s2) in side_pairs:
                L1 = facts.length(*s1)
                L2 = facts.length(*s2)
                if L1 is None or L2 is None:
                    return False
                if simplify(L1 - L2) != 0:
                    return False
            return True
        return check

    if t in ("existence", "existence_uniqueness"):
        # ∃ (and/or unique) witness points satisfying a predicate. The
        # synthetic engine has no constructive search; treat as a
        # placeholder that never succeeds — the engine runs the goal,
        # saturates, and reports stuck cleanly instead of crashing.
        def check(facts):
            return False
        return check

    if t == "solid_is":
        import re as _re
        from sympy import simplify
        solid_name = goal["solid"]
        target = goal["solid_type"]
        verts = _re.findall(r"[A-Z]'*\d*", solid_name)

        def _all_pairs_equal(facts, pairs) -> bool:
            ref = None
            for (a, b) in pairs:
                L = facts.length(a, b)
                if L is None:
                    return False
                if ref is None:
                    ref = L
                elif simplify(L - ref) != 0:
                    return False
            return ref is not None

        if target == "cube":
            if len(verts) != 8:
                raise ValueError(f"cube needs 8 vertices, got {verts}")
            bot = verts[:4]
            top = verts[4:]
            edges = []
            for i in range(4):
                edges.append((bot[i], bot[(i + 1) % 4]))
                edges.append((top[i], top[(i + 1) % 4]))
                edges.append((bot[i], top[i]))

            def check(facts):
                return _all_pairs_equal(facts, edges)
            return check

        if target == "regular_prism":
            if len(verts) % 2 != 0:
                raise ValueError(f"prism needs even vertices, got {verts}")
            n = len(verts) // 2
            bot = verts[:n]
            top = verts[n:]
            base_edges = [(bot[i], bot[(i + 1) % n]) for i in range(n)]
            top_edges = [(top[i], top[(i + 1) % n]) for i in range(n)]
            lateral_edges = [(bot[i], top[i]) for i in range(n)]

            def check(facts):
                # Regular prism ≡ all base edges equal (so base is equilateral)
                # AND all lateral edges equal (true for right prism by hypothesis,
                # but verify symbolically). Right-prism perpendicularity is
                # assumed from the formalization's solid type.
                return (_all_pairs_equal(facts, base_edges) and
                         _all_pairs_equal(facts, top_edges) and
                         _all_pairs_equal(facts, lateral_edges))
            return check

        raise NotImplementedError(f"solid_is subtype {target}")

    if t == "concurrent_lines":
        lines = [tuple(ln) for ln in goal["lines"]]

        def check(facts):
            return _check_concurrent_lines(facts, lines)
        return check

    if t == "area_value":
        tri = tuple(goal["triangle"])
        expected = goal["expected_value"]
        from sympy import sympify, simplify

        def check(facts):
            area = facts.get_area(*tri)
            if area is None:
                return False
            free_symbols = {s.name: s for s in area.free_symbols}
            target = sympify(expected, locals=free_symbols)
            return simplify(area - target) == 0
        return check

    if t == "angle_between_lines_sine":
        line1 = list(goal["line1"])
        line2 = list(goal["line2"])
        expected = goal["expected_value"]
        import sympy as sp

        def check(facts):
            return _check_angle_between_lines_sine(facts, line1, line2, expected)
        return check

    if t == "angle_between_lines_cosine":
        line1 = list(goal["line1"])
        line2 = list(goal["line2"])
        expected = goal["expected_value"]
        import sympy as sp

        def check(facts):
            return _check_angle_between_lines_cosine(facts, line1, line2, expected)
        return check

    if t == "perpendicular_lines":
        line1 = tuple(goal["line1"])
        line2 = tuple(goal["line2"])

        def check(facts):
            return facts.is_perp(line1, line2)
        return check

    if t == "perpendicular_planes":
        plane1_pts = list(goal["plane1_through_points"])
        plane2_pts = list(goal["plane2_through_points"])

        def check(facts):
            pid1 = facts.plane_id_containing(*plane1_pts)
            pid2 = facts.plane_id_containing(*plane2_pts)
            if pid1 is None or pid2 is None:
                return False
            return facts.are_planes_perp(pid1, pid2)
        return check

    if t == "parallel_planes":
        plane1_pts = list(goal["plane1_through_points"])
        plane2_pts = list(goal["plane2_through_points"])

        def check(facts):
            pid1 = facts.plane_id_containing(*plane1_pts)
            pid2 = facts.plane_id_containing(*plane2_pts)
            if pid1 is None or pid2 is None:
                return False
            return facts.are_planes_parallel(pid1, pid2)
        return check

    if t in ("parallel_line_to_plane", "parallel_line_plane"):
        line = tuple(goal["line"])
        plane_pts = list(goal["plane_through_points"])

        def check(facts):
            return _check_line_parallel_to_plane(facts, line, plane_pts)
        return check

    if t == "length_sum":
        terms = [tuple(seg) for seg in goal["terms"]]
        target = tuple(goal["equals"])
        from sympy import simplify, sympify

        def check(facts):
            total = sympify(0)
            for seg in terms:
                L = facts.length(*seg)
                if L is None:
                    return False
                total = total + L
            T = facts.length(*target)
            if T is None:
                return False
            return simplify(total - T) == 0
        return check

    if t == "equal_lengths":
        segments = [tuple(seg) for seg in goal["segments"]]
        from sympy import simplify

        def check(facts):
            ref = facts.length(*segments[0])
            if ref is None:
                return False
            for seg in segments[1:]:
                L = facts.length(*seg)
                if L is None or simplify(L - ref) != 0:
                    return False
            return True
        return check

    if t == "collinear":
        points = list(goal["points"])

        def check(facts):
            return facts.is_collinear(*points)
        return check

    if t == "coplanar":
        points = list(goal["points"])

        def check(facts):
            s = set(points)
            for pid, pts in facts.plane_points.items():
                if s.issubset(pts):
                    return True
            return False
        return check

    if t == "is_planar_figure":
        fig = goal["figure"]
        fig_type = fig["type"]
        verts = list(fig["vertices_cyclic"])
        from sympy import simplify

        def _sides_all_equal(facts):
            n = len(verts)
            ref = facts.length(verts[0], verts[1])
            if ref is None:
                return False
            for i in range(n):
                L = facts.length(verts[i], verts[(i + 1) % n])
                if L is None or simplify(L - ref) != 0:
                    return False
            return True

        def _has_a_right_angle(facts):
            n = len(verts)
            for i in range(n):
                V = verts[i]
                a = verts[(i - 1) % n]
                b = verts[(i + 1) % n]
                if facts.has_right_angle(V, a, b) or facts.is_perp((V, a), (V, b)):
                    return True
            return False

        def _is_parallelogram(facts):
            n = len(verts)
            if n != 4:
                return False
            A, B, C, D = verts
            return facts.is_parallel((A, B), (D, C)) and facts.is_parallel((A, D), (B, C))

        if fig_type == "rhombus":
            def check(facts):
                return _is_parallelogram(facts) and _sides_all_equal(facts)
            return check
        if fig_type == "rectangle":
            def check(facts):
                return _is_parallelogram(facts) and _has_a_right_angle(facts)
            return check
        if fig_type == "square":
            def check(facts):
                return (_is_parallelogram(facts)
                        and _sides_all_equal(facts)
                        and _has_a_right_angle(facts))
            return check
        if fig_type == "parallelogram":
            def check(facts):
                return _is_parallelogram(facts)
            return check
        raise NotImplementedError(f"is_planar_figure subtype {fig_type}")

    raise NotImplementedError(f"goal type {t}")


def goal_description(goal: dict) -> str:
    t = goal["type"]
    if t == "angle_measure":
        A, V, B = goal["angle"]
        return f"∠{A}{V}{B} = {goal['expected_degrees']}°"
    if t == "perpendicular_line_plane":
        a, b = goal["line"]
        return f"{a}{b} ⊥ plane({''.join(goal['plane_through_points'])})"
    if t == "length_value":
        a, b = goal["segment"]
        from .render import render
        return f"|{a}{b}| = {render(goal['expected_value'])}"
    if t == "distance_point_to_plane":
        from .render import render
        pts = "".join(goal["plane_through_points"])
        return f"d({goal['point']}, plane({pts})) = {render(goal['expected_value'])}"
    if t == "distance_point_to_line":
        from .render import render
        a, b = goal["line"]
        return f"d({goal['point']}, line {a}{b}) = {render(goal['expected_value'])}"
    if t in ("dihedral_angle", "angle_between_planes"):
        planes_pts = _dihedral_planes(goal)
        p1 = "".join(planes_pts[0])
        p2 = "".join(planes_pts[1])
        edge_pts = _dihedral_edge(goal, planes_pts)
        edge_str = "".join(edge_pts) if edge_pts else "?"
        deg = _dihedral_expected_degrees(goal)
        deg_str = f"{deg}°" if deg is not None else "?"
        return f"dihedral∠(plane{p1}, plane{p2}, edge {edge_str}) = {deg_str}"
    if t == "dihedral_angle_tangent":
        planes_pts = _dihedral_planes(goal)
        p1 = "".join(planes_pts[0])
        p2 = "".join(planes_pts[1])
        tan = goal.get("expected_tangent_value", goal.get("expected_value"))
        from .render import render
        tan_str = render(tan) if tan is not None else "?"
        return f"tan(dihedral∠(plane{p1}, plane{p2})) = {tan_str}"
    if t == "angle_line_plane":
        a, b = goal["line"]
        plane_pts = goal.get("plane_through") or goal["plane_through_points"]
        deg = goal.get("expected_degrees")
        deg_str = f"{deg}°" if deg is not None else "?"
        return f"∠({a}{b}, plane({''.join(plane_pts)})) = {deg_str}"
    if t == "parallel_lines":
        a, b = goal["line1"]
        c, d = goal["line2"]
        return f"{a}{b} ∥ {c}{d}"
    if t == "parallel_line":
        l1 = goal["line"]
        l2 = goal.get("line2") or goal.get("line_2")
        l1s = "".join(l1) if isinstance(l1, list) else str(l1)
        l2s = "".join(l2) if isinstance(l2, list) else str(l2)
        return f"line {l1s} ∥ line {l2s}"
    if t == "point_on_one_of_lines":
        lines_str = " or ".join("".join(ln) for ln in goal["lines"])
        return f"{goal['point']} on one of {{{lines_str}}}"
    if t == "congruent_triangles":
        t1 = "".join(goal["triangle1"])
        t2 = "".join(goal["triangle2"])
        return f"△{t1} ≅ △{t2}"
    if t == "solid_is":
        return f"solid {goal['solid']} is a {goal['solid_type']}"
    if t == "existence":
        pts = ", ".join(p["point"] for p in goal.get("points", []))
        return f"∃ {pts}"
    if t == "existence_uniqueness":
        qp = goal.get("quantified_point", {}).get("point", "?")
        pts = ", ".join(p["point"] for p in goal.get("exists_unique", []))
        return f"∀ {qp}, ∃! {pts}"
    if t == "concurrent_lines":
        lines_str = ", ".join("".join(ln) for ln in goal["lines"])
        return f"lines {lines_str} are concurrent"
    if t == "area_value":
        tri = "".join(goal["triangle"])
        from .render import render
        return f"Area(△{tri}) = {render(goal['expected_value'])}"
    if t == "angle_between_lines_sine":
        a, b = goal["line1"]
        c, d = goal["line2"]
        from .render import render
        return f"sin∠({a}{b}, {c}{d}) = {render(goal['expected_value'])}"
    if t == "angle_between_lines_cosine":
        a, b = goal["line1"]
        c, d = goal["line2"]
        from .render import render
        return f"cos∠({a}{b}, {c}{d}) = {render(goal['expected_value'])}"
    if t == "perpendicular_lines":
        a, b = goal["line1"]
        c, d = goal["line2"]
        return f"{a}{b} ⊥ {c}{d}"
    if t == "perpendicular_planes":
        p1 = "".join(goal["plane1_through_points"])
        p2 = "".join(goal["plane2_through_points"])
        return f"plane({p1}) ⊥ plane({p2})"
    if t == "parallel_planes":
        p1 = "".join(goal["plane1_through_points"])
        p2 = "".join(goal["plane2_through_points"])
        return f"plane({p1}) ∥ plane({p2})"
    if t == "parallel_line_to_plane":
        a, b = goal["line"]
        pts = "".join(goal["plane_through_points"])
        return f"{a}{b} ∥ plane({pts})"
    if t == "length_sum":
        parts = " + ".join(f"|{a}{b}|" for a, b in goal["terms"])
        a, b = goal["equals"]
        return f"{parts} = |{a}{b}|"
    if t == "equal_lengths":
        segs = goal["segments"]
        return " = ".join(f"|{a}{b}|" for a, b in segs)
    if t == "collinear":
        return " on a line: " + ", ".join(goal["points"])
    if t == "coplanar":
        return " coplanar: " + ", ".join(goal["points"])
    if t == "is_planar_figure":
        fig = goal["figure"]
        return f"{''.join(fig['vertices_cyclic'])} is a {fig['type']}"
    return str(goal)


# ---- Back-trace / pruning ----

def identify_goal_fact(goal: dict, facts: FactBase):
    """Return the fact_origins key for the goal, or None if not found."""
    t = goal["type"]
    if t == "angle_measure":
        A, V, B = goal["angle"]
        a, b = sorted((A, B))
        key = ("ra", V, a, b)
        if key in facts.fact_origins:
            return key
        from .factbase import _line
        L1 = _line(V, a)
        L2 = _line(V, b)
        L1, L2 = tuple(sorted([L1, L2]))
        key2 = ("perp", L1, L2)
        if key2 in facts.fact_origins:
            return key2
        return key
    if t == "length_value":
        a, b = goal["segment"]
        return ("len", frozenset({a, b}))
    if t == "perpendicular_line_plane":
        from .factbase import _line
        line = _line(*goal["line"])
        plane_pts = list(goal["plane_through_points"])
        pid = facts.plane_id_containing(*plane_pts)
        if pid is None:
            return None
        return ("lpp", line, pid)
    if t == "distance_point_to_plane":
        plane_pts = list(goal["plane_through_points"])
        pid = facts.plane_id_containing(*plane_pts)
        if pid is None:
            return None
        return ("dpp", goal["point"], pid)
    if t == "distance_point_to_line":
        return ("dpl", goal["point"], tuple(sorted(goal["line"])))
    if t == "area_value":
        tri = goal["triangle"]
        return ("area", frozenset(tri))
    if t == "perpendicular_lines":
        from .factbase import _line
        L1 = _line(*goal["line1"])
        L2 = _line(*goal["line2"])
        L1, L2 = tuple(sorted([L1, L2]))
        return ("perp", L1, L2)
    if t == "perpendicular_planes":
        plane1_pts = list(goal["plane1_through_points"])
        plane2_pts = list(goal["plane2_through_points"])
        pid1 = facts.plane_id_containing(*plane1_pts)
        pid2 = facts.plane_id_containing(*plane2_pts)
        if pid1 is None or pid2 is None:
            return None
        return ("pp_perp", min(pid1, pid2), max(pid1, pid2))
    if t == "parallel_planes":
        plane1_pts = list(goal["plane1_through_points"])
        plane2_pts = list(goal["plane2_through_points"])
        pid1 = facts.plane_id_containing(*plane1_pts)
        pid2 = facts.plane_id_containing(*plane2_pts)
        if pid1 is None or pid2 is None:
            return None
        return ("pp_par", min(pid1, pid2), max(pid1, pid2))
    if t == "angle_between_lines_sine":
        line1 = list(goal["line1"])
        line2 = list(goal["line2"])
        from .factbase import _line as _ln
        l1 = _ln(*line1)
        l2 = _ln(*line2)
        l2a, l2b = l2
        for L in _parallel_class(facts, l1):
            P, Q = L
            for (V, Other_L) in ((P, Q), (Q, P)):
                if not _point_on_line(facts, V, l2a, l2b):
                    continue
                for R2 in (l2a, l2b):
                    if R2 == V:
                        continue
                    key = ("sine", V, frozenset({Other_L, R2}))
                    if key in facts.fact_origins:
                        return key
        return None
    # dihedral_angle, concurrent_lines — computed at goal-check time;
    # no single fact key — back-trace returns full trace.
    return None


def back_trace(trace: list[dict], facts: FactBase, goal_key) -> list[dict]:
    """Return the pruned trace: only steps reachable backward from the goal fact."""
    if goal_key is None:
        return trace

    step_by_num = {e["step"]: e for e in trace}

    def _ancestors(fkey, visited):
        origin = facts.fact_origins.get(fkey)
        if origin is None or origin == "given":
            return set()
        if not isinstance(origin, int):
            return set()
        if origin in visited:
            return set()
        visited.add(origin)
        entry = step_by_num.get(origin)
        if entry is None:
            return set()
        result = {origin}
        for rkey in entry.get("_reads", []):
            result |= _ancestors(rkey, visited)
        return result

    relevant = _ancestors(goal_key, set())
    return [e for e in trace if e["step"] in relevant]


def strip_internal(trace: list[dict]) -> list[dict]:
    """Remove internal-only keys (starting with _) for JSON output."""
    return [{k: v for k, v in e.items() if not k.startswith("_")}
            for e in trace]
