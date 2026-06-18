"""Adapter: load a formalization, populate the fact base, run the engine."""

from __future__ import annotations

import copy
from itertools import combinations
import json
from pathlib import Path
import re

import sympy as sp

from .engine import (back_trace, goal_description, identify_goal_fact,
                     make_goal_check, saturate, strip_internal)
from .factbase import FactBase
from .shapes.cube import Cube
from .shapes.equilateral_triangle import EquilateralTriangle
from .shapes.parallelogram import Parallelogram
from .shapes.rectangle import Rectangle
from .shapes.rectangular_parallelepiped import RectangularParallelepiped
from .shapes.pyramid import Pyramid
from .shapes.regular_hexagonal_prism import RegularHexagonalPrism
from .shapes.rhombus import Rhombus
from .shapes.regular_quadrilateral_pyramid import RegularQuadrilateralPyramid
from .shapes.regular_triangular_prism import RegularTriangularPrism
from .shapes.right_trapezoid import RightTrapezoid
from .shapes.right_triangle import RightTriangle
from .shapes.tetrahedron import Tetrahedron


def load_problem(formalizations_path: Path, problem_id: int) -> dict:
    data = json.loads(formalizations_path.read_text())
    for entry in data:
        if entry["problem_id"] == problem_id:
            return entry
    raise KeyError(f"problem_id {problem_id} not found")


def populate_facts(problem: dict) -> FactBase:
    facts = FactBase()
    entities = problem["entities"]
    facts.register_points(entities.get("points", []))

    for solid in entities.get("solids", []):
        if solid["type"] == "cube":
            a = solid.get("edge_length")
            cube = Cube(solid["vertices"], a)
            cube.populate(facts)
            facts.shapes[f"cube_{''.join(cube.vertices)}"] = cube
        elif solid["type"] == "rectangular_parallelepiped":
            rp = RectangularParallelepiped(
                vertices=solid["vertices"],
                edge_lengths=solid.get("edge_lengths"),
            )
            rp.populate(facts)
            facts.shapes[f"rp_{''.join(rp.vertices)}"] = rp
        elif solid["type"] == "regular_triangular_prism":
            prism = RegularTriangularPrism(
                vertices=solid["vertices"],
                base_side=solid.get("base_side"),
                height=solid.get("height"),
            )
            prism.populate(facts)
            facts.shapes[f"prism_{''.join(prism.vertices)}"] = prism
            if "base_side" not in solid or "height" not in solid:
                for tri in (prism.bottom, prism.top):
                    etri = EquilateralTriangle(
                        vertices=tri,
                        side_length=prism.base_side,
                        in_plane=tri,
                    )
                    facts.shapes[f"etri_{''.join(etri.vertices)}"] = etri
                    etri.populate(facts)
        elif solid["type"] == "tetrahedron":
            tet = Tetrahedron(
                vertices=solid["vertices"],
                side_lengths=solid.get("side_lengths"),
                side=solid.get("side"),
                regular=solid.get("regular", False),
                orthocentric=solid.get("orthocentric", False),
            )
            tet.populate(facts)
            facts.shapes[f"tet_{''.join(tet.vertices)}"] = tet
        elif solid["type"] == "pyramid":
            pyr = Pyramid(vertices=solid["vertices"])
            pyr.populate(facts)
            facts.shapes[f"pyramid_{''.join(pyr.vertices)}"] = pyr
        elif solid["type"] == "regular_hexagonal_prism":
            hp = RegularHexagonalPrism(
                vertices=solid["vertices"],
                base_side=solid.get("base_side"),
                height=solid.get("height"),
            )
            hp.populate(facts)
            facts.shapes[f"hexprism_{''.join(hp.vertices)}"] = hp
        elif solid["type"] in ("right_prism", "right_triangular_prism"):
            from .shapes.right_triangular_prism import RightTriangularPrism
            if len(solid["vertices"]) != 6:
                raise NotImplementedError(
                    f"right_prism with {len(solid['vertices'])} vertices "
                    f"not yet supported")
            rtp = RightTriangularPrism(
                vertices=solid["vertices"],
                height=solid.get("height"),
            )
            rtp.populate(facts)
            facts.shapes[f"rtp_{''.join(rtp.vertices)}"] = rtp
        elif solid["type"] == "regular_quadrilateral_pyramid":
            pyr = RegularQuadrilateralPyramid(
                vertices=solid["vertices"],
                side=sp.sympify(solid["base_side"]),
                lateral=sp.sympify(solid["lateral"]) if "lateral" in solid else None,
                apex_to_center=sp.sympify(solid["apex_to_center"]) if "apex_to_center" in solid else None,
                center_vertex=solid.get("center_vertex"),
            )
            pyr.populate(facts)
            facts.shapes[f"pyr_{''.join(pyr.vertices)}"] = pyr
        else:
            raise NotImplementedError(f"solid type: {solid['type']}")

    for fig in entities.get("planar_figures", []):
        if fig["type"] == "right_trapezoid":
            trap = RightTrapezoid(
                vertices_cyclic=fig["vertices_cyclic"],
                right_angle_at=fig["right_angle_at"],
                parallel_sides=fig["parallel_sides"],
                side_lengths=fig["side_lengths"],
                in_plane=fig["in_plane"],
            )
            trap.populate(facts)
            facts.shapes[f"trap_{''.join(trap.vertices)}"] = trap
        elif fig["type"] == "right_triangle":
            rtri = RightTriangle(
                vertices=fig["vertices"],
                right_angle_at=fig["right_angle_at"],
                in_plane=fig["in_plane"],
                side_lengths=fig.get("side_lengths", {}),
                angle_tangents=fig.get("angle_tangents", {}),
            )
            rtri.populate(facts)
            facts.shapes[f"rtri_{''.join(rtri.vertices)}"] = rtri
        elif fig["type"] == "equilateral_triangle":
            etri = EquilateralTriangle(
                vertices=fig["vertices"],
                side_length=fig["side_length"],
                in_plane=fig["in_plane"],
            )
            etri.populate(facts)
            facts.shapes[f"etri_{''.join(etri.vertices)}"] = etri
        elif fig["type"] == "rectangle":
            rect = Rectangle(
                vertices_cyclic=fig["vertices_cyclic"],
                side_lengths=fig.get("side_lengths", {}),
                in_plane=fig.get("in_plane") or fig["vertices_cyclic"],
            )
            rect.populate(facts)
            facts.shapes[f"rect_{''.join(rect.vertices)}"] = rect
        elif fig["type"] == "parallelogram":
            para = Parallelogram(
                vertices_cyclic=fig["vertices_cyclic"],
                side_lengths=fig.get("side_lengths", {}),
                angle_A_degrees=fig.get("angle_A_degrees"),
                diagonal_lengths=fig.get("diagonal_lengths"),
                right_angle_at=fig.get("right_angle_at"),
                in_plane=fig.get("in_plane"),
            )
            para.populate(facts)
            facts.shapes[f"para_{''.join(para.vertices)}"] = para
        elif fig["type"] == "rhombus":
            rho = Rhombus(
                vertices_cyclic=fig["vertices_cyclic"],
                side_length=fig.get("side_length"),
                side_lengths=fig.get("side_lengths"),
                angle_A_degrees=fig.get("angle_A_degrees"),
                diagonal_lengths=fig.get("diagonal_lengths"),
                in_plane=fig.get("in_plane"),
            )
            rho.populate(facts)
            facts.shapes[f"rho_{''.join(rho.vertices)}"] = rho
        elif fig["type"] == "square":
            s = (sp.Symbol("s", positive=True)
                 if fig.get("side_length") is None
                 else sp.sympify(fig["side_length"]))
            v = fig["vertices_cyclic"]
            rect = Rectangle(
                vertices_cyclic=v,
                side_lengths={f"{v[0]}{v[1]}": s, f"{v[1]}{v[2]}": s,
                              f"{v[2]}{v[3]}": s, f"{v[3]}{v[0]}": s},
                in_plane=fig.get("in_plane") or v,
            )
            rect.populate(facts)
            facts.shapes[f"sq_{''.join(rect.vertices)}"] = rect
        elif fig["type"] == "regular_hexagon":
            from .shapes.regular_hexagon import RegularHexagon
            hex_fig = RegularHexagon(
                vertices_cyclic=fig["vertices_cyclic"],
                side_length=fig.get("side_length"),
                in_plane=fig.get("in_plane"),
            )
            hex_fig.populate(facts)
            facts.shapes[f"hex_{''.join(hex_fig.vertices)}"] = hex_fig
        else:
            raise NotImplementedError(f"planar figure type: {fig['type']}")

    for c in problem.get("constructions", []):
        if c.get("kind") == "segment_extension":
            _absorb_segment_extension(facts, c)
        elif c.get("kind") == "reflection_across_point":
            _absorb_reflection_across_point(facts, c)
        else:
            for clause in c["implies"]:
                _absorb_implies(facts, clause)

    goal = problem.get("goal", {})
    _register_goal_planes(facts, goal)
    return facts


def _register_goal_planes(facts: FactBase, goal: dict) -> None:
    """Pre-register any planes mentioned in the goal so plane_id_containing works."""
    t = goal.get("type", "")
    if t in ("perpendicular_line_plane", "distance_point_to_plane"):
        plane_pts = list(goal["plane_through_points"])
        name = "(" + "".join(plane_pts) + ")"
        facts.add_plane(name, plane_pts)
    elif t == "dihedral_angle":
        for plane_pts in goal.get("planes_through_points", []):
            name = "(" + "".join(plane_pts) + ")"
            facts.add_plane(name, plane_pts)
    elif t in ("perpendicular_planes", "parallel_planes"):
        for key in ("plane1_through_points", "plane2_through_points"):
            plane_pts = list(goal.get(key, []))
            if plane_pts:
                name = "(" + "".join(plane_pts) + ")"
                facts.add_plane(name, plane_pts)
    elif t == "parallel_line_to_plane":
        plane_pts = list(goal.get("plane_through_points", []))
        if plane_pts:
            name = "(" + "".join(plane_pts) + ")"
            facts.add_plane(name, plane_pts)


def _absorb_reflection_across_point(facts: FactBase, c: dict) -> None:
    """reflection_across_point: P is the reflection of X over O.
    Implies: O = midpoint of XP, |OP| = |OX|, X,O,P collinear.
    Keys: point (=P), of_point (=X), over (=O), optional length.
    """
    P = c["point"]
    X = c["of_point"]
    O = c["over"]
    facts.add_midpoint(O, X, P, given=True)
    facts.add_collinear([X, O, P])
    # Length facts: |OP| = |OX| — if |OX| is already in factbase, will be set later
    # Also: |XP| = 2|XO| — set by midpoint_halves_segment theorem


def _absorb_segment_extension(facts: FactBase, c: dict) -> None:
    """segment_extension: extend segment A→B beyond B to E with BE = given_length.
    Expands into: collinear(A, B, E), |BE| = value, B between A and E.
    The construction dict has keys: point (=E), from_segment ([A,B]),
    extension_length (sympy expr string).
    """
    E = c["point"]
    A, B = c["from_segment"]
    val = sp.sympify(c["extension_length"])
    facts.add_collinear([A, B, E])  # A, B, E in that order (B between A and E)
    facts.set_length(B, E, val)


def _seg_symbol_name(a: str, b: str) -> str:
    raw = f"L_{a}_{b}"
    return re.sub(r"[^0-9A-Za-z_]", "p", raw)


def _length_expr(facts: FactBase, segment) -> sp.Expr:
    a, b = segment
    known = facts.length(a, b)
    if known is not None:
        return known
    return sp.Symbol(_seg_symbol_name(a, b), positive=True)


def _parse_ratio_value(value) -> sp.Expr:
    if isinstance(value, (int, float)):
        return sp.sympify(value)
    text = str(value)
    if ":" in text:
        left, right = text.split(":", 1)
        return sp.simplify(sp.sympify(left) / sp.sympify(right))
    return sp.sympify(text)


def _known_length(facts: FactBase, segment):
    return facts.length(*segment)


def _try_set_equal_lengths(facts: FactBase, seg1, seg2) -> None:
    l1 = _known_length(facts, seg1)
    l2 = _known_length(facts, seg2)
    if l1 is not None and l2 is not None:
        if sp.simplify(l1 - l2) != 0:
            if l1.is_Symbol and l1 not in l2.free_symbols:
                facts.bind_length_symbol(l1, l2)
            elif l2.is_Symbol and l2 not in l1.free_symbols:
                facts.bind_length_symbol(l2, l1)
            else:
                raise ValueError(
                    f"conflicting equal_lengths for {seg1} and {seg2}: {l1} vs {l2}")
    elif l1 is not None:
        facts.set_length(*seg2, l1)
    elif l2 is not None:
        facts.set_length(*seg1, l2)
    facts.add_length_relation(_length_expr(facts, seg1), _length_expr(facts, seg2))


def _try_set_ratio(facts: FactBase, numerator, denominator, value) -> None:
    ratio = _parse_ratio_value(value)
    n_len = _known_length(facts, numerator)
    d_len = _known_length(facts, denominator)
    if n_len is not None and d_len is not None:
        if sp.simplify(n_len - ratio * d_len) != 0:
            raise ValueError(
                f"conflicting ratio for {numerator}/{denominator}: "
                f"{n_len} vs {ratio}*{d_len}")
    elif n_len is not None and ratio != 0:
        facts.set_length(*denominator, sp.simplify(n_len / ratio))
    elif d_len is not None:
        facts.set_length(*numerator, sp.simplify(ratio * d_len))
    facts.add_length_relation(
        _length_expr(facts, numerator),
        sp.simplify(ratio * _length_expr(facts, denominator)),
    )


def _solve_length_sum_if_possible(facts: FactBase, parts, total) -> None:
    known_parts = [_known_length(facts, part) for part in parts]
    total_len = _known_length(facts, total)
    missing = [idx for idx, length in enumerate(known_parts) if length is None]

    if total_len is None and not missing:
        facts.set_length(*total, sp.simplify(sum(known_parts)))
    elif total_len is not None and len(missing) == 1:
        known_sum = sum(length for length in known_parts if length is not None)
        facts.set_length(*parts[missing[0]], sp.simplify(total_len - known_sum))
    elif total_len is not None and len(missing) == 2 and len(parts) == 2:
        first, second = missing
        symbol = sp.Symbol(_seg_symbol_name(*parts[first]), positive=True)
        facts.set_length(*parts[first], symbol)
        facts.set_length(*parts[second], sp.simplify(total_len - symbol))

    lhs = sum(_length_expr(facts, part) for part in parts)
    facts.add_length_relation(lhs, _length_expr(facts, total))


def _absorb_point_on_segment(facts: FactBase, clause: dict) -> None:
    P = clause["point"]
    A, B = clause["segment"]
    facts.register_points((A, P, B))
    facts.add_collinear([A, P, B])
    _solve_length_sum_if_possible(facts, [(A, P), (P, B)], (A, B))

    position = clause.get("position")
    if position == "midpoint":
        facts.add_midpoint(P, A, B, given=True)
        whole = _known_length(facts, (A, B))
        if whole is not None:
            half = sp.simplify(whole / 2)
            facts.set_length(A, P, half)
            facts.set_length(P, B, half)
        _try_set_equal_lengths(facts, (A, P), (P, B))
    elif isinstance(position, dict):
        origin = position["from"]
        fraction = sp.sympify(position["fraction"])
        if origin == A:
            near, far = (A, P), (P, B)
        elif origin == B:
            near, far = (B, P), (P, A)
        else:
            raise ValueError(f"position.from must be one endpoint of {A}{B}: {origin}")
        whole = _known_length(facts, (A, B))
        if whole is not None:
            facts.set_length(*near, sp.simplify(fraction * whole))
            facts.set_length(*far, sp.simplify((1 - fraction) * whole))
        facts.add_length_relation(_length_expr(facts, near),
                                  sp.simplify(fraction * _length_expr(facts, (A, B))))

    if "ratio" in clause:
        whole = _known_length(facts, (A, B))
        ratio = _parse_ratio_value(clause["ratio"])
        if whole is not None:
            facts.set_length(A, P, sp.simplify(whole * ratio / (1 + ratio)))
            facts.set_length(P, B, sp.simplify(whole / (1 + ratio)))
        _try_set_ratio(facts, (A, P), (P, B), clause["ratio"])


def _absorb_point_on_line(facts: FactBase, clause: dict) -> None:
    P = clause["point"]
    line = clause["line"]
    facts.register_point(P)
    if isinstance(line, list) and len(line) == 2:
        A, B = line
        facts.add_collinear([A, P, B])
    elif isinstance(line, str):
        facts.add_point_on_named_line(P, line)
    else:
        raise ValueError(f"unsupported point_on_line line: {line}")


def _absorb_intersection_point(facts: FactBase, clause: dict) -> None:
    P = clause["point"]
    facts.register_point(P)
    if "lines" in clause:
        for line in clause["lines"]:
            if not isinstance(line, list) or len(line) != 2:
                raise ValueError(f"unsupported intersection line: {line}")
            A, B = line
            facts.add_collinear([A, P, B])
        return
    if "objects" not in clause:
        raise ValueError("intersection_point requires either lines or objects")
    for obj in clause["objects"]:
        _absorb_point_incidence(facts, P, obj)


def _absorb_point_incidence(facts: FactBase, point: str, obj) -> None:
    if isinstance(obj, list):
        if len(obj) == 2:
            A, B = obj
            facts.add_collinear([A, point, B])
        elif len(obj) >= 3:
            name = "(" + "".join(obj) + ")"
            pid = facts.add_plane(name, obj)
            facts.add_point_to_plane(pid, point)
        else:
            raise ValueError(f"unsupported incidence object: {obj}")
        return
    if isinstance(obj, str):
        facts.add_point_on_named_line(point, obj)
        return
    if isinstance(obj, dict):
        obj_type = obj["type"]
        if obj_type in {"line", "segment"}:
            A, B = obj["points"]
            facts.add_collinear([A, point, B])
        elif obj_type == "plane":
            plane_pts = obj["through"]
            name = "(" + "".join(plane_pts) + ")"
            pid = facts.add_plane(name, plane_pts)
            facts.add_point_to_plane(pid, point)
        else:
            raise ValueError(f"unsupported incidence object type: {obj_type}")
        return
    raise ValueError(f"unsupported incidence object: {obj}")


def _absorb_intersection_line_of_planes(facts: FactBase, clause: dict) -> None:
    line = clause["line"]
    planes = clause.get("planes")
    if planes is None:
        planes = [clause["plane1_through"], clause["plane2_through"]]
    if len(planes) != 2:
        raise ValueError(f"intersection_line_of_planes needs two planes: {planes}")

    plane_ids = []
    for plane_pts in planes:
        name = "(" + "".join(plane_pts) + ")"
        plane_ids.append(facts.add_plane(name, plane_pts))

    for pid in plane_ids:
        if isinstance(line, list) and len(line) == 2:
            facts.add_line_in_plane(tuple(line), pid)
        elif isinstance(line, str):
            facts.add_named_line_in_plane(line, pid)
        else:
            raise ValueError(f"unsupported intersection line: {line}")


def _absorb_equal_lengths(facts: FactBase, clause: dict) -> None:
    segments = clause["segments"]
    if len(segments) < 2:
        raise ValueError("equal_lengths requires at least two segments")
    for seg1, seg2 in combinations(segments, 2):
        _try_set_equal_lengths(facts, tuple(seg1), tuple(seg2))


def _absorb_ratio(facts: FactBase, clause: dict) -> None:
    if "segments" in clause:
        numerator, denominator = clause["segments"]
        value = clause["ratio"]
    else:
        numerator = clause["numerator"]
        denominator = clause["denominator"]
        value = clause["value"]
    _try_set_ratio(facts, tuple(numerator), tuple(denominator), value)


def _absorb_parallelogram(facts: FactBase, clause: dict) -> None:
    vertices = clause.get("vertices") or clause.get("vertices_cyclic")
    if vertices is None or len(vertices) != 4:
        raise ValueError(f"parallelogram needs four cyclic vertices: {vertices}")
    A, B, C, D = vertices
    facts.add_parallel((A, B), (D, C))
    facts.add_parallel((A, D), (B, C))
    _try_set_equal_lengths(facts, (A, B), (D, C))
    _try_set_equal_lengths(facts, (A, D), (B, C))


def _absorb_center_of_face(facts: FactBase, clause: dict) -> None:
    point = clause["point"]
    face = clause["face"]
    if len(face) != 4:
        raise ValueError(f"unsupported center_of_face arity: {len(face)}")
    A, B, C, D = face
    facts.add_midpoint(point, A, C, given=True)
    facts.add_midpoint(point, B, D, given=True)
    facts.add_collinear([A, point, C])
    facts.add_collinear([B, point, D])


def _absorb_length_sum_equals(facts: FactBase, clause: dict) -> None:
    parts = clause.get("parts") or clause.get("terms")
    total = clause.get("total") or clause.get("equals")
    if not parts or not total:
        raise ValueError("length_sum_equals requires parts/terms and total/equals")
    _solve_length_sum_if_possible(facts, [tuple(part) for part in parts], tuple(total))


def _absorb_length_relation(facts: FactBase, clause: dict) -> None:
    if {"lhs", "rhs", "op"}.issubset(clause):
        op = clause["op"]
        lhs = sp.sympify(clause["lhs"])
        rhs = sp.sympify(clause["rhs"])
        facts.add_length_relation(lhs, rhs, op)
        return

    relation = clause["relation"]
    op = next((candidate for candidate in ("=", "<", ">") if candidate in relation), None)
    if op is None:
        raise ValueError(f"length_relation missing supported operator: {relation}")
    lhs_text, rhs_text = relation.split(op, 1)

    locals_map = {}
    unknown_symbols = {}
    replacements = []
    for idx, segment in enumerate(clause.get("segments", [])):
        a, b = segment
        token = f"{a}{b}"
        known = facts.length(a, b)
        if known is None:
            symbol = sp.Symbol(f"L{idx}", positive=True)
            locals_map[str(symbol)] = symbol
            unknown_symbols[symbol] = tuple(segment)
            replacement = str(symbol)
        else:
            replacement = f"({sp.sstr(known)})"
        replacements.append((token, replacement))

    for token, replacement in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        lhs_text = lhs_text.replace(token, replacement)
        rhs_text = rhs_text.replace(token, replacement)

    lhs = sp.sympify(lhs_text, locals=locals_map)
    rhs = sp.sympify(rhs_text, locals=locals_map)
    facts.add_length_relation(lhs, rhs, op)

    if op == "=" and len(unknown_symbols) == 1:
        symbol, segment = next(iter(unknown_symbols.items()))
        solution = sp.solve(sp.Eq(lhs, rhs), symbol)
        if len(solution) == 1:
            facts.set_length(*segment, sp.simplify(solution[0]))


def _absorb_centroid(facts: FactBase, goal: dict) -> None:
    P = goal["point"]
    A, B, C = goal["triangle"]
    facts.add_centroid(P, (A, B, C))
    for apex, side1, side2 in ((A, B, C), (B, A, C), (C, A, B)):
        midpoint = _find_midpoint_of(facts, side1, side2)
        if midpoint is None:
            continue
        facts.add_collinear([apex, P, midpoint])
        median = facts.length(apex, midpoint)
        if median is not None:
            facts.set_length(apex, P, sp.simplify(sp.Rational(2, 3) * median))
            facts.set_length(P, midpoint, sp.simplify(sp.Rational(1, 3) * median))


def _find_midpoint_of(facts: FactBase, a, b):
    for M, segs in facts.midpoints.items():
        if frozenset({a, b}) in segs:
            return M
    return None


def _check_centroid(facts: FactBase, goal: dict) -> bool:
    P = goal["point"]
    tri = tuple(goal["triangle"])
    if facts.is_centroid(P, tri):
        return True
    for apex, side1, side2 in ((tri[0], tri[1], tri[2]),
                               (tri[1], tri[0], tri[2]),
                               (tri[2], tri[0], tri[1])):
        midpoint = _find_midpoint_of(facts, side1, side2)
        if midpoint is None or not facts.is_collinear(apex, P, midpoint):
            continue
        median = facts.length(apex, midpoint)
        ap = facts.length(apex, P)
        pm = facts.length(P, midpoint)
        if median is None or ap is None:
            continue
        if sp.simplify(ap - sp.Rational(2, 3) * median) == 0:
            return True
        if pm is not None and sp.simplify(ap - 2 * pm) == 0:
            return True
    return False


def _length_relation_exprs(facts: FactBase, goal: dict):
    relation = goal["relation"]
    op = next((candidate for candidate in ("=", "<", ">") if candidate in relation), None)
    if op is None:
        raise ValueError(f"length_relation missing supported operator: {relation}")
    lhs_text, rhs_text = relation.split(op, 1)
    replacements = []
    for idx, segment in enumerate(goal.get("segments", [])):
        a, b = segment
        token = f"{a}{b}"
        known = facts.length(a, b)
        replacement = (f"({sp.sstr(known)})" if known is not None
                       else f"L{idx}")
        replacements.append((token, replacement))
    for token, replacement in sorted(replacements, key=lambda item: len(item[0]), reverse=True):
        lhs_text = lhs_text.replace(token, replacement)
        rhs_text = rhs_text.replace(token, replacement)
    locals_map = {f"L{i}": sp.Symbol(f"L{i}", positive=True)
                  for i in range(len(goal.get("segments", [])))}
    return op, sp.sympify(lhs_text, locals=locals_map), sp.sympify(rhs_text, locals=locals_map)


def _check_length_relation(facts: FactBase, goal: dict) -> bool:
    op, lhs, rhs = _length_relation_exprs(facts, goal)
    if op == "=" and sp.simplify(lhs - rhs) == 0:
        return True
    normalized = (op, sp.simplify(lhs), sp.simplify(rhs))
    reversed_eq = (op, normalized[2], normalized[1])
    return normalized in facts.length_relations or (op == "=" and reversed_eq in facts.length_relations)


def _absorb_implies(facts: FactBase, clause: dict) -> None:
    t = clause["type"]
    if t == "collinear":
        facts.add_collinear(clause["points"])
    elif t == "perpendicular":
        facts.add_perp(tuple(clause["line1"]), tuple(clause["line2"]))
    elif t == "perpendicular_line_plane":
        line = tuple(clause["line"])
        plane_pts = list(clause["plane_through"])
        name = "(" + "".join(plane_pts) + ")"
        pid = facts.add_plane(name, plane_pts)
        facts.add_line_perp_plane(line, pid)
    elif t == "length":
        facts.set_length(*clause["segment"], clause["value"])
    elif t == "midpoint":
        M = clause["point"]
        a, b = clause["segment"]
        facts.add_midpoint(M, a, b, given=True)
        facts.add_collinear([a, M, b])
    elif t == "parallel":
        facts.add_parallel(tuple(clause["line1"]), tuple(clause["line2"]))
    elif t == "parallel_line":
        # Variant taking `line` + `line2` (one may be a named line). If
        # both are 2-point segments, treat like `parallel`. If one side is
        # a string-named line whose endpoints aren't fixed yet, skip — the
        # parallel can only propagate once concrete endpoints exist.
        l1 = clause["line"]
        l2 = clause.get("line2") or clause.get("line_2")
        if isinstance(l1, list) and isinstance(l2, list):
            facts.add_parallel(tuple(l1), tuple(l2))
    elif t == "right_angle":
        V, A, B = clause["at"], clause["ray1"], clause["ray2"]
        facts.add_right_angle(V, A, B)
        facts.add_perp((V, A), (V, B))
    elif t == "angle_degrees":
        A, V, B = clause["ray1"], clause["at"], clause["ray2"]
        facts.set_angle(A, V, B, sp.sympify(clause["degrees"]))
    elif t == "planes_perpendicular":
        p1_pts = list(clause["plane1_through"])
        p2_pts = list(clause["plane2_through"])
        n1 = "(" + "".join(p1_pts) + ")"
        n2 = "(" + "".join(p2_pts) + ")"
        pid1 = facts.add_plane(n1, p1_pts)
        pid2 = facts.add_plane(n2, p2_pts)
        facts.add_planes_perp(pid1, pid2)
    elif t == "planes_parallel":
        p1_pts = list(clause["plane1_through"])
        p2_pts = list(clause["plane2_through"])
        n1 = "(" + "".join(p1_pts) + ")"
        n2 = "(" + "".join(p2_pts) + ")"
        pid1 = facts.add_plane(n1, p1_pts)
        pid2 = facts.add_plane(n2, p2_pts)
        facts.add_planes_parallel(pid1, pid2)
    elif t == "point_in_plane":
        plane_pts = list(clause["plane_through"])
        name = "(" + "".join(plane_pts) + ")"
        pid = facts.add_plane(name, plane_pts)
        facts.add_point_to_plane(pid, clause["point"])
    elif t == "point_on_segment":
        _absorb_point_on_segment(facts, clause)
    elif t == "intersection_point":
        _absorb_intersection_point(facts, clause)
    elif t == "intersection_line_of_planes":
        _absorb_intersection_line_of_planes(facts, clause)
    elif t == "equal_lengths":
        _absorb_equal_lengths(facts, clause)
    elif t == "ratio":
        _absorb_ratio(facts, clause)
    elif t == "parallelogram":
        _absorb_parallelogram(facts, clause)
    elif t == "center_of_face":
        _absorb_center_of_face(facts, clause)
    elif t == "point_on_line":
        _absorb_point_on_line(facts, clause)
    elif t == "length_relation":
        _absorb_length_relation(facts, clause)
    elif t == "length_sum_equals":
        _absorb_length_sum_equals(facts, clause)
    elif t == "inequality_chain":
        # Strict inequalities (a > b > c > 0) don't propagate through the
        # synthetic factbase; record nothing.
        return
    elif t == "point_not_equal":
        # Distinctness assumption (e.g. P ≠ M, P ≠ N). The synthetic engine
        # treats distinct named points as already distinct.
        return
    elif t == "angle_measure":
        A, V, B = clause["angle"]
        deg = clause.get("expected_degrees", clause.get("value_degrees"))
        if deg is not None:
            facts.set_angle(A, V, B, sp.sympify(deg))
    elif t in ("dihedral_angle", "dihedral_angle_tangent",
                "angle_between_planes", "angle_line_plane"):
        # Asserting these as a hypothesis would require finding the
        # foot-of-perpendicular witness on the edge — out of reach for the
        # synthetic factbase. Record nothing (information loss) so the
        # construction doesn't crash. The engine will likely not be able
        # to derive consequences that depend on this assumption.
        return
    elif t == "regular_quadrilateral_pyramid":
        # Aux solid construction: register a regular quadrilateral pyramid
        # with given apex and base. If a base edge already has a length set
        # (e.g. the pyramid's base is the bottom face of a cube), use it as
        # the side; otherwise allocate a fresh symbol.
        from .shapes.regular_quadrilateral_pyramid import RegularQuadrilateralPyramid
        apex = clause["apex"]
        base = list(clause["base"])
        if len(base) != 4:
            raise ValueError("regular_quadrilateral_pyramid needs 4 base vertices")
        side = facts.length(base[0], base[1])
        if side is None:
            side = sp.Symbol("s_pyr", positive=True)
        pyr = RegularQuadrilateralPyramid(
            vertices=list(base) + [apex],
            side=side,
            lateral=clause.get("lateral"),
            apex_to_center=clause.get("apex_to_center"),
            center_vertex=clause.get("center_vertex"),
        )
        pyr.populate(facts)
        facts.shapes[f"pyr_{''.join(pyr.vertices)}"] = pyr
    elif t == "pairwise_perpendicular_lines":
        lines = [tuple(ln) for ln in clause["lines"]]
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                facts.add_perp(lines[i], lines[j])
    elif t == "concurrent_lines":
        # Lines all meet at some common point. Introduce a fresh witness
        # point that lies on each. The point is internal (name prefixed
        # with `_conc`) so it doesn't collide with named points in the
        # formalization.
        lines = clause["lines"]
        if not hasattr(facts, "_conc_counter"):
            facts._conc_counter = 0
        facts._conc_counter += 1
        W = f"_conc{facts._conc_counter}"
        facts.register_point(W)
        for line in lines:
            if not isinstance(line, list) or len(line) != 2:
                raise ValueError(f"concurrent_lines: bad line {line}")
            a, b = line
            facts.add_collinear([a, W, b])
    elif t in ("parallel_line_plane", "parallel_line_to_plane"):
        # Variant of `parallel`: a given line is parallel to a given plane.
        line = tuple(clause["line"])
        plane_pts = list(clause.get("plane_through") or clause["plane_through_points"])
        name = "(" + "".join(plane_pts) + ")"
        pid = facts.add_plane(name, plane_pts)
        facts.add_line_parallel_plane(line, pid)
    elif t == "orthogonal_projection_to_plane":
        # M is the foot of the perpendicular from `source` to a plane.
        # Equivalent facts: M lies in the plane and source-M ⊥ plane.
        plane_pts = list(clause["plane_through"])
        name = "(" + "".join(plane_pts) + ")"
        pid = facts.add_plane(name, plane_pts)
        facts.add_point_to_plane(pid, clause["point"])
        facts.add_line_perp_plane((clause["source"], clause["point"]), pid)
    else:
        raise NotImplementedError(f"implies type: {t}")


def _run_once(problem: dict, goal, check, max_iter: int,
              exclude_theorems=None):
    """Populate a fresh FactBase and saturate.

    Returns (facts, trace, proved, iterations, stuck_reason).
    stuck_reason is None unless a hard cap fired.
    """
    from .theorems import REGISTRY
    facts = populate_facts(problem)
    registry = REGISTRY
    if exclude_theorems:
        registry = [t for t in REGISTRY if t.name not in exclude_theorems]
    trace, proved, iterations, stuck_reason = saturate(
        facts, check, max_iter=max_iter, registry=registry)
    return facts, trace, proved, iterations, stuck_reason


def _is_composite_goal(goal: dict) -> bool:
    return goal.get("type") in {"iff", "conjunction"}


def _make_goal_check_ext(goal: dict):
    t = goal["type"]
    if t == "length_relation":
        return lambda facts: _check_length_relation(facts, goal)
    if t == "centroid":
        return lambda facts: _check_centroid(facts, goal)
    return make_goal_check(goal)


def _run_goal_on_facts(facts: FactBase, goal: dict, max_iter: int,
                       full: bool = False) -> dict:
    if _is_composite_goal(goal):
        return _run_composite_on_facts(facts, goal, max_iter, full=full)

    _register_goal_planes(facts, goal)
    check = _make_goal_check_ext(goal)
    trace, proved, iterations, stuck_reason = saturate(facts, check, max_iter=max_iter)
    goal_key = identify_goal_fact(goal, facts) if proved else None
    pruned = back_trace(trace, facts, goal_key) if proved else trace
    return {
        "facts": facts,
        "trace": trace,
        "pruned_trace": trace if full else pruned,
        "proved": proved,
        "iterations": iterations,
        "stuck_reason": stuck_reason,
    }


def _run_composite_on_facts(facts: FactBase, goal: dict, max_iter: int,
                            full: bool = False) -> dict:
    t = goal["type"]
    if t == "conjunction":
        subgoals = list(goal.get("goals", []))
        if not subgoals:
            raise ValueError("conjunction requires at least one subgoal")
        combined = []
        all_proved = True
        total_iterations = 0
        stuck_reason = None
        for idx, subgoal in enumerate(subgoals, start=1):
            desc = _goal_description_ext(subgoal)
            combined.append(_trace_header(
                f"=== conjunction subgoal {idx}/{len(subgoals)}: {desc} ==="))
            subfacts = copy.deepcopy(facts)
            result = _run_goal_on_facts(subfacts, subgoal, max_iter, full=full)
            total_iterations += result["iterations"]
            combined.extend(result["pruned_trace"])
            if not result["proved"]:
                all_proved = False
                stuck_reason = result["stuck_reason"] or f"subgoal {idx} not proved"
                break
        return {
            "facts": facts,
            "trace": combined,
            "pruned_trace": combined,
            "proved": all_proved,
            "iterations": total_iterations,
            "stuck_reason": None if all_proved else stuck_reason,
        }

    if t == "iff":
        left = _normalize_iff_side(goal.get("left", goal.get("lhs")), "left")
        right = _normalize_iff_side(goal.get("right", goal.get("rhs")), "right")
        combined = []
        total_iterations = 0

        d1_facts = copy.deepcopy(facts)
        combined.append(_trace_header("=== iff direction 1: left => right ==="))
        combined.extend(_assert_hypotheses(d1_facts, left, "iff direction 1"))
        d1_goal = _as_goal_for_side(right)
        d1 = _run_goal_on_facts(d1_facts, d1_goal, max_iter, full=full)
        total_iterations += d1["iterations"]
        combined.extend(d1["pruned_trace"])
        if not d1["proved"]:
            return {
                "facts": facts,
                "trace": combined,
                "pruned_trace": combined,
                "proved": False,
                "iterations": total_iterations,
                "stuck_reason": d1["stuck_reason"] or "iff direction 1 not proved",
            }

        d2_facts = copy.deepcopy(facts)
        combined.append(_trace_header("=== iff direction 2: right => left ==="))
        combined.extend(_assert_hypotheses(d2_facts, right, "iff direction 2"))
        d2_goal = _as_goal_for_side(left)
        d2 = _run_goal_on_facts(d2_facts, d2_goal, max_iter, full=full)
        total_iterations += d2["iterations"]
        combined.extend(d2["pruned_trace"])
        return {
            "facts": facts,
            "trace": combined,
            "pruned_trace": combined,
            "proved": d2["proved"],
            "iterations": total_iterations,
            "stuck_reason": None if d2["proved"] else (
                d2["stuck_reason"] or "iff direction 2 not proved"),
        }

    raise NotImplementedError(f"composite goal type {t}")


def _normalize_iff_side(side, label: str) -> list[dict]:
    if side is None:
        raise ValueError(f"iff {label} side is missing")
    if isinstance(side, list):
        if not side:
            raise ValueError(f"iff {label} side must not be empty")
        return side
    if isinstance(side, dict):
        return [side]
    raise ValueError(f"unsupported iff {label} side: {side}")


def _as_goal_for_side(side: list[dict]) -> dict:
    if len(side) == 1:
        return side[0]
    return {"type": "conjunction", "goals": side}


def _trace_header(text: str) -> dict:
    return {
        "step": 0,
        "iteration": 0,
        "theorem": "section",
        "inputs": {},
        "outputs": {},
        "text": text,
        "cite": "composite_goal",
    }


def _assert_hypotheses(facts: FactBase, goals: list[dict], label: str) -> list[dict]:
    trace = []
    for goal in goals:
        _assert_goal_as_hypothesis(facts, goal)
        trace.append({
            "step": 0,
            "iteration": 0,
            "theorem": "assumption",
            "inputs": {},
            "outputs": {},
            "text": f"Assume {_goal_description_ext(goal)} for {label}.",
            "cite": "assumption",
        })
    return trace


def _assert_goal_as_hypothesis(facts: FactBase, goal: dict) -> None:
    t = goal["type"]
    if t == "perpendicular_line_plane":
        plane_pts = list(goal["plane_through_points"])
        pid = facts.add_plane("(" + "".join(plane_pts) + ")", plane_pts)
        facts.add_line_perp_plane(tuple(goal["line"]), pid)
    elif t == "perpendicular_lines":
        facts.add_perp(tuple(goal["line1"]), tuple(goal["line2"]))
    elif t == "perpendicular_planes":
        p1 = list(goal["plane1_through_points"])
        p2 = list(goal["plane2_through_points"])
        pid1 = facts.add_plane("(" + "".join(p1) + ")", p1)
        pid2 = facts.add_plane("(" + "".join(p2) + ")", p2)
        facts.add_planes_perp(pid1, pid2)
    elif t == "parallel_planes":
        p1 = list(goal["plane1_through_points"])
        p2 = list(goal["plane2_through_points"])
        pid1 = facts.add_plane("(" + "".join(p1) + ")", p1)
        pid2 = facts.add_plane("(" + "".join(p2) + ")", p2)
        facts.add_planes_parallel(pid1, pid2)
    elif t == "length_value":
        facts.set_length(*goal["segment"], goal["expected_value"])
    elif t == "angle_measure":
        A, V, B = goal["angle"]
        facts.set_angle(A, V, B, goal["expected_degrees"])
    elif t == "distance_point_to_line":
        facts.set_distance_point_to_line(goal["point"], goal["line"], goal["expected_value"])
    elif t == "distance_point_to_plane":
        plane_pts = list(goal["plane_through_points"])
        pid = facts.add_plane("(" + "".join(plane_pts) + ")", plane_pts)
        facts.set_distance_point_to_plane(goal["point"], pid, goal["expected_value"])
    elif t == "area_value":
        facts.set_area(*goal["triangle"], goal["expected_value"])
    elif t == "length_relation":
        _absorb_length_relation(facts, goal)
    elif t == "centroid":
        _absorb_centroid(facts, goal)
    elif t == "conjunction":
        for subgoal in goal.get("goals", []):
            _assert_goal_as_hypothesis(facts, subgoal)
    elif t in ("dihedral_angle", "angle_between_planes",
                "dihedral_angle_tangent", "angle_line_plane",
                "parallel_lines", "parallel_line"):
        # No factbase representation to inject for these as a hypothesis:
        # the iff direction proceeds without the assumption and will
        # typically fail to derive the other side. Beats crashing.
        return
    elif t == "coplanar":
        pts = list(goal["points"])
        name = "(" + "".join(pts) + ")"
        facts.add_plane(name, pts)
    elif t == "point_on_one_of_lines":
        # Disjunctive assumption ("O lies on AC OR on BD"). The current
        # engine has no branch-and-merge; we'd need to run the iff
        # direction twice and OR the results. For now: no-op so the
        # iff doesn't crash. The direction is unlikely to succeed.
        return
    else:
        raise NotImplementedError(f"cannot assume goal type {t}")


def _goal_description_ext(goal: dict) -> str:
    t = goal.get("type")
    if t == "conjunction":
        return " and ".join(_goal_description_ext(g) for g in goal.get("goals", []))
    if t == "iff":
        left = _as_goal_for_side(_normalize_iff_side(goal.get("left", goal.get("lhs")), "left"))
        right = _as_goal_for_side(_normalize_iff_side(goal.get("right", goal.get("rhs")), "right"))
        return f"({_goal_description_ext(left)}) iff ({_goal_description_ext(right)})"
    if t == "length_relation":
        return goal["relation"]
    if t == "centroid":
        return f"{goal['point']} is the centroid of △{''.join(goal['triangle'])}"
    return goal_description(goal)


def solve(formalizations_path: Path, problem_id: int, verbose: bool = True,
          max_iter: int | None = None, full: bool = False) -> dict:
    from .engine import MAX_SATURATION_ITERATIONS
    if max_iter is None:
        max_iter = MAX_SATURATION_ITERATIONS

    problem = load_problem(formalizations_path, problem_id)
    goal = problem["goal"]
    description = _goal_description_ext(goal)

    if verbose:
        print(f"=== Solving problem {problem_id} ===")
        _print_setup(problem)
        print(f"Goal: {description}.")

    if _is_composite_goal(goal):
        result = _run_composite_on_facts(populate_facts(problem), goal, max_iter, full=full)
        facts = result["facts"]
        trace = result["trace"]
        pruned = result["pruned_trace"]
        proved = result["proved"]
        iterations = result["iterations"]
        stuck_reason = result["stuck_reason"]
    else:
        check = _make_goal_check_ext(goal)
        # Run full saturation
        facts, trace, proved, iterations, stuck_reason = _run_once(
            problem, goal, check, max_iter)

        # Prune the trace back to the goal-relevant steps
        goal_key = identify_goal_fact(goal, facts) if proved else None
        pruned = back_trace(trace, facts, goal_key) if proved else trace

        # Part B: if stewart_cevian appears in pruned trace, retry without it
        if proved and any(e["theorem"] == "stewart_cevian" for e in pruned):
            facts2, trace2, proved2, iters2, reason2 = _run_once(
                problem, goal, check, max_iter,
                exclude_theorems={"stewart_cevian"})
            if proved2:
                goal_key2 = identify_goal_fact(goal, facts2)
                pruned2 = back_trace(trace2, facts2, goal_key2)
                facts, trace, proved, iterations = facts2, trace2, proved2, iters2
                stuck_reason = reason2
                goal_key, pruned = goal_key2, pruned2

    display_trace = trace if full else pruned

    if verbose:
        print()
        print(f"--- Engine ran {iterations} iteration(s); "
              f"{len(trace)} total step(s), {len(pruned)} pruned ---")
        for entry in display_trace:
            print(f"  {entry['step']:3d}. [{entry['theorem']}] {entry['text']}")
        print()
        if proved:
            print(f"PROVED: {description}.")
            # Validate expected value if present in problem
            _check_expected(problem, facts)
        else:
            reason_str = f" ({stuck_reason})" if stuck_reason else ""
            print(f"STUCK{reason_str}: failed to derive {description}.")
            print(f"  Last {min(5, len(trace))} derivations:")
            for entry in trace[-5:]:
                print(f"    step {entry['step']}: [{entry['theorem']}] "
                      f"{entry['text']}")
            if facts.notes:
                print("  Engine notes:")
                for note in facts.notes[-10:]:
                    if isinstance(note, str):
                        print(f"    {note}")

    return {
        "problem_id": problem_id,
        "goal": description,
        "proved": proved,
        "stuck_reason": stuck_reason,
        "iterations": iterations,
        "trace": strip_internal(trace),
        "pruned_trace": strip_internal(pruned),
    }


def _check_expected(problem: dict, facts: FactBase) -> None:
    """Verify the expected value matches what was proved."""
    goal = problem.get("goal", {})
    t = goal.get("type")
    ev = goal.get("expected_value") or problem.get("expected_value")
    if ev is None:
        return

    from sympy import sympify, simplify
    ev_sym = sympify(str(ev))

    actual = None
    if t == "length_value":
        a, b = goal["segment"]
        actual = facts.length(a, b)
    elif t == "distance_point_to_plane":
        plane_pts = list(goal["plane_through_points"])
        pid = facts.plane_id_containing(*plane_pts)
        if pid is not None:
            actual = facts.distances_point_to_plane.get((goal["point"], pid))
    elif t == "distance_point_to_line":
        line = tuple(sorted(goal["line"]))
        actual = facts.distances_point_to_line.get((goal["point"], line))

    if t in ("angle_between_lines_sine", "angle_between_lines_cosine") and actual is None:
        from .engine import (_check_angle_between_lines_sine,
                             _check_angle_between_lines_cosine)
        line1 = goal["line1"]
        line2 = goal["line2"]
        ok = (_check_angle_between_lines_sine(facts, line1, line2, ev)
              if t == "angle_between_lines_sine"
              else _check_angle_between_lines_cosine(facts, line1, line2, ev))
        if ok:
            print(f"  ✓ expected value {ev} confirmed ({t}).")
        else:
            print(f"  FAILED: expected {ev} but goal handler returned False")
        return

    if actual is not None:
        free = {s.name: s for s in actual.free_symbols}
        target = sympify(str(ev_sym), locals=free)
        if simplify(actual - target) != 0:
            print(f"  FAILED: expected {ev} but proved {actual}")
        else:
            print(f"  ✓ expected value {ev} confirmed.")


def _print_setup(problem: dict) -> None:
    from .render import render
    ents = problem["entities"]
    if "solids" in ents:
        for s in ents["solids"]:
            verts = "".join(s["vertices"])
            if s["type"] == "cube":
                print(f"Setup: cube {verts} edge={s.get('edge_length', '?')}.")
            elif s["type"] == "regular_triangular_prism":
                print(f"Setup: regular_triangular_prism {verts} "
                      f"base_side={s.get('base_side','?')} height={s.get('height','?')}.")
            elif s["type"] == "tetrahedron":
                print(f"Setup: tetrahedron {verts}.")
            elif s["type"] == "regular_quadrilateral_pyramid":
                print(f"Setup: regular_quadrilateral_pyramid {verts} "
                      f"base_side={s.get('base_side','?')}.")
            else:
                el = s.get("edge_length", "(symbolic)")
                print(f"Setup: {s['type']} {verts} edge length {el}.")
    if "planar_figures" in ents:
        for f in ents["planar_figures"]:
            verts = "".join(f["vertices_cyclic"]) if "vertices_cyclic" in f else "".join(f["vertices"])
            sl = f.get("side_lengths", {})
            sides_str = ", ".join(f"|{k}| = {render(v)}" for k, v in sl.items())
            at = f.get("right_angle_at", "?")
            sl2 = f.get("side_length")
            if f["type"] == "equilateral_triangle":
                print(f"Setup: equilateral_triangle {verts} with side {sl2}.")
            elif f["type"] == "rectangle":
                print(f"Setup: rectangle {verts}"
                      + (f" with sides {sides_str}" if sides_str else "") + ".")
            else:
                print(f"Setup: {f['type']} {verts} (right angle at {at}"
                      + (f", sides {sides_str}" if sides_str else "") + ").")
    constructions = problem.get("constructions", [])
    if constructions:
        parts = []
        for c in constructions:
            if c.get("kind") == "segment_extension":
                parts.append(f"{c['point']} = extend {c['from_segment'][0]}{c['from_segment'][1]} by {c['extension_length']}")
            elif "point" in c:
                parts.append(f"{c['point']} = {c.get('definition', '?').rstrip('.')}")
            else:
                parts.append(f"[{c.get('kind', '?')}] {c.get('definition', json.dumps({k: v for k, v in c.items() if k != 'kind'}))}".rstrip('.'))
        print(f"Constructions: {'; '.join(parts)}.")
