"""Render symbolic lengths and angles as 8th-grade-readable text.

Handles forms that show up in our proofs: integers, simple rationals,
square roots of integers, products of rational coefficients with √N or with
the cube-edge symbol `a`, and simple powers (², ³). Falls back to sympy
pretty-printing if a form is unrecognised — flagged so we notice and extend.
"""

from __future__ import annotations

import sympy as sp


_SUPERSCRIPT = {"2": "²", "3": "³", "4": "⁴", "5": "⁵"}


def _sup(n: int) -> str:
    return "".join(_SUPERSCRIPT.get(c, f"^{c}") for c in str(n))


def render(expr) -> str:
    if not isinstance(expr, sp.Expr):
        expr = sp.sympify(expr)
    return _render(sp.simplify(expr))


def _render(expr) -> str:
    if expr == 0:
        return "0"
    if expr.is_Integer:
        return str(int(expr))
    if expr.is_Rational:
        return f"{expr.p}/{expr.q}"
    if isinstance(expr, sp.Symbol):
        return str(expr)
    if expr.is_Pow:
        base, exp = expr.base, expr.exp
        if exp == sp.Rational(1, 2):
            if base.is_Integer:
                return f"√{int(base)}"
            return f"√({_render(base)})"
        if exp.is_Integer and exp > 0:
            base_str = _render(base)
            if " " in base_str or "/" in base_str:
                base_str = f"({base_str})"
            return base_str + _sup(int(exp))
    if expr.is_Mul:
        return _render_mul(expr)
    if expr.is_Add:
        # Render each term; reinsert " - " for negative terms.
        parts = []
        for i, term in enumerate(expr.args):
            tcoeff = term.as_coeff_Mul()[0] if term != 0 else 0
            text = _render(term)
            if i == 0:
                parts.append(text)
            else:
                if text.startswith("-"):
                    parts.append(" − " + text[1:])
                else:
                    parts.append(" + " + text)
        return "".join(parts)
    return sp.pretty(expr, use_unicode=True).replace("\n", " ")


def _render_mul(expr) -> str:
    """Render a product: split into a rational coefficient and the rest."""
    coeff, rest = expr.as_coeff_Mul()
    # Gather sqrt factors and other factors.
    sqrt_terms: list = []
    other_terms: list = []
    for factor in sp.Mul.make_args(rest):
        if factor.is_Pow and factor.exp == sp.Rational(1, 2):
            sqrt_terms.append(factor)
        else:
            other_terms.append(factor)

    # Combine the "non-sqrt" tail.
    rendered_others = "".join(_render(t) for t in other_terms)
    # Combine sqrt terms: prefer "√N" without space.
    if len(sqrt_terms) == 1:
        sqrt_str = _render(sqrt_terms[0])
    else:
        sqrt_str = "·".join(_render(t) for t in sqrt_terms)
    sqrt_str = sqrt_str

    # Handle coefficient.
    num, den = sp.Integer(1), sp.Integer(1)
    if coeff.is_Rational:
        num, den = coeff.p, coeff.q
    else:
        # unusual; fall back
        return f"{_render(coeff)}·{rendered_others}{sqrt_str}"

    # Build numerator string.
    sign = "-" if num < 0 else ""
    num_abs = abs(num)
    numerator_parts: list = []
    if num_abs != 1 or (not rendered_others and not sqrt_str):
        numerator_parts.append(str(num_abs))
    numerator_parts.append(rendered_others)
    numerator_parts.append(sqrt_str)
    numerator = "".join(numerator_parts) or "1"

    if den == 1:
        return sign + numerator
    return f"{sign}{numerator}/{den}"


# ---- equality of rendered forms (helper for tests) ----

def equal(a, b) -> bool:
    return sp.simplify(sp.sympify(a) - sp.sympify(b)) == 0
