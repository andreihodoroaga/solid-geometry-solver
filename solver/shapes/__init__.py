"""Structural shape modules. Each shape reads a declarative entity from
formalizations_OLM.json (or sibling formalization files) and emits structural
facts (lengths, right angles, parallelisms, plane memberships) into a
FactBase — no coordinates anywhere.
"""

from .cube import Cube
from .right_trapezoid import RightTrapezoid

__all__ = ["Cube", "RightTrapezoid"]
