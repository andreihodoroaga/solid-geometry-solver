"""Numbered natural-language proof builder."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ProofStep:
    text: str
    cite: str  # the named theorem / structural fact justifying the step


class ProofBuilder:
    def __init__(self) -> None:
        self.steps: list[ProofStep] = []

    def add(self, step_or_text, cite: str | None = None) -> None:
        if isinstance(step_or_text, ProofStep):
            self.steps.append(step_or_text)
        else:
            assert cite is not None
            self.steps.append(ProofStep(text=step_or_text, cite=cite))

    def render(self) -> str:
        lines = []
        for i, s in enumerate(self.steps, start=1):
            lines.append(f"  {i:2d}. {s.text}  [{s.cite}]")
        return "\n".join(lines)
