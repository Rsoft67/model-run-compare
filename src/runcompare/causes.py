"""The kinds of change the tool can recognise."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Cause:
    """One change that explains many lines at once.

    ``kind`` is ``factor``, ``cap`` or ``dropped``. ``column`` and ``value``
    say which lines it concerns; both are ``None`` when it concerns every line.
    """

    kind: str
    column: str | None
    value: object
    amount: float
    lines: int

    @property
    def where(self) -> str:
        """The group of lines, in words."""
        return "all lines" if self.column is None else f"{self.column} = {self.value}"

    def __str__(self) -> str:
        if self.kind == "dropped":
            return f"{self.where}: all {self.lines} lines are missing in the new run"
        if self.kind == "cap":
            return f"{self.where}: {self.lines} amounts are cut at {self.amount:,.2f}"
        if abs(self.amount + 1) < 1e-4:
            return f"{self.where}: the sign is reversed on {self.lines} lines"
        return f"{self.where}: multiplied by {self.amount:.6g} on {self.lines} lines"
