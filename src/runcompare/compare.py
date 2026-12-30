"""Match two runs line by line, then look for the few causes behind the gaps."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .causes import Cause

SHARE = 0.6  # a cause must explain at least this share of the lines of its group
MIN_LINES = 5  # and at least this number of lines


@dataclass
class Report:
    """Result of one comparison."""

    same: int
    rounding: int
    changed: int
    missing: int
    added: int
    duplicated: int
    causes: list[Cause] = field(default_factory=list)
    unexplained: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        """True when only rounding separates the two runs."""
        return not (self.changed or self.missing or self.added or self.duplicated)

    def __str__(self) -> str:
        head = (
            f"{self.same} equal, {self.rounding} rounding only, {self.changed} changed, "
            f"{self.missing} missing, {self.added} added, {self.duplicated} repeated"
        )
        body = [f"- {cause}" for cause in self.causes]
        if len(self.unexplained):
            body.append(f"- {len(self.unexplained)} lines without a common cause: look at them one by one")
        return "\n".join([head, *body])


def compare(
    old: pd.DataFrame,
    new: pd.DataFrame,
    keys: Sequence[str],
    value: str,
    groups: Sequence[str],
    tolerance: float = 1e-6,
) -> Report:
    """Compare ``value`` in two runs. Lines are matched on ``keys``, never on their order.

    ``groups`` are the columns a cause may follow (currency, line of business...).
    Two amounts closer than ``tolerance`` (relative) are called rounding.
    """
    keys = list(keys)
    for name, run in (("old", old), ("new", new)):
        absent = {*keys, value, *(groups if name == "old" else ())} - set(run.columns)
        if absent:
            raise ValueError(f"{name} run: missing column(s) {sorted(absent)}")
        if run[value].isna().any():
            raise ValueError(f"{name} run: empty amounts in {value!r}")
    if old.duplicated(keys).any():
        raise ValueError("old run: the keys do not identify one line")

    repeated = new.duplicated(keys)
    both = old.merge(
        new.loc[~repeated, [*keys, value]], on=keys, how="outer", suffixes=("_old", "_new"), indicator=True
    )
    missing = both[both["_merge"] == "left_only"]
    lines = both[both["_merge"] == "both"].copy()
    a, b = lines[f"{value}_old"].to_numpy(float), lines[f"{value}_new"].to_numpy(float)
    equal, close = a == b, _close(a, b, tolerance)

    causes = [
        *_dropped(old, missing, groups),
        *_common_causes(lines, value, groups, tolerance),
    ]
    left = lines[~_close(lines[f"{value}_old"].to_numpy(float), lines[f"{value}_new"].to_numpy(float), tolerance)]
    return Report(
        same=int(equal.sum()),
        rounding=int((close & ~equal).sum()),
        changed=int((~close).sum()),
        missing=len(missing),
        added=int((both["_merge"] == "right_only").sum()),
        duplicated=int(repeated.sum()),
        causes=causes,
        unexplained=left[[*keys, *groups]],
    )


def _close(a: np.ndarray, b: np.ndarray, tolerance: float) -> np.ndarray:
    return np.abs(a - b) <= tolerance * np.maximum(np.abs(a), np.abs(b))


def _groups(lines: pd.DataFrame, columns: Sequence[str]) -> Iterator[tuple[str | None, object, np.ndarray]]:
    yield None, None, np.ones(len(lines), bool)
    for column in columns:
        for item in lines[column].unique():
            yield column, item, (lines[column] == item).to_numpy()


def _dropped(old: pd.DataFrame, missing: pd.DataFrame, columns: Sequence[str]) -> Iterator[Cause]:
    for column in columns:
        total = old[column].value_counts()
        for item, count in missing[column].value_counts().items():
            if count == total[item] and count >= MIN_LINES:
                yield Cause("dropped", column, item, 0.0, int(count))


def _common_causes(lines: pd.DataFrame, value: str, columns: Sequence[str], tolerance: float) -> Iterator[Cause]:
    """Find the cause that explains the most lines, undo it on the old run, start again."""
    old_name, new_name = f"{value}_old", f"{value}_new"
    lines[old_name] = lines[old_name].astype(float)
    while True:
        a, b = lines[old_name].to_numpy(float), lines[new_name].to_numpy(float)
        open_ = ~_close(a, b, tolerance)
        best: tuple[int, Cause, np.ndarray] | None = None
        for column, item, inside in _groups(lines, columns):
            for cause, mask in _candidates(a, b, open_, inside, column, item, tolerance):
                if best is None or cause.lines > best[0]:
                    best = cause.lines, cause, mask
        if best is None:
            return
        _, cause, mask = best
        after = a.copy()
        after[mask] = np.minimum(a[mask], cause.amount) if cause.kind == "cap" else a[mask] * cause.amount
        if (~_close(after, b, tolerance)).sum() >= open_.sum():
            return
        lines[old_name] = after
        yield cause


def _candidates(a, b, open_, inside, column, item, tolerance) -> Iterator[tuple[Cause, np.ndarray]]:
    usable = inside & (a != 0)
    todo = usable & open_
    if todo.sum() < MIN_LINES:
        return
    factor = _most_common(b[todo] / a[todo])
    hit = todo & _close(a * factor, b, 5 * tolerance)
    if factor and hit.sum() >= max(MIN_LINES, SHARE * usable.sum()):
        yield Cause("factor", column, item, float(factor), int(hit.sum())), usable
    cap = _most_common(b[todo])
    cut = inside & (a > cap * (1 + tolerance))
    at_cap = cut & _close(b, np.full_like(b, cap), tolerance)
    if cap > 0 and at_cap.sum() >= max(MIN_LINES, 0.95 * cut.sum()):
        yield Cause("cap", column, item, float(cap), int(at_cap.sum())), inside


def _most_common(values: np.ndarray) -> float:
    """Centre of the densest run of nearly equal values."""
    values = np.sort(values)
    end = np.searchsorted(values, values + np.abs(values) * 1e-5, side="right")
    size = end - np.arange(len(values))
    first = int(size.argmax())
    return float(np.median(values[first : first + size[first]]))
