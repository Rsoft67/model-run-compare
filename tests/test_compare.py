import numpy as np
import pandas as pd
import pytest

from runcompare import compare
from runcompare.cli import main

ARGS = {"keys": ["id"], "value": "loss", "groups": ["currency", "lob", "country"]}


@pytest.fixture
def old():
    rng = np.random.default_rng(1)
    n = 3000
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "currency": rng.choice(["CHF", "EUR", "USD"], n),
            "lob": rng.choice(["property", "motor", "marine", "liability"], n),
            "country": rng.choice(["CH", "DE", "US", "FR"], n),
            "loss": rng.lognormal(10, 1.2, n),
        }
    )


def test_order_and_rounding_are_not_changes(old):
    new = old.sample(frac=1, random_state=2)
    new["loss"] = new["loss"].astype("float32")
    report = compare(old, new, **ARGS)
    assert report.ok and report.rounding > 0 and not report.causes


def test_one_factor(old):
    new = old.copy()
    new.loc[new.currency == "USD", "loss"] *= 1.013
    (cause,) = compare(old, new, **ARGS).causes
    assert (cause.kind, cause.column, cause.value) == ("factor", "currency", "USD")
    assert cause.amount == pytest.approx(1.013)


def test_two_causes_on_the_same_lines(old):
    new = old.copy()
    new.loc[new.currency == "USD", "loss"] *= 1.013
    new.loc[new.lob == "marine", "loss"] *= -1
    report = compare(old, new, **ARGS)
    assert {(c.column, c.value) for c in report.causes} == {("currency", "USD"), ("lob", "marine")}
    assert report.unexplained.empty


def test_cap(old):
    new = old.copy()
    motor = new.lob == "motor"
    new.loc[motor, "loss"] = new.loc[motor, "loss"].clip(upper=60_000)
    (cause,) = compare(old, new, **ARGS).causes
    assert (cause.kind, cause.value, cause.amount) == ("cap", "motor", 60_000)


def test_dropped_and_repeated(old):
    new = pd.concat([old[old.country != "FR"], old[old.country == "CH"].head(7)])
    report = compare(old, new, **ARGS)
    assert report.duplicated == 7
    assert [(c.kind, c.value) for c in report.causes] == [("dropped", "FR")]


def test_isolated_changes_stay_unexplained(old):
    new = old.copy()
    new.loc[[3, 40, 500], "loss"] += [10, 500, 77]
    report = compare(old, new, **ARGS)
    assert not report.causes and sorted(report.unexplained.id) == [3, 40, 500]


def test_bad_input(old):
    with pytest.raises(ValueError, match="missing column"):
        compare(old, old.drop(columns="loss"), **ARGS)
    with pytest.raises(ValueError, match="identify one line"):
        compare(pd.concat([old, old.head(1)]), old, **ARGS)


def test_command_line(old, tmp_path, capsys):
    a, b = tmp_path / "a.csv", tmp_path / "b.csv"
    old.to_csv(a, index=False)
    old.assign(loss=old.loss / 1000).to_csv(b, index=False)
    options = ["--keys", "id", "--value", "loss", "--groups", "currency", "lob"]
    assert main([str(a), str(a), *options]) == 0
    assert main([str(a), str(b), *options]) == 1
    assert "all lines: multiplied by 0.001" in capsys.readouterr().out
