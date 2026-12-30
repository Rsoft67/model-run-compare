"""Plant known causes in invented runs and count how many the tool names."""

import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from runcompare import compare  # noqa: E402

COLUMNS = {
    "currency": (["CHF", "EUR", "USD", "GBP", "JPY"], [0.3, 0.25, 0.25, 0.12, 0.08]),
    "lob": (["property", "motor", "marine", "liability", "engineering"], [0.35, 0.25, 0.1, 0.2, 0.1]),
    "country": (["CH", "DE", "US", "FR", "GB", "JP", "IT"], [0.25, 0.2, 0.2, 0.12, 0.1, 0.08, 0.05]),
}
KINDS = ["rate", "sign", "thousands", "cap", "dropped"]


def portfolio(rng, n=10_000):
    data = {"id": np.arange(n)}
    for name, (items, weights) in COLUMNS.items():
        data[name] = rng.choice(items, n, p=weights)
    return pd.DataFrame({**data, "loss": rng.lognormal(10, 1.5, n)})


def plant(rng, new, kind):
    column = "currency" if kind == "rate" else rng.choice(["lob", "country"])
    item = rng.choice(new[column].unique())
    inside = new[column] == item
    if kind == "dropped":
        return new[~inside], (kind, column, item)
    amount = new.loc[inside, "loss"]
    if kind == "rate":
        new.loc[inside, "loss"] = amount * (1 + rng.choice([-1, 1]) * rng.uniform(0.002, 0.05))
    elif kind == "sign":
        new.loc[inside, "loss"] = -amount
    elif kind == "thousands":
        new.loc[inside, "loss"] = amount / 1000
    else:
        new.loc[inside, "loss"] = amount.clip(upper=float(np.quantile(amount, rng.uniform(0.85, 0.98))))
    return new, (kind, column, item)


def main(trials=300):
    rng = np.random.default_rng(7)
    planted, found, wrong, exact, left = Counter(), Counter(), 0, defaultdict(list), []
    named = {"rate": "factor", "sign": "factor", "thousands": "factor", "cap": "cap", "dropped": "dropped"}
    flagged, start = [], time.time()
    for _ in range(trials):
        old = portfolio(rng)
        new, truth = old.copy(), []
        size = int(rng.integers(1, 4))
        for kind in rng.choice(KINDS, size, replace=False):
            new, cause = plant(rng, new, kind)
            truth.append(cause)
        new = new.sample(frac=1, random_state=int(rng.integers(1e9)))
        new["loss"] = new["loss"].astype("float32")
        report = compare(old, new, ["id"], "loss", list(COLUMNS))
        said = {(c.kind, c.column, c.value) for c in report.causes}
        expected = {(named[k], c, v) for k, c, v in truth}
        for (kind, c, v) in truth:
            planted[size, kind] += 1
            found[size, kind] += (named[kind], c, v) in said
        wrong += len(said - expected)
        exact[size].append(said == expected)
        flagged.append(float((old.loss.to_numpy() != new.set_index("id").loss.reindex(old.id).to_numpy()).mean()))
        left.append(len(report.unexplained))
    kinds = {k: round(100 * sum(found[s, k] for s in (1, 2, 3)) / sum(planted[s, k] for s in (1, 2, 3)), 1) for k in KINDS}
    result = {
        "trials": trials,
        "lines per run": 10_000,
        "lines that differ with a plain ==, %": round(100 * float(np.mean(flagged)), 1),
        "causes planted": sum(planted.values()),
        "causes named, %": round(100 * sum(found.values()) / sum(planted.values()), 1),
        "by kind, %": kinds,
        "wrong causes named": wrong,
        "exact list of causes, % by number planted": {s: round(100 * float(np.mean(v)), 1) for s, v in sorted(exact.items())},
        "lines left without a cause, mean": round(float(np.mean(left)), 1),
        "seconds per comparison": round((time.time() - start) / trials, 2),
    }
    print(json.dumps(result, indent=1))
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
