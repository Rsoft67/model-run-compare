"""Command line: ``runcompare old.csv new.csv --keys id --value loss --groups currency lob``."""

from __future__ import annotations

import argparse

import pandas as pd

from .compare import compare


def main(argv: list[str] | None = None) -> int:
    """Print the report; exit code 1 when the runs differ, so a pipeline can stop."""
    parser = argparse.ArgumentParser(prog="runcompare", description=__doc__)
    parser.add_argument("old")
    parser.add_argument("new")
    parser.add_argument("--keys", nargs="+", required=True)
    parser.add_argument("--value", required=True)
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args(argv)
    report = compare(
        pd.read_csv(args.old), pd.read_csv(args.new), args.keys, args.value, args.groups, args.tolerance
    )
    print(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
