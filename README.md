# runcompare

You change one thing in a risk model (a library version, a rewrite from R to Python, a new exchange rate) and every line of the output moves a little. Which differences are only rounding, and which ones have a cause?

`runcompare` matches two runs on their keys, sets rounding aside, and names the few causes behind the rest:

```
1984 equal, 0 rounding only, 1016 changed, 0 missing, 0 added, 0 repeated
- currency = USD: multiplied by 1.013 on 1016 lines
```


## Use

```
pip install -e .[test]
pytest
runcompare old.csv new.csv --keys id --value loss --groups currency lob country
```

The exit code is 1 when the runs differ beyond rounding, so a pipeline can stop on it. In Python: `from runcompare import compare`.

## How it works

1. Lines are matched on the keys, never on their order. Missing, added and repeated lines are counted.
2. Two amounts closer than a relative tolerance (1e-6 by default) are called rounding.
3. For each value of each group column, the tool looks for one common factor or one common ceiling. It keeps the cause that explains the most lines, undoes it, and starts again. This is how it separates two causes that touch the same lines.
4. What has no common cause is listed line by line.

## Measured on 300 invented comparisons

`python trial.py` builds 300 pairs of runs of 10,000 lines, with 1 to 3 planted causes, a shuffled order and amounts stored in single precision. Results in `results.json`:

| | |
|---|---|
| lines that differ with a plain `==` | 100 % |
| planted causes named (621) | 95.7 % |
| wrong causes named | 0 |
| complete list, 1 / 2 / 3 causes planted | 100 % / 93.8 % / 81.2 % |
| wrong ceilings found with their group | 81.0 % |

The missed causes are mostly ceilings on lines that another change also touches.

## Limits

- The data are invented and the causes are simple: one factor, one ceiling or one group dropped, along one column. A real model can change in ways that follow none of these.
- A cause along two columns at once (USD and marine only) is listed as unexplained lines.
- One amount column per comparison.
