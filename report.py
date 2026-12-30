"""Pooled pixel and tile metrics. File-level wins handle repeated slices within stacks."""

import pandas as pd, sys

d = pd.read_csv(sys.argv[1])
assert (
    len(d) == 32 * 3 * 3 * 4
    and not d.duplicated(["file", "center", "gap", "method"]).any()
)


def report(g):
    m = g.groupby("method")[["actual", "proposed", "known", "tp", "unknown"]].sum()
    print(
        m.assign(
            dice=2 * m.tp / (m.actual + m.proposed),
            precision=m.tp / m.proposed,
            recall=m.tp / m.actual,
            errors=m.actual + m.proposed - 2 * m.tp,
        )
        .round(6)
        .to_string()
    )
    a = g[g.method == "blend"]
    e = (a.actual + a.proposed - 2 * a.tp).sum()
    s = a[["disagreement", "density", "change"]].sum().astype(int)
    print(
        "Tiles selected",
        a.selected.sum(),
        "of",
        a.tiles.sum(),
        "error counts and fractions within selection",
    )
    print(pd.DataFrame({"count": s, "fraction": s / e}).round(5).to_string())


for gap, g in d.groupby("gap"):
    print(gap)
    report(g)
print("All")
report(d)
a = d.groupby(["method", "file"]).sum(numeric_only=True)
b = (2 * a.tp / (a.actual + a.proposed)).unstack(0)
print(b.round(5).to_string())
print("Files with higher Dice than fb35", (b.blend > b.fb35).sum())
print("Nonempty references", len(d[(d.method == "blend") & (d.known > 0)]))
print("Median seconds", d.seconds.median())
