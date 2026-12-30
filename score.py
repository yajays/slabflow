import pandas as pd, sys

df = pd.read_csv(sys.argv[1])


def metric(a):
    d = a.groupby("method")[["actual", "proposed", "tp", "known", "unknown"]].sum()
    print(
        d.assign(
            dice=2 * d.tp / (d.actual + d.proposed),
            precision=d.tp / d.proposed,
            recall=d.tp / d.actual,
            err=d.actual + d.proposed - 2 * d.tp,
        )
        .round(5)
        .to_string()
    )


for gap, g in df.groupby("gap"):
    print(gap)
    metric(g)
metric(df)
a = df.groupby(["method", "file"]).sum(numeric_only=True)
b = (2 * a.tp / (a.actual + a.proposed)).unstack(0)
print(b.round(5).to_string())
print((b.slab > b.fb35).sum(), df.groupby("method").seconds.median())
