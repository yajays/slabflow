"""Draw a comparison from aggregate counts only."""

import pandas as pd
from pathlib import Path

root = Path(__file__).parent
d = pd.read_csv(root / "blind.csv")
a = d.groupby(["method", "file"]).sum(numeric_only=True)
b = (2 * a.tp / (a.actual + a.proposed)).unstack(0)
b["delta"] = b.blend - b.fb35
b = b.sort_values("delta", ascending=False)
s = [
    '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="640" viewBox="0 0 760 640">',
    '<rect width="760" height="640" fill="#fbfaf5"/>',
    '<g font-family="Arial,sans-serif" fill="#153442">',
]


def label(x, y, size, t, align="start"):
    s.append(
        f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}">{t}</text>'
    )


label(30, 35, 23, "One seed plane   /   Change in foreground Dice")
label(
    30,
    60,
    15,
    "SlabFlow compared with Farnebäck 35    •    32 stacks    •    4, 8 and 16 steps pooled",
)
for x in [170, 270, 370, 470, 570]:
    s.append(f'<path d="M{x} 95V610" stroke="#d8d8cc"/>')
    label(x, 88, 12, f"{(x-370)/5000:+.2f}", "middle")
label(690, 88, 12, "SlabFlow Dice", "end")
for i, (name, row) in enumerate(b.iterrows()):
    y = 100 + i * 16
    label(30, y + 9, 12, name[7:12])
    dx = row.delta * 5000
    color = "#00766a" if dx >= 0 else "#bb542d"
    s.append(
        f'<rect x="{370+min(dx,0):.2f}" y="{y}" width="{abs(dx):.2f}" height="10" fill="{color}"/>'
    )
    label(690, y + 9, 12, f"{row.blend:.4f}", "end")
s.append("</g></svg>")
(root / "comparison.svg").write_text("\n".join(s))
