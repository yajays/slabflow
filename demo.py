"""Make a private side by side check at a selected slice. Never upload the output."""

from flow import read, propose, Image, np, tiles
import sys
from PIL import ImageDraw
from pathlib import Path

root = Path(sys.argv[1])
name = sys.argv[2]
z = int(sys.argv[3])
step = int(sys.argv[4])
gap = int(sys.argv[5])
if step not in (1, -1) or not 1 <= gap <= 16:
    raise ValueError("direction +/-1 and gap 1..16")
ct = read(root / "images" / name, [z + step * i for i in range(17)])
seed = read(root / "labels" / name, [z])[0]
blend, rank, slab, fb = list(propose(ct, seed))[gap - 1]
ref = read(root / "labels" / name, [z + gap * step])[0]
h, w = seed.shape
canvas = Image.new("RGB", (4 * w, h + 28))
draw = ImageDraw.Draw(canvas)
for i, (q, title) in enumerate(
    [(seed, "Copy"), (fb, "Farneback 35"), (blend, "SlabFlow"), (blend, "Review tiles")]
):
    rgb = np.repeat(ct[gap, :, :, None], 3, axis=2)
    rgb[ref == 2] //= 4
    rgb[(ref == 1) & (q != 1)] = [54, 213, 250]
    rgb[(ref == 0) & (q == 1)] = [255, 119, 36]
    rgb[(ref == 1) & (q == 1)] = [114, 220, 142]
    canvas.paste(Image.fromarray(rgb), (i * w, 28))
    draw.text((i * w + 6, 6), title)
for j in np.argsort(-tiles(blend == 1).ravel().astype(float), kind="stable")[
    : int(np.ceil(rank.size * 0.05))
]:
    y, x = divmod(int(j), rank.shape[1])
    draw.rectangle(
        (3 * w + x * 16, 28 + y * 16, 3 * w + x * 16 + 15, 28 + y * 16 + 15),
        outline="yellow",
    )
with open(sys.argv[6], "xb") as f:
    canvas.save(f, format="PNG")
