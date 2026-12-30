"""Follow one observed surface mask through consecutive CT planes."""

import numpy as np
from scipy.ndimage import gaussian_filter as smooth, map_coordinates as sample
from PIL import Image
from pathlib import Path


def read(path, indices):
    with Image.open(path) as src:
        out = []
        for z in indices:
            src.seek(int(z))
            if src.mode != "L":
                raise ValueError("expected 8 bit grayscale pages")
            out.append(np.array(src))
    return np.stack(out)


def velocity(stack, mode="slab"):
    # Both variants use the same transport and differ only in the flow estimate.
    settings = {"lk": (0.75, 1.15, 1, 2.5, 0.04), "slab": (0.8, 2, 5, 11, 0.01)}
    sz, sx, t, r, reg = settings[mode]
    z, y, x = np.gradient(smooth(stack.astype(np.float32), (sz, sx, sx)))

    def avg(a):
        return smooth(a, (t, r, r))

    a, b, c, d, e = [avg(p * q) for p, q in [(y, y), (x, x), (y, x), (z, y), (z, x)]]
    trace = a + b
    ridge = 1 + reg * trace
    den = (a + ridge) * (b + ridge) - c * c
    u, v = (c * e - (b + ridge) * d) / den, (c * d - (a + ridge) * e) / den
    scale = np.maximum(1, np.hypot(u, v) / 3)
    return np.stack([u / scale, v / scale], axis=1)


def paths(stack, seed, mode):
    if (
        stack.ndim != 3
        or len(stack) < 2
        or min(stack.shape[1:]) < 8
        or seed.shape != stack.shape[1:]
        or stack.dtype != np.uint8
        or not np.isin(seed, [0, 1, 2]).all()
    ):
        raise ValueError("expected aligned grayscale CT planes and one 0/1/2 mask")

    def warp(m, coords):
        return np.array([sample(q, coords, order=1, mode="nearest") for q in m])

    if mode in ("fb15", "fb35"):
        import cv2

        cv2.setNumThreads(1)

        def backwards(last, first):
            xy = cv2.calcOpticalFlowFarneback(
                last, first, None, 0.5, 3, int(mode[2:]), 3, 5, 1.2, 0
            )
            return xy[:, :, ::-1].transpose(2, 0, 1)

        steps = (backwards(b, a) for a, b in zip(stack, stack[1:]))
    else:
        field = velocity(stack, mode)
        steps = (-0.5 * (v + warp(u, grid - v)) for u, v in zip(field, field[1:]))
    grid = np.indices(seed.shape, dtype=np.float32)
    displacement = np.zeros_like(grid)

    for step in steps:
        # Trace backwards by a trapezoidal step. Compose maps, never blur masks repeatedly.
        displacement = step + warp(displacement, grid + step)
        yield displacement


def label(seed, coords):
    vote = sample((seed == 1).astype("f"), coords, order=1, mode="constant")
    known = sample((seed != 2).astype("f"), coords, order=1, mode="constant")
    return np.where(known < 0.5, 2, vote >= 0.5 * known).astype("uint8")


def follow(stack, seed, mode="slab"):
    grid = np.indices(seed.shape, dtype=np.float32)
    return np.stack([label(seed, grid + d) for d in paths(stack, seed, mode)])


def tiles(mask, size=16):
    h, w = mask.shape
    padded = np.pad(mask, ((0, -h % size), (0, -w % size)))
    return padded.reshape(
        padded.shape[0] // size, size, padded.shape[1] // size, size
    ).sum((1, 3))


def priority(a, b):
    # Difference in foreground coverage, with foreground mass as tie breaker.
    return tiles((a == 1) ^ (b == 1)) * 1024 + tiles(a == 1) + tiles(b == 1)


def propose(stack, seed):
    grid = np.indices(seed.shape, dtype=np.float32)
    for a, b in zip(paths(stack, seed, "slab"), paths(stack, seed, "fb35")):
        slow = label(seed, grid + a)
        fast = label(seed, grid + b)
        blend = label(seed, grid + 0.6 * a + 0.4 * b)
        yield blend, priority(slow, fast), slow, fast


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ct")
    p.add_argument("labels")
    p.add_argument("start", type=int)
    p.add_argument("end", type=int)
    p.add_argument("output", type=Path)
    p.add_argument("--order", choices=["density", "disagreement"], default="density")
    a = p.parse_args()
    step = 1 if a.end > a.start else -1
    if min(a.start, a.end) < 0 or not 1 <= abs(a.end - a.start) <= 32:
        p.error("use 1 to 32 steps within the stack")
    import csv

    a.output.mkdir()
    seed = read(a.labels, [a.start])[0]
    pages = []
    with (a.output / "review.csv").open("x") as f:
        w = csv.writer(f)
        w.writerow(
            ["source_z", "rank", "x", "y", "disagree_pixels", "foreground_pixels"]
        )
        for i, (mask, rank, _, _) in enumerate(
            propose(read(a.ct, range(a.start, a.end + step, step)), seed), 1
        ):
            pages.append(Image.fromarray(mask))
            density = tiles(mask == 1)
            order = density if a.order == "density" else rank
            for n, j in enumerate(
                np.argsort(-order.ravel().astype(float), kind="stable"), 1
            ):
                y, x = divmod(int(j), rank.shape[1])
                w.writerow(
                    [
                        a.start + i * step,
                        n,
                        x * 16,
                        y * 16,
                        int(rank[y, x] // 1024),
                        int(density[y, x]),
                    ]
                )
    with (a.output / "proposal.tif").open("x+b") as f:
        pages[0].save(f, format="TIFF", save_all=True, append_images=pages[1:])
