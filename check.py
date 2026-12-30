"""Blind evaluation of fixed fusion and 16x16 block ranking."""

from flow import Path, Image, read, propose, tiles, np
import csv, sys, time, concurrent.futures


def covered(errors, score, k):
    return errors.ravel()[
        np.argsort(-score.ravel().astype(float), kind="stable")[:k]
    ].sum()


def run(name):
    root = Path(sys.argv[1])
    ct = root / "images" / name
    lab = root / "labels" / name
    with Image.open(ct) as f:
        n = f.n_frames
    rows = []
    for center, direction in [(n // 4, 1), (n // 2, -1), (3 * n // 4, 1)]:
        idx = [center + i * direction for i in range(17)]
        stack = read(ct, idx)
        seed = read(lab, [center])[0]
        t = time.perf_counter()
        out = list(propose(stack, seed))
        elapsed = round(time.perf_counter() - t, 5)
        for gap in [4, 8, 16]:
            blend, rank, slab, fb = out[gap - 1]
            truth = read(lab, [idx[gap]])[0]
            valid = truth != 2
            target = truth == 1
            k = int(np.ceil(rank.size * 0.05))
            scores = [rank, tiles(blend == 1), tiles((blend == 1) ^ (seed == 1))]
            err = tiles(((blend == 1) != target) & valid)
            common = [
                name,
                center,
                direction,
                gap,
                valid.sum(),
                target.sum(),
                rank.size,
                k,
            ]
            for mode, q in [
                ("copy", seed),
                ("fb35", fb),
                ("slab", slab),
                ("blend", blend),
            ]:
                hit = ((q == 1) & target).sum()
                extras = (
                    [covered(err, s, k) for s in scores]
                    if mode == "blend"
                    else [""] * 3
                )
                rows.append(
                    common
                    + [
                        mode,
                        ((q == 1) & valid).sum(),
                        hit,
                        ((q == 2) & valid).sum(),
                        *extras,
                        elapsed if gap == 16 and mode == "blend" else "",
                    ]
                )
    return rows


if __name__ == "__main__":
    files = [
        r["file"]
        for r in csv.DictReader(open(Path(__file__).with_name("manifest.csv")))
        if r["set"] == "blind"
    ]
    with concurrent.futures.ProcessPoolExecutor(5) as pool, open(sys.argv[2], "x") as f:
        w = csv.writer(f)
        w.writerow(
            "file center direction gap known actual tiles selected method proposed tp unknown disagreement density change seconds".split()
        )
        for rows in pool.map(run, files):
            w.writerows(rows)
            f.flush()
