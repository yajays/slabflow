from flow import Path, Image, read, follow
import csv, sys, time, concurrent.futures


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
        pred = {"copy": ([seed] * 16, 0)}
        for mode in ["lk", "fb15", "fb35", "slab"]:
            t = time.perf_counter()
            out = follow(stack, seed, mode)
            pred[mode] = (out, round(time.perf_counter() - t, 5))
        for gap in [4, 8, 16]:
            truth = read(lab, [idx[gap]])[0]
            valid = truth != 2
            for mode, (arr, elapsed) in pred.items():
                q = arr[gap - 1]
                rows.append(
                    [
                        name,
                        center,
                        direction,
                        gap,
                        mode,
                        valid.sum(),
                        (truth == 1).sum(),
                        ((q == 1) & valid).sum(),
                        ((q == 1) & (truth == 1)).sum(),
                        ((q == 2) & valid).sum(),
                        elapsed if gap == 16 else "",
                    ]
                )
    return rows


if __name__ == "__main__":
    files = [
        r["file"]
        for r in csv.DictReader(open(Path(__file__).with_name("manifest.csv")))
        if r["set"] == sys.argv[2]
    ]
    with concurrent.futures.ProcessPoolExecutor(4) as pool, open(sys.argv[3], "x") as f:
        w = csv.writer(f)
        w.writerow(
            "file center direction gap method known actual proposed tp unknown seconds".split()
        )
        for rows in pool.map(run, files):
            w.writerows(rows)
            f.flush()
