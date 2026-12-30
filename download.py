"""Only use after accepting Vesuvius Challenge data terms."""

import sys, csv, concurrent.futures, subprocess, re
from pathlib import Path


def get(item):
    row, k = item
    name = row["file"]
    if not re.fullmatch("sample_[0-9]{5}[.]tif", name) or k not in ("images", "labels"):
        raise ValueError(name)
    path = Path(sys.argv[1]) / k / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == int(row[k]):
        return
    url = (
        "https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle/"
        + k
        + "/"
        + name
    )
    buf = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--proto",
            "=https",
            "--max-filesize",
            "45000000",
            "--max-time",
            "150",
            "--retry",
            "2",
            url,
        ]
    )
    if len(buf) != int(row[k]):
        raise ValueError(name)
    with path.open("xb") as f:
        f.write(buf)
    print(k, name, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] != "--fetch":
        sys.exit(
            "See https://dl.ash2txt.org/LICENSE.txt first. python download.py folder --fetch"
        )
    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                get,
                [
                    (row, k)
                    for row in csv.DictReader(
                        open(Path(__file__).with_name("manifest.csv"))
                    )
                    for k in ("labels", "images")
                ],
            )
        )
