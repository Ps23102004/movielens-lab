"""Convert GroupLens MovieLens 100K (u.data, u.item, u.genre) into the csv layout mlab.data reads.
Used only to evaluate on a dataset the models were never tuned on. Usage: python3 scripts/convert_ml100k.py data/ml-100k data/ml-100k-csv"""
import csv
import sys
from pathlib import Path


def convert(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    genres = [l.split("|")[0] for l in (src / "u.genre").read_text(encoding="latin-1").splitlines() if l.strip()]
    with open(src / "u.item", encoding="latin-1") as f, open(dst / "movies.csv", "w", newline="", encoding="utf-8") as o:
        w = csv.writer(o)
        w.writerow(["movieId", "title", "genres"])
        for line in f:
            p = line.rstrip("\n").split("|")
            flags = p[-len(genres):]
            g = [genres[i] for i, v in enumerate(flags) if v == "1" and genres[i] != "unknown"]
            w.writerow([p[0], p[1], "|".join(g) if g else "(no genres listed)"])
    with open(src / "u.data") as f, open(dst / "ratings.csv", "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["userId", "movieId", "rating", "timestamp"])
        for line in f:
            u, i, r, t = line.split()
            w.writerow([u, i, f"{float(r):.1f}", t])
    return dst


if __name__ == "__main__":
    print(convert(*sys.argv[1:3]))
