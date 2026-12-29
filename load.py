from pathlib import Path
import csv
from itertools import groupby
import numpy as np

ROOT = Path(__file__).resolve().parent

def samples(split="train"):
    """Yield metadata, one native Bayer exposure and a linear RGB target."""
    assert split in ("train", "test")
    with (ROOT / "index.csv").open() as f:
        rows = (r for r in csv.DictReader(f) if r["file"].startswith(split + "/"))
        for name, group in groupby(rows, lambda r: r["file"]):
            with np.load(ROOT / name, allow_pickle=False) as z:
                for r in group:
                    raw = z[r["key"]].astype(np.float32)
                    black = float(r["black"])
                    linear = (raw - black) / (float(r["white"]) - black)
                    y, x = int(r["y"]), int(r["x"])
                    h, w = raw.shape[:2]
                    yy, xx = np.ogrid[:h, :w]
                    channel = 2 * ((yy + y) % 2) + ((xx + x) % 2)
                    bayer = linear[yy, xx, channel]
                    rgb = linear[..., [0, 1, 3]]
                    rgb[..., 1] = (linear[..., 1] + linear[..., 2]) / 2
                    yield r, bayer, rgb

if __name__ == "__main__":
    for split in ("train", "test"):
        row, mosaic, target = next(samples(split))
        print(split, row["file"], row["key"], mosaic.shape, target.shape)
