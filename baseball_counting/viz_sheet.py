"""Contact sheet of candidates sorted by a verifier score (for qualitative error analysis)."""
import argparse

import numpy as np

from common import contact_sheet, load_image, load_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--score", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=float, default=0.0)
    ap.add_argument("--hi", type=float, default=1.0)
    ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--cell", type=int, default=64)
    ap.add_argument("--cols", type=int, default=25)
    a = ap.parse_args()
    boxes = load_json(a.pool)["boxes"]
    s = np.asarray(load_json(a.score)["score"])
    idx = [i for i in np.argsort(-s) if a.lo <= s[i] <= a.hi]
    if len(idx) > a.max:  # evenly subsample across the score range
        idx = [idx[int(k)] for k in np.linspace(0, len(idx) - 1, a.max)]
    contact_sheet(load_image(a.image), [boxes[i] for i in idx], [f"{s[i]:.2f}" for i in idx],
                  a.out, cell=a.cell, cols=a.cols)
    print(len(idx), "crops ->", a.out)
