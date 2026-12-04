"""Metamorphic test (software testing idea): mirroring the image must not change the count.

We have no ground truth, but we know a *relation* that a correct counter must satisfy:
count(image) == count(flip(image)), and the same balls must be found. Each model is run
on the original, the horizontally mirrored and the vertically mirrored image; detections
are mapped back and matched. Reported per model:
  - the three counts (they should be equal)
  - how many detections are stable (found in 3 / 2 / 1 of the views)
  - whether stability predicts correctness: share of stable vs. unstable detections that
    the final fusion accepted (the fusion never saw the mirrored runs).
"""
import argparse

import numpy as np

from common import load_json, save_json
from x2_pool import pool


def main(a):
    final = np.asarray(load_json(a.final)["boxes"], float)
    fc = (final[:, :2] + final[:, 2:]) / 2
    out = dict(config=vars(a))
    for name, paths in a.model:
        paths = paths.split(",")
        runs = [load_json(p)["boxes"] for p in paths]
        boxes = sum(runs, [])
        rid = np.concatenate([np.full(len(r), k) for k, r in enumerate(runs)])
        keep, owner = pool(boxes, np.ones(len(boxes)), 0.3, 0.6, 0.7)
        nviews = np.array([len(set(rid[owner == i])) for i in keep])
        B = np.asarray([boxes[i] for i in keep], float)
        c = (B[:, :2] + B[:, 2:]) / 2
        side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
        acc = np.linalg.norm(c[:, None] - fc[None], axis=2).min(1) <= 0.6 * np.maximum(side, 10)
        res = dict(counts=[len(r) for r in runs],
                   count_cv=round(float(np.std([len(r) for r in runs]) /
                                        np.mean([len(r) for r in runs])), 3),
                   union=len(keep),
                   stable={str(k): int((nviews == k).sum()) for k in (3, 2, 1)},
                   accepted_by_final={str(k): round(float(acc[nviews == k].mean()), 3)
                                      for k in (3, 2, 1) if (nviews == k).any()})
        out[name] = res
        print(name, res)
    save_json(out, f"{a.out_dir}/{a.tag}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs=2, action="append", required=True,
                    metavar=("NAME", "ORIG,HFLIP,VFLIP"))
    ap.add_argument("--final", default="outputs/f1_fusion.json")
    ap.add_argument("--tag", default="a2_metamorphic")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
