"""Pick exemplar baseballs automatically: pooled candidates that (a) the verifier is most
sure about and (b) were proposed by the tight-box detector at several zoom levels."""
import argparse

import numpy as np

from common import contact_sheet, load_image, load_json, save_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--score", default="outputs/scores/q3vl_mc.json")
    ap.add_argument("--prefix", default="x1_rex_det")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="outputs/seeds.json")
    a = ap.parse_args()
    P = load_json(a.pool)
    s = np.asarray(load_json(a.score)["score"])
    votes = np.array([sum(x.startswith(a.prefix) for x in ss) for ss in P["sources"]])
    B = np.asarray(P["boxes"])
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    rank = s + 0.01 * votes + 0.001 * side          # sure, multi-zoom, large (= sharp)
    idx = np.argsort(-rank)[: a.n]
    save_json(dict(boxes=B[idx].tolist(), score=rank[idx].tolist(), index=idx.tolist()), a.out)
    contact_sheet(load_image(a.image), B[idx].tolist(), [f"{s[i]:.2f}" for i in idx],
                  a.out.replace(".json", ".png"), cell=96, cols=a.n)
    print("seeds:", idx.tolist())
