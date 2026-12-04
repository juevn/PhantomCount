"""Transplant test: does pasting change how the models respond?  (validity of phantoms)

Every phantom experiment assumes that a pasted ball is treated like a ball that was always
there. That can be tested without labels: copy *natural* objects of the clean image, at
their native size, to a free place, rerun the pipeline, and compare each sensor's response
to the copy with its response to the original. Objects are drawn at random from everything
with >= 2 pieces of evidence, so the test also covers the ambiguous ones. A response that
drops after the move is evidence the sensor relied on the surroundings (context), since the
pixels of the ball are the same.
"""
import argparse

import numpy as np
from PIL import Image

from common import load_image, load_json, save_json
from ph1_make_phantoms import ball_patch
from ph2_eval_phantoms import objects

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--final", default="outputs/f1_fusion.json")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--skip", type=int, default=0, help="skip the first SKIP shuffled objects")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="transplant0")
    ap.add_argument("--out_dir", default="outputs/phantom")
    a = ap.parse_args()
    rng = np.random.default_rng(0)                 # one fixed shuffle; images take disjoint slices
    img = load_image(a.image)
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    P, F = load_json(a.pool), load_json(a.final)
    obj, votes, veto, B = objects(P, F)
    side = (B[obj, 2:] - B[obj, :2]).max(1)
    obj = obj[(side >= 7) & (side <= 24)]
    obj = obj[rng.permutation(len(obj))][a.skip:a.skip + a.n]
    occ = np.zeros((H, W), bool)
    for b in B:
        if b[2] - b[0] <= 40 and b[3] - b[1] <= 40:
            occ[int(b[1]):int(np.ceil(b[3])) + 1, int(b[0]):int(np.ceil(b[2])) + 1] = True
    rng = np.random.default_rng(a.seed)
    out = rgb.astype(float).copy()
    placed = []
    for i in obj:
        s = float((B[i, 2:] - B[i, :2]).max())
        for _ in range(5000):
            x, y = rng.uniform(s, W - s), rng.uniform(s, H - s)
            yy, xx = np.mgrid[int(y - s / 2):int(y + s / 2) + 1, int(x - s / 2):int(x + s / 2) + 1]
            if occ[yy, xx].any():
                continue
            if any(np.hypot(x - p["x"], y - p["y"]) < (s + p["size"]) / 2 + 2 for p in placed):
                continue
            break
        else:
            continue
        patch, alpha = ball_patch(img, B[i], s)
        n = patch.shape[0]
        x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
        out[y0:y0 + n, x0:x0 + n] = (alpha[..., None] * patch +
                                     (1 - alpha[..., None]) * out[y0:y0 + n, x0:x0 + n])
        placed.append(dict(x=x0 + n / 2, y=y0 + n / 2, size=round(s, 2), kind="transplant",
                           context="free", source=int(i), source_box=B[i].tolist(),
                           source_votes=int(votes[i]), source_veto=bool(veto[i]), visible=1.0))
    Image.fromarray(out.round().clip(0, 255).astype(np.uint8)).save(f"{a.out_dir}/{a.tag}.png")
    save_json(dict(boxes=[[p["x"] - p["size"] / 2, p["y"] - p["size"] / 2, p["x"] + p["size"] / 2,
                           p["y"] + p["size"] / 2] for p in placed]), f"{a.out_dir}/{a.tag}_boxes.json")
    save_json(dict(config=vars(a), phantoms=placed), f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] transplanted {len(placed)} / {len(obj)}")
