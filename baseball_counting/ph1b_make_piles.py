"""Phantom piles: a semi-synthetic test of the context model with known ground truth.

The scene model in h2_partial_id.py says: a white ball without visible stitching (W) is a
baseball if it lies among baseballs and a marble if it lies among other balls. To test
whether the estimator can recover that *through the real pipeline*, we paste small piles
whose composition we control:

  baseball pile : every member is a baseball; a share `hide` of them shows no stitching
                  (the same ball with its stitching inpainted away = seen from the plain side)
  marble pile   : members are decoys (other balls) and stitch-less white balls

Ground truth: all members of a baseball pile are baseballs, no member of a marble pile is.
The W members look identical in both kinds of pile, so only context can tell them apart.
"""
import argparse

import numpy as np
from PIL import Image

from common import load_image, load_json, save_json
from ph1_make_phantoms import ball_patch, pick_sources, remove_seams


def main(a):
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    P = load_json(a.pool)
    F = load_json(a.final)
    B = np.asarray(P["boxes"], float)
    ib, io, _ = pick_sources(P, load_json(a.q25), load_json(a.siglip), rgb, a.n_sources, a.min_side)
    blank_img = {int(i): remove_seams(img, B[i]) for i in ib}
    votes = np.asarray(F["all"]["votes"])
    keepc = (votes >= 1)
    centres = (B[keepc, :2] + B[keepc, 2:]) / 2            # objects that must stay visible
    occ = np.zeros((H, W), bool)
    for b in B[keepc]:
        occ[int(b[1]):int(np.ceil(b[3])) + 1, int(b[0]):int(np.ceil(b[2])) + 1] = True

    out = rgb.astype(float).copy()
    placed, piles = [], []
    kinds = ["baseball"] * a.n_baseball_piles + ["marble"] * a.n_marble_piles
    for pid, ptype in enumerate(kinds):
        s0 = float(rng.uniform(a.size_min, a.size_max))
        rows = [3, 3, 2] if a.members == 8 else [2, 3, 2]
        w_, h_ = 3 * s0 + 4, (len(rows) - 1) * 0.82 * s0 + s0 + 4
        for _ in range(20000):
            x0, y0 = rng.uniform(4, W - w_ - 4), rng.uniform(4, H - h_ - 4)
            inside = (centres[:, 0] > x0) & (centres[:, 0] < x0 + w_) & \
                (centres[:, 1] > y0) & (centres[:, 1] < y0 + h_)
            if inside.any() or occ[int(y0):int(y0 + h_), int(x0):int(x0 + w_)].mean() > 0.2:
                continue
            if any(abs(x0 - q[0]) < (w_ + q[2]) and abs(y0 - q[1]) < (h_ + q[3]) for q in piles):
                continue
            break
        else:
            continue
        piles.append((x0, y0, w_, h_))
        for ri, nrow in enumerate(rows):
            for ci in range(nrow):
                s = s0 * float(rng.uniform(0.9, 1.1))
                x = x0 + 2 + s0 / 2 + ci * 0.95 * s0 + (0.47 * s0 if nrow < 3 or ri % 2 else 0) \
                    + rng.uniform(-0.6, 0.6)
                y = y0 + 2 + s0 / 2 + ri * 0.82 * s0 + rng.uniform(-0.6, 0.6)
                if ptype == "baseball":
                    kind = "blank" if rng.random() < a.hide else "baseball"
                else:
                    kind = "blank" if rng.random() < a.white else "decoy"
                src = int(rng.choice(io if kind == "decoy" else ib))
                patch, alpha = ball_patch(blank_img[src] if kind == "blank" else img, B[src], s)
                n = patch.shape[0]
                px, py = int(round(x - n / 2)), int(round(y - n / 2))
                out[py:py + n, px:px + n] = (alpha[..., None] * patch +
                                             (1 - alpha[..., None]) * out[py:py + n, px:px + n])
                placed.append(dict(x=px + n / 2, y=py + n / 2, size=round(s, 2), kind=kind,
                                   context="pile", pile=pid, pile_type=ptype,
                                   truth_baseball=ptype == "baseball", source=src, visible=1.0))
    Image.fromarray(out.round().clip(0, 255).astype(np.uint8)).save(f"{a.out_dir}/{a.tag}.png")
    save_json(dict(boxes=[[p["x"] - p["size"] / 2, p["y"] - p["size"] / 2, p["x"] + p["size"] / 2,
                           p["y"] + p["size"] / 2] for p in placed]), f"{a.out_dir}/{a.tag}_boxes.json")
    save_json(dict(config=vars(a), phantoms=placed, n_piles=len(piles),
                   n_truth_baseball=sum(p["truth_baseball"] for p in placed)),
              f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] piles {len(piles)}/{len(kinds)}  phantoms {len(placed)}  "
          f"baseballs {sum(p['truth_baseball'] for p in placed)}  "
          f"W {sum(p['kind'] == 'blank' for p in placed)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--final", default="outputs/f1_fusion.json")
    ap.add_argument("--q25", default="outputs/scores/q25_mc.json")
    ap.add_argument("--siglip", default="outputs/scores/siglip.json")
    ap.add_argument("--n_baseball_piles", type=int, default=3)
    ap.add_argument("--n_marble_piles", type=int, default=3)
    ap.add_argument("--members", type=int, default=8)
    ap.add_argument("--hide", type=float, default=0.4, help="share of stitch-less members, baseball pile")
    ap.add_argument("--white", type=float, default=0.5, help="share of white members, marble pile")
    ap.add_argument("--n_sources", type=int, default=12)
    ap.add_argument("--min_side", type=float, default=15)
    ap.add_argument("--size_min", type=float, default=10)
    ap.add_argument("--size_max", type=float, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="pile0")
    ap.add_argument("--out_dir", default="outputs/phantom")
    main(ap.parse_args())
