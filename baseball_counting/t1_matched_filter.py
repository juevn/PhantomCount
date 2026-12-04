"""Matched-filter template bank (signal detection / crowded-field astronomy idea).

In astronomy, stars in a crowded field are found by correlating the image with the
point-spread function; gravitational-wave searches correlate the signal with a *bank*
of templates. Here the "PSF" is the appearance of a baseball in this drawing:

  1. Templates are not hand-made: take the candidates the verifier is most sure about,
     normalise them to a fixed size, augment with rotations / mirrors (stitches have
     arbitrary orientation) and cluster them (k-means) -> a small template bank.
  2. Normalised cross-correlation (masked to the disc) of the up-scaled image with
     every template at several ball sizes; response = max over templates and sizes.
  3. Detection threshold is self-calibrated: the `pct`-th percentile of the response
     measured at the seed positions (i.e. "as strong as the weakest known baseballs").
  4. Peaks of the response map = detections. No learning, CPU only.
"""
import argparse
import time

import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from sklearn.cluster import KMeans

from common import draw_boxes, load_image, load_json, save_json


def main(a):
    img = load_image(a.image)
    rgb = np.asarray(img)
    W, H = img.size
    t0 = time.time()
    U = a.scale
    big = cv2.resize(rgb, None, fx=U, fy=U, interpolation=cv2.INTER_LANCZOS4).astype(np.float32)

    P = load_json(a.pool)
    B = np.asarray(P["boxes"], float)
    S = np.stack([np.asarray(load_json(f)["score"], float) for f in a.scores], 1)
    tight = np.array([any(s.startswith(a.tight_prefix) for s in ss) for ss in P["sources"]])
    seed = np.where((S.mean(1) >= a.pos_thr) & (S.min(1) >= a.pos_min) & tight)[0]
    T = a.tsize
    crops = []
    for i in seed:
        x0, y0, x1, y1 = B[i]
        cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) / 2 * a.pad
        c = img.crop((cx - r, cy - r, cx + r, cy + r)).resize((T, T))
        c = np.asarray(c, np.float32)
        for k in range(4):
            rot = np.rot90(c, k)
            crops += [rot, rot[:, ::-1]]
    X = np.stack(crops).reshape(len(crops), -1)
    km = KMeans(a.k, n_init=4, random_state=a.seed).fit(X)
    bank = km.cluster_centers_.reshape(a.k, T, T, 3).astype(np.float32)
    yy, xx = np.mgrid[0:T, 0:T]
    disc = (((xx - T / 2 + 0.5) ** 2 + (yy - T / 2 + 0.5) ** 2) <= (T / 2) ** 2).astype(np.float32)
    print(f"{len(seed)} seeds -> {len(crops)} augmented crops -> {a.k} templates")

    resp = np.full(big.shape[:2], -1.0, np.float32)
    size_map = np.zeros(big.shape[:2], np.float32)
    for d in a.diams:                      # ball diameter in original pixels
        t = int(round(d * a.pad * U))
        m = cv2.resize(disc, (t, t), interpolation=cv2.INTER_NEAREST)
        m3 = np.repeat(m[:, :, None], 3, 2)
        for tpl in bank:
            tp = cv2.resize(tpl, (t, t), interpolation=cv2.INTER_AREA)
            r = cv2.matchTemplate(big, tp, cv2.TM_CCOEFF_NORMED, mask=m3)
            r = np.nan_to_num(r, nan=-1.0, posinf=-1.0, neginf=-1.0)
            full = np.full(big.shape[:2], -1.0, np.float32)
            full[t // 2:t // 2 + r.shape[0], t // 2:t // 2 + r.shape[1]] = r
            upd = full > resp
            resp[upd] = full[upd]
            size_map[upd] = d
    # self-calibrated threshold from the seed positions
    sx = np.clip(((B[seed, 0] + B[seed, 2]) / 2 * U).astype(int), 0, big.shape[1] - 1)
    sy = np.clip(((B[seed, 1] + B[seed, 3]) / 2 * U).astype(int), 0, big.shape[0] - 1)
    win = int(2 * U)
    seed_resp = np.array([resp[max(0, y - win):y + win + 1, max(0, x - win):x + win + 1].max()
                          for x, y in zip(sx, sy)])
    thr = float(np.percentile(seed_resp, a.pct))
    md = int(a.min_dist * U)
    pk = (resp == maximum_filter(resp, size=2 * md + 1)) & (resp >= thr)
    py, px = np.where(pk)
    sc = resp[py, px]
    boxes = []
    for x, y in zip(px, py):
        r = size_map[y, x] / 2
        boxes.append([x / U - r, y / U - r, x / U + r, y / U + r])
    tag = a.tag
    draw_boxes(img, boxes, f"{a.out_dir}/{tag}.png", scale=3, numbers=False,
               title=f"{tag}: {len(boxes)} matched-filter detections (thr {thr:.2f})")
    cv2.imwrite(f"{a.out_dir}/{tag}_bank.png",
                cv2.cvtColor(np.hstack([cv2.resize(t, (96, 96)) for t in bank]).clip(0, 255)
                             .astype(np.uint8), cv2.COLOR_RGB2BGR))
    save_json(dict(config=vars(a), count=len(boxes), n_seeds=int(len(seed)), thr=thr,
                   seconds=round(time.time() - t0, 1), boxes=boxes, scores=sc.tolist(),
                   seed_response_pct={str(p): float(np.percentile(seed_resp, p))
                                      for p in (5, 10, 25, 50)},
                   source="matched_filter"), f"{a.out_dir}/{tag}.json")
    print(f"[{tag}] thr {thr:.3f} -> {len(boxes)} detections ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--tight_prefix", default="x1_rex_det")
    ap.add_argument("--pos_thr", type=float, default=0.85)
    ap.add_argument("--pos_min", type=float, default=0.7)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--tsize", type=int, default=32)
    ap.add_argument("--pad", type=float, default=1.1, help="template side / ball diameter")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--diams", type=float, nargs="+", default=[9, 11, 13, 15, 17, 20])
    ap.add_argument("--pct", type=float, default=10)
    ap.add_argument("--min_dist", type=float, default=4.0, help="peak spacing, original px")
    ap.add_argument("--tag", default="t1_matched")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
