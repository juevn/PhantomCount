"""Concept dose-response with a placebo: is it really the stitching that the verifier reads?

Blank phantoms differ from baseball phantoms by an inpainting edit. To attribute the drop of
the verifier to the *stitching* and not to the edit itself we need two controls:

  dose    : remove only a share d of the stitching (d = 0, 1/3, 2/3, 1)  -> dose-response
  placebo : apply the same inpainting to an equally large area that contains no stitching
            (the stitching mask rotated by 90 degrees, red pixels excluded)

Every variant of a ball is pasted at the same free position (paired design) and scored by
the crop verifier at the three crop sizes used in the pipeline. Verifier only: no detection.
"""
import argparse

import cv2
import numpy as np
from PIL import Image

from common import load_image, load_json, save_json
from ph1_make_phantoms import ball_patch, pick_sources
from v1_score import MC_Q, crop

VARIANTS = ["dose0", "dose0.33", "dose0.67", "dose1", "placebo"]


def masks(img, box):
    """Stitching mask of a ball (crop coordinates) and the crop window."""
    x0, y0, x1, y1 = [int(v) for v in (box[0] - 3, box[1] - 3, box[2] + 4, box[3] + 4)]
    a = np.asarray(img)[y0:y1, x0:x1].copy()
    h, s, _ = cv2.split(cv2.cvtColor(a, cv2.COLOR_RGB2HSV))
    hh, ww = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    cx, cy = (box[0] + box[2]) / 2 - x0, (box[1] + box[3]) / 2 - y0
    r = max(box[2] - box[0], box[3] - box[1]) / 2
    inside = (ww - cx) ** 2 + (hh - cy) ** 2 <= (0.85 * r) ** 2
    red = (((h < 14) | (h > 165)) & (s > 45)) & inside
    ang = np.arctan2(hh - cy, ww - cx)
    return a, red, inside, ang, (x0, y0, x1, y1), (cx, cy)


def edit(img, box, variant, phase):
    a, red, inside, ang, (x0, y0, x1, y1), (cx, cy) = masks(img, box)
    if variant == "placebo":
        hh, ww = np.mgrid[0:a.shape[0], 0:a.shape[1]]
        # rotate the stitching mask by 90 degrees about the ball centre
        sx, sy = np.round(cx + (hh - cy)).astype(int), np.round(cy - (ww - cx)).astype(int)
        ok = (sx >= 0) & (sx < a.shape[1]) & (sy >= 0) & (sy < a.shape[0])
        rot = np.zeros_like(red)
        rot[ok] = red[sy[ok], sx[ok]]
        red_d = cv2.dilate(red.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        m = rot & inside & ~red_d
    else:
        d = float(variant[4:])
        sector = ((ang - phase) % (2 * np.pi)) < d * 2 * np.pi
        m = red & sector
    n_edit = int(m.sum())
    if n_edit:
        m8 = cv2.dilate(m.astype(np.uint8), np.ones((2, 2), np.uint8))
        if variant == "placebo":                     # never touch the stitching
            m8 = (m8.astype(bool) & ~red).astype(np.uint8)
        a = cv2.inpaint(a, m8, 2, cv2.INPAINT_TELEA)
    out = np.asarray(img).copy()
    out[y0:y1, x0:x1] = a
    _, red_after, _, _, _, _ = masks(Image.fromarray(out), box)
    return Image.fromarray(out), n_edit, int(red.sum()), int(red_after.sum())


def main(a):
    from mllm import MLLM
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    P = load_json(a.pool)
    B = np.asarray(P["boxes"], float)
    ib, _, _ = pick_sources(P, load_json(a.q25), load_json(a.siglip), rgb, a.n_sources, a.min_side)
    occ = np.zeros((H, W), bool)
    for b in B:
        if b[2] - b[0] <= 40 and b[3] - b[1] <= 40:
            occ[int(b[1]):int(np.ceil(b[3])) + 1, int(b[0]):int(np.ceil(b[2])) + 1] = True
    items = []                                       # (source, size, x, y, phase)
    for rep in range(a.reps):
        for src in ib:
            for s in a.sizes:
                for _ in range(20000):
                    x, y = rng.uniform(s + 2, W - s - 2), rng.uniform(s + 2, H - s - 2)
                    yy, xx = np.mgrid[int(y - s):int(y + s) + 1, int(x - s):int(x + s) + 1]
                    if occ[yy, xx].mean() > 0:
                        continue
                    if any(np.hypot(x - q[2], y - q[3]) < 2.2 * max(s, q[1]) for q in items if q[5] == rep):
                        continue
                    break
                else:
                    continue
                items.append((int(src), float(s), float(x), float(y), float(rng.uniform(0, 2 * np.pi)), rep))
    print(f"{len(items)} positions, {len(VARIANTS)} variants each")
    edited = {(int(s), v): None for s in ib for v in VARIANTS}
    rows, views = [], {c: [] for c in a.ctx}
    for rep in range(a.reps):
        for v in VARIANTS:
            out = rgb.astype(float).copy()
            boxes = []
            for (src, s, x, y, ph, rp) in items:
                if rp != rep:
                    continue
                e_img, n_edit, red0, red1 = edit(img, B[src], v, ph)
                patch, alpha = ball_patch(e_img, B[src], s)
                n = patch.shape[0]
                x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
                out[y0:y0 + n, x0:x0 + n] = alpha[..., None] * patch + (1 - alpha[..., None]) * out[y0:y0 + n, x0:x0 + n]
                bx = [x0 + n / 2 - s / 2, y0 + n / 2 - s / 2, x0 + n / 2 + s / 2, y0 + n / 2 + s / 2]
                boxes.append(bx)
                rows.append(dict(variant=v, source=src, size=s, rep=rep, box=bx, edited_px=n_edit,
                                 red_before=red0, red_after=red1))
            im = Image.fromarray(out.round().clip(0, 255).astype(np.uint8))
            if rep == 0:
                im.save(f"{a.out_dir}/dose_{v}.png")
            for c in a.ctx:
                views[c] += [[crop(im, b, c, 224)] for b in boxes]
    m = MLLM(a.model)
    pr = {c: np.asarray(m.option_probs(views[c], MC_Q, [[k] for k in "ABCDEF"], a.batch))[:, 0] for c in a.ctx}
    mean = np.mean([pr[c] for c in a.ctx], 0)
    for i, r in enumerate(rows):
        r.update({f"p_c{c}": round(float(pr[c][i]), 4) for c in a.ctx}, p_mean=round(float(mean[i]), 4))
    var = np.array([r["variant"] for r in rows])
    size = np.array([r["size"] for r in rows])
    summ = {}
    for v in VARIANTS:
        k = var == v
        summ[v] = dict(n=int(k.sum()), accept=round(float((mean[k] >= 0.5).mean()), 3),
                       mean_p=round(float(mean[k].mean()), 3),
                       accept_by_ctx={str(c): round(float((pr[c][k] >= 0.5).mean()), 3) for c in a.ctx},
                       accept_by_size={str(s): round(float((mean[k & (size == s)] >= 0.5).mean()), 3) for s in a.sizes},
                       red_left=round(float(np.mean([r["red_after"] / max(r["red_before"], 1) for r, kk in zip(rows, k) if kk])), 3),
                       edited_px=round(float(np.mean([r["edited_px"] for r, kk in zip(rows, k) if kk])), 1))
    # paired comparisons (same ball, same place): placebo vs untouched, blank vs untouched
    a0, ap_, a1 = (mean[var == v] >= 0.5 for v in ("dose0", "placebo", "dose1"))
    pair = dict(placebo_flips_down=int((a0 & ~ap_).sum()), placebo_flips_up=int((~a0 & ap_).sum()),
                blank_flips_down=int((a0 & ~a1).sum()), blank_flips_up=int((~a0 & a1).sum()), n_pairs=int(len(a0)))
    save_json(dict(config=vars(a), variants=VARIANTS, summary=summ, paired=pair, rows=rows),
              f"{a.out_dir}/dose_response.json")
    for v, d in summ.items():
        print(f"{v:9s} n={d['n']}  accept {d['accept']:.3f}  mean P {d['mean_p']:.3f}  red left {d['red_left']:.2f}  "
              f"edited px {d['edited_px']:.0f}  by ctx {d['accept_by_ctx']}  by size {d['accept_by_size']}")
    print("paired", pair)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--q25", default="outputs/scores/q25_mc.json")
    ap.add_argument("--siglip", default="outputs/scores/siglip.json")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n_sources", type=int, default=12)
    ap.add_argument("--min_side", type=float, default=15)
    ap.add_argument("--sizes", type=float, nargs="+", default=[10, 13, 16, 19])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--ctx", type=float, nargs="+", default=[1.2, 1.6, 2.4])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="outputs/phantom")
    main(ap.parse_args())
