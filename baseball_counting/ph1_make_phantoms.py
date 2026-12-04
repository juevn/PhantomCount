"""Phantoms: manufacture ground truth inside the image (spike-and-recovery).

Medical imaging calibrates a scanner with a *phantom*, an object whose content is known;
analytical chemistry measures an unknown concentration by *standard addition*, i.e. by
adding known amounts of the analyte to the sample itself. We do the same for counting:
known baseballs (and known non-baseballs, "decoys") are pasted into the image at known
positions and sizes, the *whole* pipeline is rerun, and we read off
  - the recall of the pipeline as a function of ball size  (detection function g(s))
  - the false-acceptance rate on decoys (other balls) and on "blanks": the same baseballs
    with the red stitching inpainted away, i.e. a counterfactual white ball
  - the slope of count vs. number of added baseballs       (standard-addition line)
No human labels are involved: phantom sources are chosen automatically.

To avoid circularity the sources are chosen by raters that the fusion does NOT use
(Qwen2.5-VL multiple choice and SigLIP2 zero-shot must agree) and must be large and
tightly boxed (Rex-Omni at >= 2 zoom levels), so their label is unambiguous. They are
then shrunk to the sizes that actually occur in the image and pasted
  - "free": on background where no candidate of the clean run lies
  - "pile": touching an already counted ball (the hard, realistic context)
"""
import argparse

import cv2
import numpy as np
from PIL import Image

from common import contact_sheet, load_image, load_json, save_json
from p1_circle_proposals import colour_cues


def pick_sources(P, q25, sig, rgb, n, min_side, held_out=False):
    """held_out=True: the next-best n + n sources, disjoint from the default ones (used for
    scenes whose objects the phantom calibration has never seen)."""
    if held_out:
        # level 1: next-best set after the default one; level 2: a third set, disjoint from both
        # (the confident balls of side >= min_side are used up by then, so sides down to 13 px count)
        prev = [pick_sources(P, q25, sig, rgb, n, min_side, held_out=k)[:2] for k in range(int(held_out))]
        used = np.concatenate([np.concatenate(p) for p in prev])
        min_side = min(min_side, 13) if int(held_out) >= 2 else min_side
    else:
        used = np.zeros(0, int)
    B = np.asarray(P["boxes"], float)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    asp = np.maximum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]) / np.maximum(side, 1e-6)
    tight = np.array([sum(s.startswith("x1_rex_det") for s in ss) for ss in P["sources"]]) >= 2
    p1, p2 = np.asarray(q25["probs"], float), np.asarray(sig["probs"], float)
    ok = tight & (side >= min_side) & (asp <= 1.25) & ~np.isin(np.arange(len(B)), used)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ctr = (B[:, :2] + B[:, 2:]) / 2
    white = np.array([colour_cues(rgb, hsv, c[0], c[1], s / 2)[0] for c, s in zip(ctr, side)])
    # baseballs: both held-out raters say baseball
    sb = np.minimum(p1[:, 0], p2[:, 0])
    ib = np.where(ok & (p1.argmax(1) == 0) & (p2.argmax(1) == 0))[0]
    ib = ib[np.argsort(-(sb[ib] + 0.01 * side[ib]))][:n]
    # decoys: both held-out raters say "a ball, but not a baseball"
    so = np.minimum(p1[:, 1:5].sum(1), p2[:, 1:5].sum(1))
    io = np.where(ok & (so >= 0.8))[0]
    light = io[np.argsort(-white[io])][: n // 2]             # light balls = the real confusers
    rest = np.setdiff1d(io, light)
    rest = rest[np.argsort(-so[rest])][: n - len(light)]
    return ib, np.concatenate([light, rest]).astype(int), white


def remove_seams(img, box):
    """Counterfactual decoy: the same ball with its red stitching inpainted away."""
    x0, y0, x1, y1 = [int(v) for v in (box[0] - 3, box[1] - 3, box[2] + 4, box[3] + 4)]
    a = np.asarray(img)[y0:y1, x0:x1].copy()
    h, s, v = cv2.split(cv2.cvtColor(a, cv2.COLOR_RGB2HSV))
    hh, ww = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    r = max(box[2] - box[0], box[3] - box[1]) / 2
    inside = (ww + x0 - (box[0] + box[2]) / 2) ** 2 + (hh + y0 - (box[1] + box[3]) / 2) ** 2 \
        <= (0.85 * r) ** 2                                   # keep the dark outline
    red = (((h < 14) | (h > 165)) & (s > 45)) & inside
    red = cv2.dilate(red.astype(np.uint8), np.ones((2, 2), np.uint8))
    out = np.asarray(img).copy()
    out[y0:y1, x0:x1] = cv2.inpaint(a, red, 2, cv2.INPAINT_TELEA)
    return Image.fromarray(out)


def sharpness(gray, x, y, s):
    """Mean absolute Laplacian inside the ball (how crisp its texture is)."""
    r = max(0.4 * s, 2)
    x0, y0, x1, y1 = int(x - r), int(y - r), int(x + r) + 1, int(y + r) + 1
    g = gray[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1].astype(np.float32)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F))[1:-1, 1:-1].mean())


def match_blur(patch, s, target):
    """Blur the phantom until it is as soft as a natural ball of the same size."""
    best, sig = patch, 0.0
    n = patch.shape[0]
    for sg in np.arange(0, 2.01, 0.2):
        p = patch if sg == 0 else cv2.GaussianBlur(patch, (0, 0), sg, borderType=cv2.BORDER_REFLECT)
        gray = cv2.cvtColor(p.round().clip(0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        best, sig = p, sg
        if sharpness(gray, n / 2, n / 2, s) <= target:
            break
    return best, float(sig)


def ball_patch(img, box, s, ss=4):
    """Source ball resized to s px with a soft circular alpha mask."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = max(box[2] - box[0], box[3] - box[1]) / 2
    n = int(np.ceil(s)) + 2
    patch = img.crop((cx - r * n / s, cy - r * n / s, cx + r * n / s, cy + r * n / s)).resize(
        (n, n), Image.LANCZOS)
    yy, xx = np.mgrid[0:n * ss, 0:n * ss]
    m = ((xx + 0.5) / ss - n / 2) ** 2 + ((yy + 0.5) / ss - n / 2) ** 2 <= (s / 2) ** 2
    alpha = m.reshape(n, ss, n, ss).mean((1, 3))
    return np.asarray(patch, float), alpha


def main(a):
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    P = load_json(a.pool)
    F = np.asarray(load_json(a.final)["boxes"], float)
    ib, io, white = pick_sources(P, load_json(a.q25), load_json(a.siglip), rgb, a.n_sources,
                                 a.min_side)
    B = np.asarray(P["boxes"], float)
    print(f"sources: {len(ib)} baseballs {ib.tolist()}  {len(io)} decoys {io.tolist()}")
    contact_sheet(img, B[ib].tolist() + B[io].tolist(), ["B"] * len(ib) + ["D"] * len(io),
                  f"{a.out_dir}/phantom_sources.png", cell=64, cols=a.n_sources)

    occ = np.zeros((H, W), bool)                       # everything any model proposed
    for b in B:
        if b[2] - b[0] <= 40 and b[3] - b[1] <= 40:
            occ[int(b[1]):int(np.ceil(b[3])) + 1, int(b[0]):int(np.ceil(b[2])) + 1] = True
    centres = (B[:, :2] + B[:, 2:]) / 2
    fc, fr = (F[:, :2] + F[:, 2:]) / 2, (F[:, 2:] - F[:, :2]).max(1) / 2

    out = rgb.astype(float).copy()
    placed = []
    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fside = (F[:, 2:] - F[:, :2]).max(1)
    fsharp = np.array([sharpness(gray0, c[0], c[1], s_) for c, s_ in zip(fc, fside)])
    kinds = ["baseball"] * a.n_baseball + ["decoy"] * a.n_decoy + ["blank"] * a.n_blank
    blank_img = {int(i): remove_seams(img, B[i]) for i in ib}
    for j, kind in enumerate(kinds):
        s = float(rng.uniform(a.size_min, a.size_max))
        ctx = "pile" if rng.random() < a.pile_frac else "free"
        for _ in range(5000):
            if ctx == "free":
                x, y = rng.uniform(s, W - s), rng.uniform(s, H - s)
                frac_max = 0.0
            else:
                k = rng.integers(len(F))
                th = rng.uniform(0, 2 * np.pi)
                d = (rng.uniform(a.d_min, 0.95) if a.occlude else 0.95) * (fr[k] + s / 2)
                x, y = fc[k, 0] + d * np.cos(th), fc[k, 1] + d * np.sin(th)
                frac_max = 0.25
            if not (s <= x <= W - s and s <= y <= H - s):
                continue
            yy, xx = np.mgrid[int(y - s / 2):int(y + s / 2) + 1, int(x - s / 2):int(x + s / 2) + 1]
            disc = (xx - x) ** 2 + (yy - y) ** 2 <= (s / 2) ** 2
            if ctx == "pile" and a.occlude:      # the phantom goes *behind* ball k
                behind = (xx - fc[k, 0]) ** 2 + (yy - fc[k, 1]) ** 2 <= fr[k] ** 2
                vis = disc & ~behind
                if vis.sum() < a.vis_min * disc.sum() or occ[yy, xx][vis].mean() > frac_max:
                    continue
                hid = (np.linalg.norm(centres - [x, y], axis=1) < s / 2 + 1) & \
                    (np.linalg.norm(centres - fc[k], axis=1) > fr[k])
                if hid.any():
                    continue
                visible = float(vis.sum() / disc.sum())
            else:
                k = -1
                visible = 1.0
                if occ[yy, xx][disc].mean() > frac_max:
                    continue
                if (np.linalg.norm(centres - [x, y], axis=1) < s / 2 + 1).any():   # hides a candidate
                    continue
            if any(np.hypot(x - p["x"], y - p["y"]) < (s + p["size"]) / 2 + 2 for p in placed):
                continue
            break
        else:
            continue
        src = int(rng.choice(io if kind == "decoy" else ib))
        patch, alpha = ball_patch(blank_img[src] if kind == "blank" else img, B[src], s)
        n = patch.shape[0]
        sigma = 0.0
        if a.match_blur:      # as soft as a randomly drawn counted ball of similar size
            near = np.where(np.abs(fside - s) <= 1.5)[0]
            if len(near):
                patch, sigma = match_blur(patch, s, float(fsharp[rng.choice(near)]))
        x0, y0 = int(round(x - n / 2)), int(round(y - n / 2))
        out[y0:y0 + n, x0:x0 + n] = (alpha[..., None] * patch +
                                     (1 - alpha[..., None]) * out[y0:y0 + n, x0:x0 + n])
        if k >= 0:            # restore the occluding ball in front of the phantom
            yy, xx = np.mgrid[max(int(fc[k, 1] - fr[k]) - 1, 0):int(fc[k, 1] + fr[k]) + 2,
                              max(int(fc[k, 0] - fr[k]) - 1, 0):int(fc[k, 0] + fr[k]) + 2]
            m = (xx - fc[k, 0]) ** 2 + (yy - fc[k, 1]) ** 2 <= fr[k] ** 2
            out[yy[m], xx[m]] = rgb[yy[m], xx[m]]
        placed.append(dict(x=x0 + n / 2, y=y0 + n / 2, size=round(s, 2), kind=kind, context=ctx,
                           source=src, source_white=round(float(white[src]), 3),
                           blur_sigma=round(sigma, 2), visible=round(visible, 2)))
    Image.fromarray(out.round().clip(0, 255).astype(np.uint8)).save(f"{a.out_dir}/{a.tag}.png")
    save_json(dict(boxes=[[p["x"] - p["size"] / 2, p["y"] - p["size"] / 2, p["x"] + p["size"] / 2,
                           p["y"] + p["size"] / 2] for p in placed]),
              f"{a.out_dir}/{a.tag}_boxes.json")
    save_json(dict(config=vars(a), phantoms=placed,
                   n_baseball=sum(p["kind"] == "baseball" for p in placed),
                   n_decoy=sum(p["kind"] == "decoy" for p in placed),
                   n_blank=sum(p["kind"] == "blank" for p in placed)), f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] placed {len(placed)} / {len(kinds)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--final", default="outputs/f1_fusion.json")
    ap.add_argument("--q25", default="outputs/scores/q25_mc.json")
    ap.add_argument("--siglip", default="outputs/scores/siglip.json")
    ap.add_argument("--n_baseball", type=int, default=30)
    ap.add_argument("--n_decoy", type=int, default=15)
    ap.add_argument("--n_blank", type=int, default=15)
    ap.add_argument("--n_sources", type=int, default=12)
    ap.add_argument("--min_side", type=float, default=15)
    ap.add_argument("--size_min", type=float, default=8)
    ap.add_argument("--size_max", type=float, default=20)
    ap.add_argument("--match_blur", action="store_true",
                    help="blur each phantom to the sharpness of a natural ball of that size")
    ap.add_argument("--occlude", action="store_true",
                    help="pile phantoms are partly hidden behind an existing ball")
    ap.add_argument("--pile_frac", type=float, default=0.5)
    ap.add_argument("--vis_min", type=float, default=0.55, help="min visible fraction")
    ap.add_argument("--d_min", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="phantom0")
    ap.add_argument("--out_dir", default="outputs/phantom")
    main(ap.parse_args())
