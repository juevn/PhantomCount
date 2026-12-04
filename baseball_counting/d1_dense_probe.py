"""Self-bootstrapped dense counting: learn "baseball-centre-ness" from pseudo-labels.

Detectors propose boxes, so a ball that no detector proposed can never be counted.
This method is proposal-free at test time:

  1. Seeds: candidates the verifiers are confident about (positive = baseball,
     negative = other ball / junk). No human labels.
  2. Dense features: frozen DINOv3 ViT-L/16 on upscaled overlapping tiles
     (each patch ~ 2-3 original pixels).
  3. Patch labels from seeds: centre patches of positive balls = 1;
     rim patches of positive balls, patches of negative candidates and
     far-from-any-candidate background = 0. Everything else is ignored.
  4. Logistic regression on patch features -> centre-ness heat-map of the whole image.
  5. Count = local maxima of the smoothed heat-map (one peak per ball; rims are
     trained as negatives, so touching balls give separate peaks).

It is a tiny, image-specific counting model distilled from the MLLM verifier.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.linear_model import LogisticRegression

from common import (crop_upscale, draw_boxes, load_image, load_json, make_tiles, save_json,
                    set_seed, tile_core)

MODEL_DIR = os.environ.get("VL_MODEL_DIR", "/mnt/sde/jekim/vl_models")


def load_backbone(name):
    import timm
    local = os.path.join(MODEL_DIR, name)
    kw = {}
    if os.path.isdir(local):
        kw["pretrained_cfg_overlay"] = dict(file=os.path.join(local, "model.safetensors"))
    m = timm.create_model(name, pretrained=True, num_classes=0, **kw).cuda().eval()
    cfg = m.pretrained_cfg
    return m, np.array(cfg["mean"], np.float32), np.array(cfg["std"], np.float32)


@torch.no_grad()
def dense_features(img, args, scale):
    """Returns patch features F [N, D] and patch centres XY [N, 2] (original px)."""
    model, mean, std = load_backbone(args.backbone)
    W, H = img.size
    ps = 16
    tile = int(args.input_px / scale) // 8 * 8      # tile size so the zoomed tile ~ input_px
    overlap = tile // 4
    feats, xy = [], []
    for t in make_tiles(W, H, tile, overlap):
        sub = crop_upscale(img, t, scale)
        sw, sh = (sub.width // ps) * ps, (sub.height // ps) * ps
        sub = sub.resize((sw, sh), Image.LANCZOS)
        x = (np.asarray(sub, np.float32) / 255 - mean) / std
        x = torch.from_numpy(x).permute(2, 0, 1)[None].cuda()
        f = model.forward_features(x)[0, model.num_prefix_tokens:].float()
        gh, gw = sh // ps, sw // ps
        ys, xs = np.mgrid[0:gh, 0:gw]
        cx = t[0] + (xs + 0.5) * (t[2] - t[0]) / gw
        cy = t[1] + (ys + 0.5) * (t[3] - t[1]) / gh
        c = tile_core(t, W, H, overlap)
        own = ((cx >= c[0]) & (cx < c[2]) & (cy >= c[1]) & (cy < c[3])).ravel()
        feats.append(f.cpu().numpy()[own].astype(np.float16))
        xy.append(np.stack([cx.ravel()[own], cy.ravel()[own]], 1))
    del model
    torch.cuda.empty_cache()
    return np.concatenate(feats), np.concatenate(xy)


def label_patches(xy, pos, neg, allc, args, rng):
    """1 = ball centre, 0 = negative, -1 = ignore."""
    lab = -np.ones(len(xy), int)

    def geom(B):
        B = np.asarray(B, float).reshape(-1, 4)
        return (B[:, :2] + B[:, 2:]) / 2, np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1]) / 2

    def rel_dist(B, chunk=20000):
        """min over boxes of distance / radius, per patch."""
        c, r = geom(B)
        out = np.full(len(xy), np.inf)
        if len(c) == 0:
            return out
        for i in range(0, len(xy), chunk):
            d = np.linalg.norm(xy[i:i + chunk, None] - c[None], axis=2) / r[None]
            out[i:i + chunk] = d.min(1)
        return out

    d_pos, d_neg, d_all = rel_dist(pos), rel_dist(neg), rel_dist(allc)
    bg = np.where(d_all > args.bg_rel)[0]
    bg = rng.choice(bg, min(len(bg), args.max_bg), replace=False)
    lab[bg] = 0
    lab[d_neg <= 0.8] = 0                                   # other balls / junk
    lab[(d_pos >= args.rim_lo) & (d_pos <= args.rim_hi)] = 0   # rim of a baseball
    lab[d_pos <= args.centre_rel] = 1                       # centre of a baseball
    return lab


def main(a):
    set_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    W, H = img.size
    t0 = time.time()

    P = load_json(a.pool)
    boxes = np.asarray(P["boxes"], float)
    S = np.stack([np.asarray(load_json(f)["score"], float) for f in a.scores], 1)
    # positive: verifiers agree it is a baseball; negative: *every* verifier rejects it
    # (a conservative verifier alone must not create negatives -> it would teach the
    #  probe that hard baseballs are background)
    # ... and no "semantic" generator (pointing / detection MLLM) proposed it either.
    sem = np.array([any(s.startswith(p) for s in ss for p in a.semantic_prefix)
                    for ss in P["sources"]])
    pos = boxes[(S.mean(1) >= a.pos_thr) & (S.min(1) >= a.pos_min)]
    neg = boxes[(S.max(1) <= a.neg_max) & ~sem]
    if len(pos) == 0:   # the verifier accepted nothing: there is nothing to distil from
        print("seeds: 0 positive -> no dense probe (the image may contain no baseball)")
        save_json(dict(config=vars(a), count=0, n_pos_seed=0, n_neg_seed=len(neg),
                       seconds=round(time.time() - t0, 1), history=[], boxes=[], scores=[],
                       count_by_thr={}, source="dense_probe"), f"{a.out_dir}/{a.tag}.json")
        return
    side = np.median(np.minimum(pos[:, 2] - pos[:, 0], pos[:, 3] - pos[:, 1]))
    if a.boot:   # bootstrap: resample the positive seeds with replacement (stability check)
        pos = pos[rng.integers(0, len(pos), len(pos))]
    pos0 = pos.copy()
    print(f"seeds: {len(pos)} positive, {len(neg)} negative, median ball side {side:.1f}px")

    F, xy, sid = [], [], []
    for k, sc_ in enumerate(a.scales):
        cache = f"{a.out_dir}/scores/dense_{a.backbone.split('.')[0]}_s{sc_:g}.npz"
        if os.path.exists(cache):
            z = np.load(cache)
            f_, xy_ = z["F"], z["xy"]
        else:
            f_, xy_ = dense_features(img, a, sc_)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(cache, F=f_, xy=xy_)
        F.append(f_), xy.append(xy_), sid.append(np.full(len(f_), k))
        print(f"dense features @x{sc_:g}: {f_.shape}  ({time.time() - t0:.0f}s)")
    F, xy, sid = np.concatenate(F), np.concatenate(xy), np.concatenate(sid)
    Ft = F.astype(np.float32)

    cell = 16 / min(a.scales)
    gw, gh = int(np.ceil(W / cell)), int(np.ceil(H / cell))
    ix = np.clip((xy[:, 0] / cell).astype(int), 0, gw - 1)
    iy = np.clip((xy[:, 1] / cell).astype(int), 0, gh - 1)
    md = max(1, int(round(a.min_dist_frac * side / cell)))

    def heat_peaks(prob, thr):
        """max over scales of the per-scale heat-map, then local maxima."""
        heat = np.zeros((gh, gw))
        for k in range(len(a.scales)):
            m = sid == k
            acc, cnt = np.zeros((gh, gw)), np.zeros((gh, gw))
            np.add.at(acc, (iy[m], ix[m]), prob[m])
            np.add.at(cnt, (iy[m], ix[m]), 1)
            heat = np.maximum(heat, gaussian_filter(acc / np.maximum(cnt, 1), a.sigma / cell))
        pk = (heat == maximum_filter(heat, size=2 * md + 1)) & (heat >= thr)
        py, px = np.where(pk)
        return heat, np.stack([(px + 0.5) * cell, (py + 0.5) * cell], 1), heat[py, px]

    hist = []
    for it in range(a.iters):
        lab = label_patches(xy, pos, neg, boxes, a, rng)
        tr = np.where(lab >= 0)[0]
        mu, sd = Ft[tr].mean(0), Ft[tr].std(0) + 1e-6
        clf = LogisticRegression(C=a.C, max_iter=1000, class_weight="balanced")
        clf.fit((Ft[tr] - mu) / sd, lab[tr])
        prob = np.concatenate([clf.predict_proba((Ft[i:i + 50000] - mu) / sd)[:, 1]
                               for i in range(0, len(Ft), 50000)])
        heat, pts, sc = heat_peaks(prob, a.peak_thr)
        hist.append(dict(iter=it, n_pos_seed=int(len(pos)), pos_patches=int((lab == 1).sum()),
                         neg_patches=int((lab == 0).sum()), n_peaks=int(len(pts))))
        print(hist[-1], flush=True)
        if it + 1 < a.iters:   # self-training: confident peaks become extra positive seeds
            conf = pts[sc >= a.grow_thr]
            r = side / 2
            extra = np.array([[x - r, y - r, x + r, y + r] for x, y in conf]).reshape(-1, 4)
            pos = np.concatenate([pos0, extra])
    r = side / 2
    out_boxes = [[x - r, y - r, x + r, y + r] for x, y in pts]

    tag = a.tag
    draw_boxes(img, out_boxes, f"{a.out_dir}/{tag}.png", scale=3, numbers=False,
               title=f"{tag}: {len(out_boxes)} baseballs (heat-map peaks)")
    hm = Image.fromarray((np.clip(heat, 0, 1) * 255).astype(np.uint8)).resize((W * 2, H * 2))
    base = img.resize((W * 2, H * 2)).convert("L").convert("RGB")
    red = Image.new("RGB", base.size, (255, 0, 0))
    Image.composite(red, base, hm).save(f"{a.out_dir}/{tag}_heat.png")
    save_json(dict(config=vars(a), count=len(out_boxes), n_pos_seed=len(pos0),
                   n_neg_seed=len(neg), seconds=round(time.time() - t0, 1), history=hist,
                   boxes=out_boxes, scores=sc.tolist(),
                   count_by_thr={str(t): int(len(heat_peaks(prob, t)[1]))
                                 for t in (0.3, 0.4, 0.5, 0.6, 0.7)},
                   source="dense_probe"), f"{a.out_dir}/{tag}.json")
    print(f"[{tag}] {len(out_boxes)} peaks  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--backbone", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--tag", default="d1_dense")
    ap.add_argument("--scales", type=float, nargs="+", default=[6.0, 10.0],
                    help="zoom factors; the heat-map is the max over scales")
    ap.add_argument("--input_px", type=int, default=768)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--grow_thr", type=float, default=0.8)
    ap.add_argument("--pos_thr", type=float, default=0.85)
    ap.add_argument("--pos_min", type=float, default=0.7)
    ap.add_argument("--neg_max", type=float, default=0.1)
    ap.add_argument("--semantic_prefix", nargs="+",
                    default=["x1_molmo2", "x1_rex_det", "x1_rex_pt", "x1_qwen3vl"])
    ap.add_argument("--centre_rel", type=float, default=0.4, help="centre zone, in radii")
    ap.add_argument("--rim_lo", type=float, default=0.8)
    ap.add_argument("--rim_hi", type=float, default=1.3)
    ap.add_argument("--bg_rel", type=float, default=1.6)
    ap.add_argument("--max_bg", type=int, default=20000)
    ap.add_argument("--C", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=2.0, help="heat-map smoothing, original px")
    ap.add_argument("--min_dist_frac", type=float, default=0.4, help="peak spacing / ball side")
    ap.add_argument("--peak_thr", type=float, default=0.5)
    ap.add_argument("--boot", action="store_true", help="bootstrap the seed set")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
