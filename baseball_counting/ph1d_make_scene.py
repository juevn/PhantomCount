"""A phantom *scene*: a whole image with a known number of baseballs.

Spiked images only test differences (count after - count before). To test the absolute
count we build a scene from scratch: background = object-free patches of the original
illustration, objects = the same automatically chosen source balls as in ph1, arranged in
baseball piles (a share of the members shows no stitching), marble piles (other balls and
stitch-less white balls) and loose balls. Everything about this scene is known.
"""
import argparse

import numpy as np
from PIL import Image

from common import load_image, load_json, save_json
from ph1_make_phantoms import ball_patch, pick_sources, remove_seams


def background(rgb, occ, rng, cell=32, step=8):
    H, W = rgb.shape[:2]
    free = [(x, y) for y in range(0, H - cell, step) for x in range(0, W - cell, step)
            if not occ[y:y + cell, x:x + cell].any()]
    out = np.zeros_like(rgb)
    for y in range(0, H, cell):
        for x in range(0, W, cell):
            fx, fy = free[rng.integers(len(free))]
            p = rgb[fy:fy + cell, fx:fx + cell]
            if rng.random() < 0.5:
                p = p[:, ::-1]
            if rng.random() < 0.5:
                p = p[::-1]
            out[y:y + cell, x:x + cell] = p[:min(cell, H - y), :min(cell, W - x)]
    return out, len(free)


def main(a):
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    rgb = np.asarray(img)
    H, W = rgb.shape[:2]
    P = load_json(a.pool)
    B = np.asarray(P["boxes"], float)
    q25, sig = load_json(a.q25), load_json(a.siglip)
    ib, io, _ = pick_sources(P, q25, sig, rgb, a.n_sources, a.min_side)
    if a.held_out:      # swap in the unseen sources: both kinds, or one kind only (2 x 2 control)
        b_lev = a.baseball_level if a.baseball_level >= 0 else a.held_out_level
        hb, _, _ = pick_sources(P, q25, sig, rgb, a.n_sources, a.min_side, held_out=b_lev)
        _, hd, _ = pick_sources(P, q25, sig, rgb, a.n_sources, a.min_side, held_out=a.held_out_level)
        ib = hb if a.held_out_part in ("both", "baseball") else ib
        io = hd if a.held_out_part in ("both", "decoy") else io
    blank_img = {int(i): remove_seams(img, B[i]) for i in ib}
    occ = np.zeros((H, W), bool)
    for b in B:
        occ[max(int(b[1]) - 2, 0):int(np.ceil(b[3])) + 3, max(int(b[0]) - 2, 0):int(np.ceil(b[2])) + 3] = True
    if a.clean:
        # stricter background: nothing that any candidate generator, the dense probe or the
        # light-coloured Hough circles ever proposed, and (almost) no white pixels at all
        import glob
        for f in [f"{a.run}/pool0.json", f"{a.run}/p1_circles_light.json", f"{a.run}/d1_dense.json"] + \
                sorted(glob.glob(f"{a.run}/x1_*.json")):
            for b in load_json(f).get("boxes") or []:
                if len(b) == 4 and b[2] - b[0] < 40 and b[3] - b[1] < 40:
                    occ[max(int(b[1]) - 2, 0):int(np.ceil(b[3])) + 3, max(int(b[0]) - 2, 0):int(np.ceil(b[2])) + 3] = True
        hsv = np.asarray(img.convert("HSV")).astype(float)
        white = ((hsv[..., 2] > 180) & (hsv[..., 1] < 80)).astype(float)
        ii = np.pad(white.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        c = a.cell
        for y in range(0, H - c, 4):
            for x in range(0, W - c, 4):
                if ii[y + c, x + c] - ii[y, x + c] - ii[y + c, x] + ii[y, x] >= 0.01 * c * c and not occ[y:y + c, x:x + c].any():
                    occ[y + c // 2, x + c // 2] = True          # marks this window as not free
    bg, n_free = background(rgb, occ, rng, a.cell, 4 if a.clean else 8)
    out = bg.astype(float)
    placed, rects = [], []

    def paste(x, y, s, kind, extra):
        src = int(rng.choice(io if kind == "decoy" else ib))
        patch, alpha = ball_patch(blank_img[src] if kind == "blank" else img, B[src], s)
        k = int(rng.integers(4))
        patch, alpha = np.rot90(patch, k).copy(), np.rot90(alpha, k).copy()
        n = patch.shape[0]
        px, py = int(round(x - n / 2)), int(round(y - n / 2))
        if px < 0 or py < 0 or px + n > W or py + n > H:
            return
        out[py:py + n, px:px + n] = alpha[..., None] * patch + (1 - alpha[..., None]) * out[py:py + n, px:px + n]
        placed.append(dict(x=px + n / 2, y=py + n / 2, size=round(float(s), 2), kind=kind, source=src,
                           visible=1.0, **extra))

    def free_rect(w_, h_):
        for _ in range(20000):
            x0, y0 = rng.uniform(4, W - w_ - 4), rng.uniform(4, H - h_ - 4)
            if not any(abs(x0 + w_ / 2 - q[0] - q[2] / 2) < (w_ + q[2]) / 2 + 6 and
                       abs(y0 + h_ / 2 - q[1] - q[3] / 2) < (h_ + q[3]) / 2 + 6 for q in rects):
                rects.append((x0, y0, w_, h_))
                return x0, y0
        return None

    kinds = ["baseball"] * a.n_baseball_piles + ["marble"] * a.n_marble_piles
    # --vis "11:0.11,14:0.37,17:0.76,99:0.96": P(stitching drawn | baseball of size below the edge),
    # e.g. the visibility measured on the illustration by tag and probe (h3_instrument.py)
    VIS = [(float(e), float(v)) for e, v in (t.split(":") for t in a.vis.split(","))] if a.vis else []
    vis = lambda sz: next((v for e, v in VIS if sz < e), VIS[-1][1])
    rng.shuffle(kinds) if a.clean else None
    for pid, ptype in enumerate(kinds):
        s0 = float(rng.uniform(a.size_min, a.size_max))
        nr, nc = int(rng.integers(3, 6)), int(rng.integers(3, 7))
        w_, h_ = (nc + 0.5) * 0.95 * s0 + 4, (nr - 1) * 0.82 * s0 + s0 + 4
        xy = free_rect(w_, h_)
        if xy is None:
            continue
        for ri in range(nr):
            for ci in range(nc):
                s = s0 * float(rng.uniform(0.9, 1.1))
                x = xy[0] + 2 + s0 / 2 + ci * 0.95 * s0 + (0.47 * s0 if ri % 2 else 0) + rng.uniform(-0.6, 0.6)
                y = xy[1] + 2 + s0 / 2 + ri * 0.82 * s0 + rng.uniform(-0.6, 0.6)
                if ptype == "baseball":
                    kind = "blank" if rng.random() < a.hide else "baseball"
                    kind = "blank" if s < a.blind_below else kind      # too small to show stitching
                    if VIS:                                            # stitching drawn with a size-dependent probability
                        kind = "baseball" if rng.random() < vis(s) else "blank"
                else:
                    kind = "blank" if rng.random() < a.white else "decoy"
                paste(x, y, s, kind, dict(context="pile", pile=pid, pile_type=ptype,
                                          truth_baseball=ptype == "baseball"))
    for kind, n in (("baseball", a.n_free_baseball), ("decoy", a.n_free_decoy)):
        for _ in range(n):
            s = float(rng.uniform(a.size_min, a.size_max + 4))
            xy = free_rect(s + 2, s + 2)
            if xy is not None:
                paste(xy[0] + s / 2 + 1, xy[1] + s / 2 + 1, s,
                      "blank" if kind == "baseball" and (s < a.blind_below or (VIS and rng.random() >= vis(s))) else kind,
                      dict(context="free", pile=-1, pile_type="none", truth_baseball=kind == "baseball"))
    # visible share of every ball (later balls cover earlier ones)
    owner = -np.ones((H, W), int)
    yy, xx = np.mgrid[0:H, 0:W]
    for j, p in enumerate(placed):
        x0, x1 = max(int(p["x"] - p["size"]), 0), min(int(p["x"] + p["size"]) + 1, W)
        y0, y1 = max(int(p["y"] - p["size"]), 0), min(int(p["y"] + p["size"]) + 1, H)
        m = (xx[y0:y1, x0:x1] - p["x"]) ** 2 + (yy[y0:y1, x0:x1] - p["y"]) ** 2 <= (p["size"] / 2) ** 2
        owner[y0:y1, x0:x1][m] = j
    for j, p in enumerate(placed):
        p["visible"] = round(float((owner == j).sum() / (np.pi * (p["size"] / 2) ** 2)), 2)
    im_out = Image.fromarray(out.round().clip(0, 255).astype(np.uint8))
    if a.jpeg:
        from ph1e_jpeg_scene import jpeg_like
        im_out = jpeg_like(im_out, a.image)
    im_out.save(f"{a.out_dir}/{a.tag}.png")
    save_json(dict(boxes=[[p["x"] - p["size"] / 2, p["y"] - p["size"] / 2, p["x"] + p["size"] / 2,
                           p["y"] + p["size"] / 2] for p in placed]), f"{a.out_dir}/{a.tag}_boxes.json")
    nb = sum(p["truth_baseball"] for p in placed)
    save_json(dict(config=vars(a), phantoms=placed, n_truth_baseball=int(nb),
                   n_stitched=sum(p["kind"] == "baseball" for p in placed),
                   n_blank_in_baseball_pile=sum(p["kind"] == "blank" and p["truth_baseball"] for p in placed),
                   n_blank_in_marble_pile=sum(p["kind"] == "blank" and not p["truth_baseball"] for p in placed),
                   n_decoy=sum(p["kind"] == "decoy" for p in placed)), f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] free background patches {n_free}; objects {len(placed)}; baseballs (truth) {nb}: "
          f"stitched {sum(p['kind'] == 'baseball' for p in placed)}, "
          f"plain side {sum(p['kind'] == 'blank' and p['truth_baseball'] for p in placed)}; "
          f"white marbles {sum(p['kind'] == 'blank' and not p['truth_baseball'] for p in placed)}, "
          f"other balls {sum(p['kind'] == 'decoy' for p in placed)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--q25", default="outputs/scores/q25_mc.json")
    ap.add_argument("--siglip", default="outputs/scores/siglip.json")
    ap.add_argument("--n_baseball_piles", type=int, default=10)
    ap.add_argument("--n_marble_piles", type=int, default=6)
    ap.add_argument("--n_free_baseball", type=int, default=30)
    ap.add_argument("--n_free_decoy", type=int, default=25)
    ap.add_argument("--hide", type=float, default=0.35)
    ap.add_argument("--white", type=float, default=0.4)
    ap.add_argument("--n_sources", type=int, default=12)
    ap.add_argument("--min_side", type=float, default=15)
    ap.add_argument("--size_min", type=float, default=10)
    ap.add_argument("--size_max", type=float, default=17)
    ap.add_argument("--clean", action="store_true", help="stricter object-free background (scenes 3+)")
    ap.add_argument("--cell", type=int, default=32, help="background patch size")
    ap.add_argument("--held_out", action="store_true",
                    help="build the scene from source balls that no phantom was made from")
    ap.add_argument("--held_out_part", default="both", choices=["both", "baseball", "decoy"],
                    help="with --held_out: which sources are the unseen ones")
    ap.add_argument("--held_out_level", type=int, default=1, help="1: second source set, 2: third source set")
    ap.add_argument("--baseball_level", type=int, default=-1, help="optional separate level for baseball sources")
    ap.add_argument("--jpeg", action="store_true", help="re-encode with the assignment image's JPEG 4:2:0 tables")
    ap.add_argument("--blind_below", type=float, default=0.0,
                    help="baseballs smaller than this are pasted without stitching (as small balls are drawn)")
    ap.add_argument("--vis", default="", help="size-dependent probability that a baseball carries stitching (replaces --hide)")
    ap.add_argument("--group", default="", help="'cross' = 2 x 2 source control, kept out of the main scene table")
    ap.add_argument("--run", default="outputs", help="clean run whose proposals define 'occupied'")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="scene1")
    ap.add_argument("--out_dir", default="outputs/phantom")
    main(ap.parse_args())
