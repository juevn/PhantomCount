"""A model-free witness for red stitching: is the stitching in the pixels at all?

    red(x) = R - max(G, B)                        per pixel
    w      = 90th percentile - median of red      inside a disc of `r` ball radii (default 0.6)

The witness fires when w >= t; t is the threshold that best separates phantom baseballs from
blanks on the 16 spiked images (maximum of TPR - FPR). No model is involved, and the witness is
NOT part of the estimator: its hit rate depends on the compression history of a ball (see the
JPEG columns), so only its firing is evidence. It is used for three checks:

  1. scenes: hit rate on stitched balls and false-alarm rate on plain balls in baseball piles
     and in marble piles (does red spill over from stitched neighbours?), on the stored PNG
     and after one JPEG pass with the assignment image's own tables (ph1e_jpeg_scene.py);
  2. image: how often it fires on balls the sensor calls stitched, on plain balls the context
     instrument accepts, on plain balls it rejects, and on the unresolved small balls;
  3. image: the same by size.

  python h4_red_witness.py            (CPU, about a minute)  ->  outputs/h4_red_witness.json
"""
import argparse
import glob
import os

import numpy as np
from PIL import Image

from common import load_json, save_json
from ph13_sensor_eval import auc
from ph1e_jpeg_scene import jpeg_like

D = "outputs/phantom"
SIZES = ((0, 11), (11, 14), (14, 99))


def witness(img, b, r):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    R = r * max(b[2] - b[0], b[3] - b[1]) / 2
    x0, y0 = max(int(np.floor(cx - R)), 0), max(int(np.floor(cy - R)), 0)
    p = img[y0:int(np.ceil(cy + R)) + 1, x0:int(np.ceil(cx + R)) + 1].astype(float)
    yy, xx = np.mgrid[y0:y0 + p.shape[0], x0:x0 + p.shape[1]]
    px = p[(xx + 0.5 - cx) ** 2 + (yy + 0.5 - cy) ** 2 <= R * R]
    if len(px) < 3:
        return 0.0
    red = px[:, 0] - np.maximum(px[:, 1], px[:, 2])
    return float(np.percentile(red, 90) - np.median(red))


def rate(v, t):
    return [int(len(v)), round(float((np.asarray(v) >= t).mean()), 3) if len(v) else None]


def main(a):
    # ---- threshold from the phantoms of the spiked images --------------------------------------
    w, kind, size = [], [], []
    for i in range(1, 17):
        img = np.asarray(Image.open(f"{D}/spike{i}.png").convert("RGB"))
        for b, p in zip(load_json(f"{D}/spike{i}_boxes.json")["boxes"], load_json(f"{D}/spike{i}.json")["phantoms"]):
            w.append(witness(img, b, a.r)); kind.append(p["kind"]); size.append(p["size"])
    w, kind, size = np.array(w), np.array(kind), np.array(size)
    ts = np.arange(3, 20, 0.5)
    youden = [(w[kind == "baseball"] >= t).mean() - (w[kind == "blank"] >= t).mean() for t in ts]
    t = float(ts[int(np.argmax(youden))])
    out = dict(config=vars(a), threshold=t,
               phantoms=dict(n=int(len(w)), auc=auc(w[kind == "baseball"], w[kind == "blank"]),
                             auc_small=auc(w[(kind == "baseball") & (size < 10)], w[(kind == "blank") & (size < 10)]),
                             hit=rate(w[kind == "baseball"], t), false_alarm=rate(w[kind == "blank"], t)))

    # ---- scenes: stored PNG and one JPEG pass; third-set scenes separately ----------------------
    rows = {}
    for f in sorted(glob.glob(f"{D}/scene[0-9]*_boxes.json")):
        i = os.path.basename(f)[5:-11]
        J = load_json(f"{D}/scene{i}.json")
        cfg = J["config"]
        if cfg.get("blind_below", 0) or cfg.get("group") == "jpeg" or not J["phantoms"]:
            continue                          # stitching removed by construction / copies of other scenes
        fam = "third set" if cfg.get("held_out_level", 1) >= 2 else "sets A, B"
        im = Image.open(f"{D}/scene{i}.png").convert("RGB")
        A, Aj = np.asarray(im), np.asarray(jpeg_like(im, a.image))
        for b, p in zip(load_json(f)["boxes"], J["phantoms"]):
            if p.get("visible", 1) < 0.7:
                continue
            lab = ("stitched" if p["kind"] == "baseball" else "other ball" if p["kind"] == "decoy" else
                   "plain, baseball pile" if p["truth_baseball"] else "plain, marble pile")
            rows.setdefault(fam, []).append((lab, p["size"], witness(A, b, a.r), witness(Aj, b, a.r)))
    out["scenes"] = {}
    for fam, R in rows.items():
        lab = np.array([r_[0] for r_ in R]); sz = np.array([r_[1] for r_ in R])
        v = dict(png=np.array([r_[2] for r_ in R]), jpeg=np.array([r_[3] for r_ in R]))
        e = {}
        for k in ("png", "jpeg"):
            e[k] = dict(auc=auc(v[k][lab == "stitched"], v[k][np.char.startswith(lab, "plain")]),
                        all={c: rate(v[k][lab == c], t) for c in ("stitched", "plain, baseball pile", "plain, marble pile")},
                        by_size={f"{lo}-{hi}": {c: rate(v[k][(lab == c) & (sz >= lo) & (sz < hi)], t)
                                                for c in ("stitched", "plain, baseball pile", "plain, marble pile")}
                                 for lo, hi in SIZES})
        out["scenes"][fam] = e

    # ---- the assignment image -------------------------------------------------------------------
    O = load_json(a.h3)["objects"]
    img = np.asarray(Image.open(a.image).convert("RGB"))
    bx = np.array(O["boxes"]); P = np.array(O["post_SWO"]); fixed = np.array(O["fixed"], bool)
    q = np.array(O["q_stratified"]); un = np.array(O["unresolved"], bool)
    side = (bx[:, 2:] - bx[:, :2]).max(1)
    v = np.array([witness(img, b, a.r) for b in bx])
    ev = ~fixed
    cat = {"stitching seen": ev & (P[:, 0] >= 0.5), "plain, accepted from context": ev & (P[:, 0] < 0.5) & ~un & (q >= 0.5),
           "plain, rejected by context": ev & (P[:, 0] < 0.5) & ~un & (q < 0.5), "plain, unresolved": ev & (P[:, 0] < 0.5) & un}
    from scipy.stats import fisher_exact
    acc, rej = v[cat["plain, accepted from context"]] >= t, v[cat["plain, rejected by context"]] >= t
    out["image"] = dict(all={c: rate(v[m], t) for c, m in cat.items()},
                        by_size={f"{lo}-{hi}": {c: rate(v[m & (side >= lo) & (side < hi)], t) for c, m in cat.items()}
                                 for lo, hi in SIZES},
                        accepted_vs_rejected_fisher_p=float(fisher_exact([[acc.sum(), (~acc).sum()], [rej.sum(), (~rej).sum()]],
                                                                         alternative="greater")[1]))
    # balls with red seams among the plain ones, if the witness had its PNG scene rates (hit rate is an
    # upper estimate for natural balls, so this is a lower estimate; it is not used anywhere)
    S = out["scenes"]["sets A, B"]["png"]["all"]
    tpr = S["stitched"][1]
    fpr = max(S["plain, baseball pile"][1], S["plain, marble pile"][1])
    plain = ev & (P[:, 0] < 0.5)
    out["image"]["plain_with_red_at_least"] = round(float(max(((v[plain] >= t).mean() - fpr) / (tpr - fpr), 0) * plain.sum()), 1)
    out["image"]["n_plain"] = int(plain.sum())
    save_json(out, a.out)
    print(f"threshold {t}   phantoms: AUC {out['phantoms']['auc']} (under 10 px {out['phantoms']['auc_small']})")
    for fam, e in out["scenes"].items():
        for k in ("png", "jpeg"):
            print(f"  scenes {fam:10s} {k:4s} AUC {e[k]['auc']}  " + "  ".join(f"{c}: {100 * r_[1]:.0f}% (n {r_[0]})" for c, r_ in e[k]["all"].items()))
            print("      by size  " + " | ".join(f"{s_}: " + " / ".join(f"{100 * r_[1]:.0f}" if r_[1] is not None else "-" for r_ in d.values()) for s_, d in e[k]["by_size"].items()))
    print("  image: " + "  ".join(f"{c}: {100 * r_[1]:.0f}% (n {r_[0]})" for c, r_ in out["image"]["all"].items()))
    for s_, d in out["image"]["by_size"].items():
        print(f"      {s_}: " + "  ".join(f"{100 * r_[1]:.0f}% (n {r_[0]})" if r_[1] is not None else "-" for r_ in d.values()))
    print(f"  accepted vs rejected: Fisher p = {out['image']['accepted_vs_rejected_fisher_p']:.4f};  plain balls with red, at least {out['image']['plain_with_red_at_least']} of {out['image']['n_plain']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--h3", default="outputs/h3_object.json")
    ap.add_argument("--r", type=float, default=0.6, help="disc radius / ball radius")
    ap.add_argument("--out", default="outputs/h4_red_witness.json")
    main(ap.parse_args())
