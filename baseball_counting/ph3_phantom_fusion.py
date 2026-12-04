"""Phantom-supervised fusion: learn the fusion rule from manufactured ground truth.

The hand-made rule in f1_fuse.py ("two of five pieces of evidence, unless vetoed") was
designed while looking at outputs, and the phantom test shows its weak spot: a baseball
whose stitching was removed is still counted most of the time. Phantoms give what was
missing: objects with known labels that went through the *same* pipeline in the *same*
image. So the fusion rule can be fitted instead of designed:

    p(baseball | responses of all models, size, lightness)  =  logistic regression,
    positives = baseball phantoms, negatives = blanks (no stitching) and decoys.

It is validated leave-one-spiked-image-out (the test phantoms were never seen), and then
applied unchanged to the candidates of the clean image:

    expected count = sum_i p_i         (Poisson-binomial sd: sqrt(sum_i p_i (1 - p_i)))

A bootstrap over phantoms gives the uncertainty that comes from the calibration set.
"""
import argparse
import glob

import cv2
import numpy as np

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from p1_circle_proposals import colour_cues
from x2_pool import pool

FEATS = ["n_point", "n_detect", "exemplar", "owlv2", "gdino", "qwen_ground", "hough",
         "ver_c1.2", "ver_c1.6", "ver_c2.4", "ver_named_other", "ver_other_ball", "ver_not_ball",
         "dense", "size", "lightness"]
GROUPS = {"all": FEATS,
          "verifier only": [f for f in FEATS if f.startswith("ver_")],
          "no verifier": [f for f in FEATS if not f.startswith("ver_")],
          "no pointing": [f for f in FEATS if f != "n_point"],
          "no dense": [f for f in FEATS if f != "dense"],
          "no size/lightness": [f for f in FEATS if f not in ("size", "lightness")]}


_CACHE = {}


def features(run, image):
    """Cached (the same run is read by several analyses)."""
    if (run, image) not in _CACHE:
        _CACHE[(run, image)] = _features(run, image)
    return _CACHE[(run, image)]


def _features(run, image):
    P, F = load_json(f"{run}/pool.json"), load_json(f"{run}/f1_fusion.json")
    B = np.asarray(P["boxes"], float)
    src = P["sources"]

    def cnt(pref):
        return np.array([sum(s.startswith(p) for s in ss for p in pref) for ss in src], float)

    vj = [load_json(f"{run}/scores/q3vl_mc_c{c}.json") for c in ("1.2", "1.6", "2.4")]
    pc = np.mean([np.asarray(j["probs"], float) for j in vj], 0)
    E = np.asarray(F["all"]["E"], float)
    rgb = np.asarray(load_image(image))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ctr, side = (B[:, :2] + B[:, 2:]) / 2, (B[:, 2:] - B[:, :2]).min(1)
    white = np.array([colour_cues(rgb, hsv, c[0], c[1], max(s, 6) / 2)[0] for c, s in zip(ctr, side)])
    X = np.stack([np.minimum(cnt(["x1_molmo2"]), 4) / 4, np.minimum(cnt(["x1_rex_det"]), 4) / 4,
                  cnt(["x1_rex_exemplar"]) > 0, cnt(["x1_owlv2"]) > 0,
                  cnt(["x1_gdino", "x1_llmdet", "x1_mmgdino"]) > 0, cnt(["x1_qwen3vl"]) > 0,
                  cnt(["p1_circles"]) > 0] +
                 [np.asarray(j["score"], float) for j in vj] +
                 [pc[:, 1:4].sum(1), pc[:, 4], pc[:, 5], E[:, 4], np.clip(side, 4, 24) / 20, white],
                 1).astype(float)
    A = F["all"]
    veto = np.asarray(A["veto_verifier"]) | np.asarray(A["veto_colour"])
    return B, X, np.asarray(A["votes"]), veto, np.asarray(A["v_mean"]), F


def phantom_rows(spike, run, image):
    """Feature vector of the pool candidate that sits on each phantom (None if not proposed)."""
    B, X, votes, veto, vm, F = features(run, image)
    ctr, side = (B[:, :2] + B[:, 2:]) / 2, (B[:, 2:] - B[:, :2]).max(1)
    fb = np.asarray(F["boxes"], float).reshape(-1, 4)
    fctr = (fb[:, :2] + fb[:, 2:]) / 2
    rows = []
    for p in load_json(spike)["phantoms"]:
        c, s = np.array([p["x"], p["y"]]), p["size"]
        cand = np.where((np.linalg.norm(ctr - c, axis=1) <= 0.5 * s) & (side <= 2.2 * s)
                        & (side >= 0.45 * s))[0]
        j = cand[np.argmax(votes[cand] + 0.5 * vm[cand] - 2 * veto[cand])] if len(cand) else -1
        rows.append(dict(kind=p["kind"], size=s, context=p["context"], image=spike,
                         x=X[j].tolist() if j >= 0 else None,
                         hand_rule=bool((np.linalg.norm(fctr - c, axis=1) <= 0.5 * s).any())))
    return rows


def fit(X, y, l2=1.0, iters=100):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    w = np.zeros(Z.shape[1])
    R = l2 * np.eye(Z.shape[1])
    R[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        w += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + R, Z.T @ (y - p) - R @ w)
    return w, mu, sd


def predict(m, X):
    w, mu, sd = m
    return 1 / (1 + np.exp(-(np.c_[np.ones(len(X)), (X - mu) / sd] @ w)))


def prior_shift(p, pi_tr, iters=200):
    """Label-shift correction (Saerens et al. 2002). The share of baseballs among phantoms
    (pi_tr) is our design choice, not the share in the image. If p(x | class) is the same
    for phantoms and natural balls, EM over the target prior pi gives its maximum
    likelihood estimate and the corrected posteriors; count = sum of corrected posteriors."""
    pi = pi_tr
    for _ in range(iters):
        a_, b_ = pi / pi_tr * p, (1 - pi) / (1 - pi_tr) * (1 - p)
        q = a_ / (a_ + b_ + 1e-12)
        pi = float(q.mean())
    return q, pi


def auc(p, y):
    a, b = p[y == 1], p[y == 0]
    return float((a[:, None] > b[None]).mean() + 0.5 * (a[:, None] == b[None]).mean())


def main(a):
    rows = []
    for sp in sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s), key=lambda s: int(s.split("spike")[-1][:-5])):
        run = sp.replace("spike", "run").replace(".json", "")
        try:
            rows += phantom_rows(sp, run, sp.replace(".json", ".png"))
        except FileNotFoundError:
            continue
    kind = np.array([r["kind"] for r in rows])
    image = np.array([r["image"] for r in rows])
    inp = np.array([r["x"] is not None for r in rows])
    Xall = np.array([r["x"] if r["x"] is not None else [0.0] * len(FEATS) for r in rows])
    y = (kind == "baseball").astype(float)
    hand = np.array([r["hand_rule"] for r in rows])
    out = dict(config=vars(a), n={k: int((kind == k).sum()) for k in ("baseball", "blank", "decoy")},
               n_images=len(set(image)))

    def evaluate(cols, tr_mask=None, te_mask=None):
        """Leave-one-image-out (or a fixed split) prediction for every phantom."""
        p = np.zeros(len(rows))
        for im in sorted(set(image)):
            te = image == im if te_mask is None else te_mask
            tr = ~te if tr_mask is None else tr_mask
            m = fit(Xall[tr & inp][:, cols], y[tr & inp], a.l2)
            p[te & inp] = predict(m, Xall[te & inp][:, cols])
            if te_mask is not None:
                break
        return p        # phantoms that no model proposed keep p = 0 (a miss)

    def summary(p, mask=None):
        mask = np.ones(len(rows), bool) if mask is None else mask
        acc = p >= 0.5
        return dict(auc=round(auc(p[mask], y[mask]), 3),
                    recall_baseball=round(float(acc[mask & (kind == "baseball")].mean()), 3),
                    accept_blank=round(float(acc[mask & (kind == "blank")].mean()), 3),
                    accept_decoy=round(float(acc[mask & (kind == "decoy")].mean()), 3))

    out["hand_rule"] = dict(recall_baseball=round(float(hand[kind == "baseball"].mean()), 3),
                            accept_blank=round(float(hand[kind == "blank"].mean()), 3),
                            accept_decoy=round(float(hand[kind == "decoy"].mean()), 3))
    out["loo"] = {}
    for g, names in GROUPS.items():
        cols = [FEATS.index(f) for f in names]
        out["loo"][g] = summary(evaluate(cols))
    # train on one phantom design, test on the other (sharp/free vs. blurred/occluded round)
    ids = np.array([int(s.split("spike")[-1].split(".")[0]) for s in image])
    if (ids >= 5).any() and (ids <= 4).any():
        cols = list(range(len(FEATS)))
        out["cross_round"] = {
            "train round 1 -> test round 2": summary(evaluate(cols, ids <= 4, ids >= 5), ids >= 5),
            "train round 2 -> test round 1": summary(evaluate(cols, ids >= 5, ids <= 4), ids <= 4)}

    # ---- apply to the clean image ---------------------------------------------------------
    B, X0, votes, veto, vm, F0 = features(a.clean, a.image)
    # The phantoms only teach "baseball vs. other ball"; clutter that no class-aware model
    # responded to is outside their support. So the learned rule is applied where the
    # phantoms live: candidates with >= `min_votes` pieces of evidence (before any veto).
    cols = [FEATS.index(f) for f in GROUPS[a.features]]
    Xall, X0 = Xall[:, cols], X0[:, cols]
    model = fit(Xall[inp], y[inp], a.l2)
    p0 = predict(model, X0)
    sel = np.where(votes >= a.min_votes)[0]
    keep, _ = pool(B[sel].tolist(), p0[sel] + 0.01 * votes[sel], 0.4, 0.5, 0.6)
    obj = sel[keep]
    pi_tr = float(y[inp].mean())
    po_raw = p0[obj]
    po, pi_hat = prior_shift(po_raw, pi_tr)
    rng = np.random.default_rng(0)
    boot = []
    idx_in = np.where(inp)[0]
    for _ in range(a.boot):
        bi = rng.choice(idx_in, len(idx_in))
        pb = predict(fit(Xall[bi], y[bi], a.l2), X0[obj])
        pb = prior_shift(pb[rng.choice(len(pb), len(pb))], float(y[bi].mean()))[0]
        boot.append([pb.sum(), (pb >= 0.5).sum()])
    boot = np.array(boot)
    final_idx = set(F0["pool_index"])
    out["clean"] = dict(
        n_objects=int(len(obj)), expected_count=round(float(po.sum()), 1),
        expected_count_no_prior_shift=round(float(po_raw.sum()), 1),
        prior_phantoms=round(pi_tr, 3), prior_estimated=round(pi_hat, 3),
        poisson_binomial_sd=round(float(np.sqrt((po * (1 - po)).sum())), 1),
        boot_ci95_expected=[round(float(v), 1) for v in np.percentile(boot[:, 0], [2.5, 97.5])],
        count_p50=int((po >= 0.5).sum()), count_p80=int((po >= 0.8).sum()),
        count_p95=int((po >= 0.95).sum()), count_p20=int((po >= 0.2).sum()),
        boot_ci95_p50=[int(v) for v in np.percentile(boot[:, 1], [2.5, 97.5])],
        hand_rule_count=int(F0["count"]),
        hand_rule_expected_true=round(float(sum(
            po[list(obj).index(i)] for i in F0["pool_index"] if i in set(obj.tolist()))), 1),
        in_both=int(sum(i in final_idx for i in obj[po >= 0.5])),
        phantom_support=dict(
            votes_ge2_baseball=round(float(np.mean([r["x"] is not None for r in rows
                                                    if r["kind"] == "baseball"])), 3)))
    out["weights"] = {f: round(float(w), 2) for f, w in zip(GROUPS[a.features], model[0][1:])}
    order = np.argsort(-po)
    acc = order[po[order] >= 0.5]
    boxes = B[obj[acc]].tolist()
    img = load_image(a.image)
    col = [(0, 90, 255) if q >= 0.95 else (0, 170, 0) if q >= 0.8 else (255, 140, 0) for q in po[acc]]
    draw_boxes(img, boxes, f"{a.out_dir}/{a.tag}.png", scale=3, colors=col,
               title=f"{a.tag}: {len(boxes)} baseballs (blue p>=.95, green p>=.8, orange p>=.5)")
    contact_sheet(img, B[obj[order[:420]]].tolist(), [f"{q:.2f}" for q in po[order[:420]]],
                  f"{a.out_dir}/{a.tag}_crops.png", cell=56, cols=30)
    out.update(count=len(boxes), boxes=boxes, prob=po[acc].round(4).tolist(),
               pool_index=obj[acc].tolist(), all_prob=p0.round(4).tolist(), source="phantom_fusion")
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    print("phantoms", out["n"], "images", out["n_images"])
    print("hand rule      ", out["hand_rule"])
    for g, v in out["loo"].items():
        print(f"LOO {g:18s}", v)
    for g, v in out.get("cross_round", {}).items():
        print(g, v)
    print("clean", out["clean"])
    print("weights", out["weights"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--features", default="no size/lightness", choices=list(GROUPS))
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--tag", default="f3_phantom_fusion")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
