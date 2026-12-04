"""Phantom-calibrated count with a spatially varying prior ("local label shift").

Object level.  A logistic model fitted on phantoms (ph3_phantom_fusion.py) turns the responses
of all models into a likelihood ratio  LR_i = p(x_i | baseball) / p(x_i | other ball).

Scene level.   Every rater judges one crop at a time, but the scene is organised: a pile or a
bucket mostly holds one kind of ball. Spatial epidemiology has the same structure (disease
mapping: the local prevalence is smooth in space, Besag et al. 1991). We let the prior of
object i be the kernel-weighted prevalence among its neighbours, shrunk to the global one:

    theta_i = (kappa * pi + sum_{j != i} w_ij q_j) / (kappa + sum_{j != i} w_ij),
    w_ij = exp(-d_ij^2 / (2 (sigma * r_ij)^2)),
    q_i = theta_i LR_i / (theta_i LR_i + 1 - theta_i),      pi = mean_i q_i.

With sigma -> 0 (or kappa -> inf) this is exactly the label-shift EM of Saerens et al.
(2002) with one global prior; the spatial version lets the prior shift *locally*.
(sigma, kappa) are chosen without labels by the leave-one-out pseudo-likelihood
    sum_i log(theta_i LR_i + 1 - theta_i)       (theta_i never uses object i itself),
and the count is  N = sum_i q_i  with Poisson-binomial variance.

Checks that need no human labels
  - homophily: can the neighbours alone predict the object-level decision of a confident
    object? (AUC of theta_i against round(q_i) for objects with |q_i - 0.5| > 0.4)
  - phantoms: every spiked image is scored with a model fitted on the *other* spiked images:
    recall / false acceptance per phantom kind, and differential counting (does the count
    rise by exactly the number of baseballs that were added?)
"""
import argparse
import glob

import numpy as np

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from ph3_phantom_fusion import FEATS, GROUPS, auc, features, fit, phantom_rows, predict
from x2_pool import pool


def build_objects(run, image, model, cols, pi_tr, min_votes):
    """Unique objects of one image with their object-level likelihood ratio."""
    B, X, votes, veto, vm, F = features(run, image)
    p = predict(model, X[:, cols])
    lr = p / (1 - p + 1e-9) * (1 - pi_tr) / pi_tr
    named = X[:, FEATS.index("ver_named_other")] + X[:, FEATS.index("ver_other_ball")]
    # evidence set (phantom support) + balls the verifier is sure are another kind (context only)
    other = (votes < min_votes) & (named >= 0.8)
    sel = np.where((votes >= min_votes) | other)[0]
    prio = (votes >= min_votes) * 10 + votes + 0.5 * vm
    keep, _ = pool(B[sel].tolist(), prio[sel], 0.4, 0.5, 0.6)
    obj = sel[keep]
    fixed = other[obj]                      # context-only objects: q fixed to 0
    return dict(boxes=B[obj], lr=np.where(fixed, 0.0, lr[obj]), fixed=fixed, votes=votes[obj],
                pool_index=obj, hand=np.isin(obj, F["pool_index"]), F=F)


def kernel(boxes, sigma):
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    r = (boxes[:, 2:] - boxes[:, :2]).max(1) / 2
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    W = np.exp(-d ** 2 / (2 * (sigma * (r[:, None] + r[None])) ** 2))
    np.fill_diagonal(W, 0)
    return W


def global_em(lr, fixed, iters=300):
    pi = 0.5
    for _ in range(iters):
        q = pi * lr / (pi * lr + 1 - pi)
        pi = float(q[~fixed].mean())
    return q, pi


def context_em(lr, fixed, W, kappa, iters=300):
    q, pi = global_em(lr, fixed)
    th = np.full(len(lr), pi)
    for _ in range(iters):
        th = (kappa * pi + W @ q) / (kappa + W.sum(1))
        q_new = th * lr / (th * lr + 1 - th)
        q_new[fixed] = 0
        pi = float(q_new[~fixed].mean())
        if np.abs(q_new - q).max() < 1e-6:
            q = q_new
            break
        q = 0.5 * q + 0.5 * q_new          # damping
    pl = float(np.log(th * lr + 1 - th + 1e-12)[~fixed].sum())
    return q, th, pi, pl


def select(O, sigmas, kappas):
    best = None
    grid = {}
    for s in sigmas:
        W = kernel(O["boxes"], s)
        for k in kappas:
            q, th, pi, pl = context_em(O["lr"], O["fixed"], W, k)
            grid[f"sigma{s}_kappa{k}"] = dict(pseudo_loglik=round(pl, 2),
                                              count=round(float(q[~O["fixed"]].sum()), 1))
            if best is None or pl > best[0]:
                best = (pl, s, k, q, th, pi)
    return best, grid


def match(O, phantoms):
    c = (O["boxes"][:, :2] + O["boxes"][:, 2:]) / 2
    side = (O["boxes"][:, 2:] - O["boxes"][:, :2]).max(1)
    idx = []
    for p in phantoms:
        d = np.linalg.norm(c - [p["x"], p["y"]], axis=1)
        m = np.where((d <= 0.5 * p["size"]) & (side <= 2.2 * p["size"]) & (side >= 0.45 * p["size"])
                     & ~O["fixed"])[0]
        idx.append(int(m[np.argmax(O["lr"][m])]) if len(m) else -1)
    return np.array(idx)


def main(a):
    spikes = sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s),
                    key=lambda s: int(s.split("spike")[-1][:-5]))
    rows, ok = [], []
    for sp in spikes:
        try:
            rows += phantom_rows(sp, sp.replace("spike", "run")[:-5], sp[:-5] + ".png")
            ok.append(sp)
        except FileNotFoundError:
            pass
    spikes = ok
    kind = np.array([r["kind"] for r in rows])
    image = np.array([r["image"] for r in rows])
    inp = np.array([r["x"] is not None for r in rows])
    X = np.array([r["x"] if r["x"] is not None else [0.0] * len(FEATS) for r in rows])
    y = (kind == "baseball").astype(float)
    cols = [FEATS.index(f) for f in GROUPS[a.features]]

    def run_image(run, image_path, train):
        model = fit(X[train & inp][:, cols], y[train & inp], a.l2)
        O = build_objects(run, image_path, model, cols, float(y[train & inp].mean()), a.min_votes)
        qg, pig = global_em(O["lr"], O["fixed"])
        (pl, s, k, qc, th, pic), grid = select(O, a.sigmas, a.kappas)
        return O, qg, qc, th, dict(sigma=s, kappa=k, pseudo_loglik=round(pl, 2)), grid

    # ---- clean image --------------------------------------------------------------------
    O, qg, qc, th, hp, grid = run_image(a.clean, a.image, np.ones(len(rows), bool))
    ev = ~O["fixed"]
    conf = ev & (np.abs(qg - 0.5) > 0.4)
    W1 = kernel(O["boxes"], hp["sigma"])
    nb = (W1 @ qg) / (W1.sum(1) + 1e-9)                     # neighbours' object-level opinion
    has_nb = W1.sum(1) > 0.5
    out = dict(config=vars(a), hyper=hp, grid=grid,
               n_objects=int(ev.sum()), n_context_only=int(O["fixed"].sum()),
               homophily=dict(n_confident=int((conf & has_nb).sum()),
                              auc_neighbours_predict_object=round(auc(
                                  nb[conf & has_nb], (qg[conf & has_nb] > 0.5).astype(float)), 3)))

    def counts(q):
        q = q[ev]
        return dict(expected=round(float(q.sum()), 1),
                    sd=round(float(np.sqrt((q * (1 - q)).sum())), 1),
                    n_p50=int((q >= 0.5).sum()), n_p80=int((q >= 0.8).sum()),
                    n_p95=int((q >= 0.95).sum()), n_p20=int((q >= 0.2).sum()))

    out["clean"] = dict(object_level=counts(qg), context=counts(qc),
                        hand_rule=int(O["F"]["count"]),
                        hand_rule_expected_true=round(float(qc[O["hand"]].sum()), 1),
                        moved_up=int(((qc >= 0.5) & (qg < 0.5) & ev).sum()),
                        moved_down=int(((qc < 0.5) & (qg >= 0.5) & ev).sum()))
    # bootstrap over the calibration phantoms (refit, rerun both EMs at the selected hyper)
    rng = np.random.default_rng(0)
    idx_in = np.where(inp)[0]
    boot = []
    for _ in range(a.boot):
        bi = rng.choice(idx_in, len(idx_in))
        Ob = build_objects(a.clean, a.image, fit(X[bi][:, cols], y[bi], a.l2), cols,
                           float(y[bi].mean()), a.min_votes)
        gb = global_em(Ob["lr"], Ob["fixed"])[0]
        cb = context_em(Ob["lr"], Ob["fixed"], kernel(Ob["boxes"], hp["sigma"]), hp["kappa"])[0]
        e = ~Ob["fixed"]
        boot.append([gb[e].sum(), cb[e].sum(), (cb[e] >= 0.5).sum()])
    boot = np.array(boot)
    for j, nm in enumerate(("object_level_expected", "context_expected", "context_n_p50")):
        out["clean"][f"boot_ci95_{nm}"] = [round(float(v), 1) for v in
                                           np.percentile(boot[:, j], [2.5, 97.5])]

    # ---- spiked images: leave-one-image-out ------------------------------------------------
    clean_ctx, clean_obj, clean_hand = out["clean"]["context"], out["clean"]["object_level"], \
        out["clean"]["hand_rule"]
    per, acc = [], {m: {k: [] for k in ("baseball", "blank", "decoy")} for m in
                    ("hand_rule", "object_level", "context")}
    vis, ctxs, kinds_all, qc_all = [], [], [], []
    for sp in spikes:
        S = load_json(sp)["phantoms"]
        Os, g, c, _, hps, _ = run_image(sp.replace("spike", "run")[:-5], sp[:-5] + ".png", image != sp)
        m = match(Os, S)
        e = ~Os["fixed"]
        kb = sum(p["kind"] == "baseball" for p in S)
        per.append(dict(image=sp, k_baseball=kb, k_blank=sum(p["kind"] == "blank" for p in S),
                        hand_rule=int(Os["F"]["count"]), object_level=round(float(g[e].sum()), 1),
                        context=round(float(c[e].sum()), 1), hyper=hps))
        for p, j in zip(S, m):
            acc["hand_rule"][p["kind"]].append(bool(j >= 0 and Os["hand"][j]))
            acc["object_level"][p["kind"]].append(float(g[j]) if j >= 0 else 0.0)
            acc["context"][p["kind"]].append(float(c[j]) if j >= 0 else 0.0)
            vis.append(p.get("visible", 1.0)), ctxs.append(p["context"])
            kinds_all.append(p["kind"]), qc_all.append(float(c[j]) if j >= 0 else 0.0)
    out["phantoms"] = {m: {k: dict(n=len(v), accept=round(float((np.array(v, float) >= 0.5).mean()), 3),
                                   mean_p=round(float(np.mean(np.array(v, float))), 3))
                           for k, v in d.items() if len(v)} for m, d in acc.items()}
    # differential counting: count(spiked) - count(clean) should equal the baseballs added
    kb = np.array([p["k_baseball"] for p in per], float)
    diff = {"hand_rule": np.array([p["hand_rule"] for p in per]) - clean_hand,
            "object_level": np.array([p["object_level"] for p in per]) - clean_obj["expected"],
            "context": np.array([p["context"] for p in per]) - clean_ctx["expected"]}
    out["differential"] = {m: dict(mean_error=round(float((d - kb).mean()), 1),
                                   mean_abs_error=round(float(np.abs(d - kb).mean()), 1),
                                   delta=[round(float(v), 1) for v in d])
                           for m, d in diff.items()}
    out["differential"]["k_baseball"] = kb.tolist()
    out["per_image"] = per
    vis, kinds_all, qc_all = np.array(vis), np.array(kinds_all), np.array(qc_all)
    out["recall_by_visibility"] = {
        nm: dict(n=int(mm.sum()), recall=round(float((qc_all[mm] >= 0.5).mean()), 3))
        for nm, mm in (("visible>=0.9", (kinds_all == "baseball") & (vis >= 0.9)),
                       ("0.7-0.9", (kinds_all == "baseball") & (vis >= 0.7) & (vis < 0.9)),
                       ("0.5-0.7", (kinds_all == "baseball") & (vis >= 0.5) & (vis < 0.7)),
                       ("<0.5", (kinds_all == "baseball") & (vis < 0.5))) if mm.sum()}

    # ---- outputs ---------------------------------------------------------------------------
    order = np.argsort(-qc)
    accd = order[(qc[order] >= 0.5) & ev[order]]
    boxes = O["boxes"][accd].tolist()
    img = load_image(a.image)
    col = [(0, 90, 255) if v >= 0.95 else (0, 170, 0) if v >= 0.8 else (255, 140, 0) for v in qc[accd]]
    draw_boxes(img, boxes, f"{a.out_dir}/{a.tag}.png", scale=3, colors=col,
               title=f"{a.tag}: {len(boxes)} baseballs (blue p>=.95, green p>=.8, orange p>=.5)")
    shown = order[ev[order]]
    contact_sheet(img, O["boxes"][shown].tolist(),
                  [f"{qc[i]:.2f}|{qg[i]:.2f}" for i in shown], f"{a.out_dir}/{a.tag}_crops.png",
                  cell=56, cols=30)
    out.update(count=len(boxes), boxes=boxes, prob=qc[accd].round(4).tolist(),
               prob_object_level=qg[accd].round(4).tolist(), theta=th[accd].round(4).tolist(),
               pool_index=O["pool_index"][accd].tolist(), source="context_count",
               objects=dict(boxes=O["boxes"].round(2).tolist(), q_context=qc.round(4).tolist(),
                            q_object=qg.round(4).tolist(), theta=th.round(4).tolist(),
                            fixed=O["fixed"].tolist(), hand=O["hand"].tolist(),
                            votes=O["votes"].tolist()))
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    for k_ in ("hyper", "homophily", "clean", "phantoms", "differential", "recall_by_visibility"):
        print(k_, out[k_])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--features", default="no size/lightness", choices=list(GROUPS))
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--kappas", type=float, nargs="+", default=[0.5, 1, 2, 4, 8, 1e6])
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--tag", default="h1_context")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
