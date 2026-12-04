"""Partial identification of the count, and how scene context closes the gap.

What the phantoms teach us (ph1/ph2): the models tell three *appearance* classes apart
    S  a ball with visible red stitching        (baseball phantoms)
    W  a white ball without visible stitching    (blank phantoms: stitching inpainted away)
    O  any other ball                            (decoy phantoms)
but a W object can be a baseball seen from its plain side / too small or hidden for the
stitching to show, or a white marble. Appearance cannot decide; so, with object-level
evidence only, the number of baseballs is *partially identified* (Manski-style bounds):

    n w_S  <=  N  <=  n (w_S + w_W)

where (w_S, w_W, w_O) are the weights of the mixture of the three phantom-measured response
densities f_S, f_W, f_O that best explains the image (EM; the densities are fixed).

Context closes the gap. Let b_i = 1 if object i is a baseball. A baseball shows stitching
with probability rho, a non-baseball ball is white with probability omega:

    p(x_i | b_i = 1) = rho f_S(x_i) + (1 - rho) f_W(x_i)
    p(x_i | b_i = 0) = omega f_W(x_i) + (1 - omega) f_O(x_i)

With one global prior P(b_i = 1) = pi the three parameters (pi, rho, omega) map to only two
free mixture weights: a one-dimensional set of parameters fits equally well (that is the
interval above). If the prior varies in space -- piles and buckets are homogeneous --

    theta_i = (kappa pi + sum_{j != i} w_ij q_j) / (kappa + sum_{j != i} w_ij)

then W objects that sit among S objects and W objects that sit among O objects pull rho and
omega apart, and the model is identified. EM alternates q_i (posterior of b_i), theta_i,
rho, omega. (sigma, kappa) are picked by the leave-one-out pseudo-likelihood; no labels.

Because such a model can have two self-consistent solutions ("all W are baseballs" /
"none are"), EM is started from both ends and both fixed points are reported.
"""
import argparse
import glob

import numpy as np
from scipy.optimize import minimize

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from h1_context_count import kernel, match
from ph3_phantom_fusion import FEATS, GROUPS, features, phantom_rows
from x2_pool import pool

CLASSES = ["baseball", "blank", "decoy"]         # appearance classes S, W, O


def fit_softmax(X, y, l2=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    Y = np.eye(3)[y]
    cw = len(y) / (3 * np.bincount(y, minlength=3))          # balanced classes -> uniform prior
    sw = cw[y]

    def nll(w):
        Wm = w.reshape(3, -1)
        s = Z @ Wm.T
        s -= s.max(1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        g = ((np.exp(lp) - Y) * sw[:, None]).T @ Z
        reg = Wm.copy()
        reg[:, 0] = 0
        return -(sw * (lp * Y).sum(1)).sum() + 0.5 * l2 * (reg ** 2).sum(), (g + l2 * reg).ravel()

    r = minimize(nll, np.zeros(3 * Z.shape[1]), jac=True, method="L-BFGS-B")
    return r.x.reshape(3, -1), mu, sd


def lik(model, X):
    """Class likelihoods up to a common factor (balanced training = uniform prior)."""
    Wm, mu, sd = model
    s = np.c_[np.ones(len(X)), (X - mu) / sd] @ Wm.T
    s -= s.max(1, keepdims=True)
    p = np.exp(s)
    return p / p.sum(1, keepdims=True)


def build(run, image, model, cols, min_votes, use_veto=False):
    """use_veto: candidates vetoed by the counter itself (f1_fuse.py: the verifier is sure of
    another ball, or the colour is outside the baseball range) are kept as objects of class O.
    The appearance model does not see colour, so without this coloured balls leak in."""
    B, X, votes, veto, vm, F = features(run, image)
    f = lik(model, X[:, cols])
    named = X[:, FEATS.index("ver_named_other")] + X[:, FEATS.index("ver_other_ball")]
    other = (votes < min_votes) & (named >= 0.8)      # context only: surely another kind of ball
    sel = np.where((votes >= min_votes) | other)[0]
    prio = (votes >= min_votes) * 10 + votes + 0.5 * vm
    keep, _ = pool(B[sel].tolist(), prio[sel], 0.4, 0.5, 0.6)
    obj = sel[keep]
    if use_veto:      # second pass for elongated boxes on one ball: centres closer than half a ball
        c = (B[obj, :2] + B[obj, 2:]) / 2
        big = np.maximum(B[obj, 2] - B[obj, 0], B[obj, 3] - B[obj, 1])
        ok = np.ones(len(obj), bool)
        for i in range(len(obj)):                     # obj is in priority order
            if ok[i]:
                d = np.linalg.norm(c - c[i], axis=1)
                dup = (d < 0.5 * np.minimum(big, big[i])) & (np.arange(len(obj)) > i)
                ok[dup] = False
        obj = obj[ok]
    fx = other[obj] | (veto[obj].astype(bool) if use_veto else False)
    fo = f[obj].copy()
    fo[fx] = [0, 0, 1]
    return dict(boxes=B[obj], f=fo, fixed=fx, lr=fo[:, 0], votes=votes[obj], pool_index=obj,
                hand=np.isin(obj, F["pool_index"]), F=F)


def mixture3(f, iters=500):
    w = np.ones(3) / 3
    for _ in range(iters):
        r = f * w
        r /= r.sum(1, keepdims=True) + 1e-12
        w = r.mean(0)
    return w, r


def context_em(f, fixed, W, kappa, init, iters=600, rho_fixed=None):
    ev = ~fixed
    w, r = mixture3(f[ev])
    q = np.zeros(len(f))
    q[ev] = r[:, 0] + (r[:, 1] if init == "high" else 0)
    rho = float(np.clip(w[0] / (w[0] + (w[1] if init == "high" else 0) + 1e-9), 0.05, 0.99))
    om = float(np.clip((0 if init == "high" else w[1]) / (w[2] + (0 if init == "high" else w[1])
                                                           + 1e-9), 0.01, 0.95))
    pi = float(q[ev].mean())
    if rho_fixed is not None:
        rho = rho_fixed
    for _ in range(iters):
        th = np.clip((kappa * pi + W @ q) / (kappa + W.sum(1)), 1e-4, 1 - 1e-4)
        a_ = rho * f[:, 0] + (1 - rho) * f[:, 1]
        c_ = om * f[:, 1] + (1 - om) * f[:, 2]
        qn = th * a_ / (th * a_ + (1 - th) * c_ + 1e-12)
        qn[fixed] = 0
        if rho_fixed is None:
            rho = float(np.clip((qn[ev] * rho * f[ev, 0] / (a_[ev] + 1e-12)).sum()
                                / (qn[ev].sum() + 1e-9), 0.02, 0.999))
        om = float(np.clip(((1 - qn[ev]) * om * f[ev, 1] / (c_[ev] + 1e-12)).sum()
                           / ((1 - qn[ev]).sum() + 1e-9), 0.001, 0.98))
        pi = float(qn[ev].mean())
        done = np.abs(qn - q).max() < 1e-7
        q = 0.5 * q + 0.5 * qn
        if done:
            break
    th = np.clip((kappa * pi + W @ q) / (kappa + W.sum(1)), 1e-4, 1 - 1e-4)
    a_ = rho * f[:, 0] + (1 - rho) * f[:, 1]
    c_ = om * f[:, 1] + (1 - om) * f[:, 2]
    pl = float(np.log(th * a_ + (1 - th) * c_ + 1e-12)[ev].sum())
    return dict(q=q, theta=th, rho=rho, omega=om, pi=pi, pl=pl)


def profile(O, sigma, kappa, rhos):
    """Profile pseudo-likelihood over rho (omega free): how well does context pin the count?"""
    W = kernel(O["boxes"], sigma)
    ev = ~O["fixed"]
    w, _ = mixture3(O["f"][ev])
    res = []
    for rho in rhos:
        best = None
        for init in ("low", "high"):
            r = context_em(O["f"], O["fixed"], W, kappa, init, rho_fixed=rho)
            if best is None or r["pl"] > best["pl"]:
                best = r
        res.append(dict(rho=round(float(rho), 3), count=round(float(best["q"][ev].sum()), 1),
                        pl=round(best["pl"], 2), omega=round(best["omega"], 3)))
    return res


def solve(O, sigmas, kappas):
    """Best (sigma, kappa) by pseudo-likelihood; both basins at that setting."""
    best, grid = None, {}
    for s in sigmas:
        W = kernel(O["boxes"], s)
        for k in kappas:
            for init in ("low", "high"):
                r = context_em(O["f"], O["fixed"], W, k, init)
                grid[f"sigma{s}_kappa{k}_{init}"] = dict(
                    pl=round(r["pl"], 2), count=round(float(r["q"][~O["fixed"]].sum()), 1),
                    rho=round(r["rho"], 3), omega=round(r["omega"], 3))
                if best is None or r["pl"] > best[0]["pl"]:
                    best = (r, s, k, init)
    r, s, k, init = best
    other = context_em(O["f"], O["fixed"], kernel(O["boxes"], s), k, "high" if init == "low" else "low")
    return r, other, dict(sigma=s, kappa=k, init=init), grid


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
    kind = np.array([CLASSES.index(r["kind"]) for r in rows])
    image = np.array([r["image"] for r in rows])
    inp = np.array([r["x"] is not None for r in rows])
    X = np.array([r["x"] if r["x"] is not None else [0.0] * len(FEATS) for r in rows])
    cols = [FEATS.index(f) for f in GROUPS[a.features]]

    def analyse(run, image_path, train):
        model = fit_softmax(X[train & inp][:, cols], kind[train & inp], a.l2)
        O = build(run, image_path, model, cols, a.min_votes, a.veto)
        ev = ~O["fixed"]
        w, r3 = mixture3(O["f"][ev])
        r, alt, hp, grid = solve(O, a.sigmas, a.kappas)
        return O, w, r3, r, alt, hp, grid

    out = dict(config=vars(a), n_phantoms={c: int((kind == j).sum()) for j, c in enumerate(CLASSES)},
               n_images=len(spikes))
    # appearance classifier on unseen spiked images (confusion matrix, rows = truth)
    conf = np.zeros((3, 4))
    for sp in spikes:
        te = image == sp
        m = fit_softmax(X[~te & inp][:, cols], kind[~te & inp], a.l2)
        pr = lik(m, X[te & inp][:, cols]).argmax(1)
        for t_, p_ in zip(kind[te & inp], pr):
            conf[t_, p_] += 1
        for t_ in kind[te & ~inp]:
            conf[t_, 3] += 1                                   # not proposed with >= 1 model
    out["appearance_confusion"] = dict(rows=["S baseball", "W blank", "O decoy"],
                                       cols=["S", "W", "O", "missed"], counts=conf.tolist(),
                                       row_norm=(conf / conf.sum(1, keepdims=True)).round(3).tolist())

    # ---- clean image -----------------------------------------------------------------------
    O, w, r3, r, alt, hp, grid = analyse(a.clean, a.image, np.ones(len(rows), bool))
    ev = ~O["fixed"]
    n = int(ev.sum())
    q = r["q"]

    def cnt(v):
        v = v[ev]
        return dict(expected=round(float(v.sum()), 1), sd=round(float(np.sqrt((v * (1 - v)).sum())), 1),
                    n_p50=int((v >= 0.5).sum()), n_p80=int((v >= 0.8).sum()),
                    n_p95=int((v >= 0.95).sum()))

    out["clean"] = dict(
        n_objects=n, n_context_only=int(O["fixed"].sum()),
        mixture_weights=dict(S=round(float(w[0]), 3), W=round(float(w[1]), 3), O=round(float(w[2]), 3)),
        bounds=[round(float(n * w[0]), 1), round(float(n * (w[0] + w[1])), 1)],
        context=cnt(q), context_other_basin=cnt(alt["q"]),
        rho=round(r["rho"], 3), omega=round(r["omega"], 3),
        rho_other_basin=round(alt["rho"], 3), omega_other_basin=round(alt["omega"], 3),
        pl=round(r["pl"], 2), pl_other_basin=round(alt["pl"], 2), hyper=hp,
        pl_no_context=round(float(np.log((O["f"][ev] * w).sum(1)).sum()), 2),
        hand_rule=int(O["F"]["count"]), hand_rule_expected_true=round(float(q[O["hand"]].sum()), 1),
        W_resolved=dict(n_W=round(float(r3[:, 1].sum()), 1),
                        as_baseball=round(float((r3[:, 1] * q[ev]).sum()), 1)))
    out["grid"] = grid
    out["profile"] = profile(O, hp["sigma"], hp["kappa"],
                             [0.999, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4])
    pmax = max(p["pl"] for p in out["profile"])
    inside = [p["count"] for p in out["profile"] if pmax - p["pl"] <= 1.92]
    out["clean"]["profile_interval_1.92"] = [min(inside), max(inside)]
    # bootstrap: resample phantoms (calibration) and objects' classifier, keep hyper-parameters
    rng = np.random.default_rng(0)
    idx_in = np.where(inp)[0]
    boot = []
    Wk = None
    for _ in range(a.boot):
        bi = rng.choice(idx_in, len(idx_in))
        if len(set(kind[bi])) < 3:
            continue
        Ob = build(a.clean, a.image, fit_softmax(X[bi][:, cols], kind[bi], a.l2), cols, a.min_votes, a.veto)
        e = ~Ob["fixed"]
        wb, _ = mixture3(Ob["f"][e])
        rb = context_em(Ob["f"], Ob["fixed"], kernel(Ob["boxes"], hp["sigma"]), hp["kappa"], hp["init"])
        boot.append([e.sum() * wb[0], e.sum() * (wb[0] + wb[1]), rb["q"][e].sum(),
                     (rb["q"][e] >= 0.5).sum()])
    boot = np.array(boot)
    for j, nm in enumerate(("lower", "upper", "context_expected", "context_n_p50")):
        out["clean"][f"boot_ci95_{nm}"] = [round(float(v), 1) for v in
                                           np.percentile(boot[:, j], [2.5, 97.5])]

    # ---- spiked images, leave-one-image-out ------------------------------------------------
    acc = {c: [] for c in CLASSES}
    th_blank, q_blank, per = [], [], []
    pile = dict(q=[], truth=[], kind=[])
    for sp in spikes:
        S = load_json(sp)["phantoms"]
        Os, ws, _, rs, _, hps, _ = analyse(sp.replace("spike", "run")[:-5], sp[:-5] + ".png", image != sp)
        m = match(Os, S)
        e = ~Os["fixed"]
        # the clean image analysed with exactly the same model (paired comparison)
        Oc, wc, _, rc, _, _, _ = analyse(a.clean, a.image, image != sp)
        ec = ~Oc["fixed"]
        for p, j in zip(S, m):
            if "truth_baseball" in p:
                pile["q"].append(float(rs["q"][j]) if j >= 0 else 0.0)
                pile["truth"].append(bool(p["truth_baseball"])), pile["kind"].append(p["kind"])
        per.append(dict(image=sp, k_baseball=sum(p["kind"] == "baseball" for p in S),
                        k_truth=sum(p.get("truth_baseball", p["kind"] == "baseball") for p in S),
                        clean_context=round(float(rc["q"][ec].sum()), 1),
                        clean_lower=round(float(ec.sum() * wc[0]), 1),
                        clean_upper=round(float(ec.sum() * (wc[0] + wc[1])), 1),
                        k_blank=sum(p["kind"] == "blank" for p in S),
                        context=round(float(rs["q"][e].sum()), 1),
                        lower=round(float(e.sum() * ws[0]), 1),
                        upper=round(float(e.sum() * (ws[0] + ws[1])), 1),
                        hand_rule=int(Os["F"]["count"])))
        for p, j in zip(S, m):
            acc[p["kind"]].append(float(rs["q"][j]) if j >= 0 else 0.0)
            if p["kind"] == "blank" and j >= 0:
                th_blank.append(float(rs["theta"][j])), q_blank.append(float(rs["q"][j]))
    out["phantoms"] = {c: dict(n=len(v), accept=round(float((np.array(v) >= 0.5).mean()), 3),
                               mean_q=round(float(np.mean(v)), 3)) for c, v in acc.items()}
    th_blank, q_blank = np.array(th_blank), np.array(q_blank)
    if len(th_blank):
        med = float(np.median(th_blank))
        out["phantoms"]["blank_by_context"] = dict(
            theta_median=round(med, 3),
            accept_low_theta=round(float((q_blank[th_blank <= med] >= 0.5).mean()), 3),
            accept_high_theta=round(float((q_blank[th_blank > med] >= 0.5).mean()), 3))
    kb = np.array([p["k_baseball"] for p in per], float)
    kw = np.array([p["k_blank"] for p in per], float)
    c0 = out["clean"]
    out["differential"] = dict(
        k_baseball=kb.tolist(), k_blank=kw.tolist(),
        k_truth=[p["k_truth"] for p in per],
        d_lower=[round(p["lower"] - p["clean_lower"], 1) for p in per],
        d_upper=[round(p["upper"] - p["clean_upper"], 1) for p in per],
        d_context=[round(p["context"] - p["clean_context"], 1) for p in per],
        d_hand=[p["hand_rule"] - c0["hand_rule"] for p in per])
    D = out["differential"]
    D["mae_lower_vs_k"] = round(float(np.abs(np.array(D["d_lower"]) - kb).mean()), 1)
    D["mae_upper_vs_k_plus_blank"] = round(float(np.abs(np.array(D["d_upper"]) - kb - kw).mean()), 1)
    kt = np.array(D["k_truth"], float)
    D["mae_hand_vs_k"] = round(float(np.abs(np.array(D["d_hand"]) - kt).mean()), 1)
    D["mae_context_vs_truth"] = round(float(np.abs(np.array(D["d_context"]) - kt).mean()), 1)
    D["bias_hand"] = round(float((np.array(D["d_hand"]) - kt).mean()), 1)
    D["bias_context"] = round(float((np.array(D["d_context"]) - kt).mean()), 1)
    if pile["q"]:
        pq, pt, pk = np.array(pile["q"]), np.array(pile["truth"]), np.array(pile["kind"])
        out["piles"] = dict(
            n=len(pq), accuracy=round(float(((pq >= 0.5) == pt).mean()), 3),
            W_in_baseball_pile=dict(n=int(((pk == "blank") & pt).sum()),
                                    called_baseball=round(float((pq[(pk == "blank") & pt] >= 0.5).mean()), 3)),
            W_in_marble_pile=dict(n=int(((pk == "blank") & ~pt).sum()),
                                  called_baseball=round(float((pq[(pk == "blank") & ~pt] >= 0.5).mean()), 3)),
            S_in_baseball_pile=dict(n=int((pk == "baseball").sum()),
                                    called_baseball=round(float((pq[pk == "baseball"] >= 0.5).mean()), 3)),
            O_in_marble_pile=dict(n=int((pk == "decoy").sum()),
                                  called_baseball=round(float((pq[pk == "decoy"] >= 0.5).mean()), 3)))
    out["per_image"] = per

    # ---- outputs ---------------------------------------------------------------------------
    order = np.argsort(-q)
    accd = order[(q[order] >= 0.5) & ev[order]]
    boxes = O["boxes"][accd].tolist()
    img = load_image(a.image)
    post3 = np.zeros((len(q), 3))
    post3[ev] = r3
    col = [(0, 90, 255) if post3[i, 0] >= 0.5 else (0, 170, 0) for i in accd]
    draw_boxes(img, boxes, f"{a.out_dir}/{a.tag}.png", scale=3, colors=col,
               title=f"{a.tag}: {len(boxes)} baseballs (blue = stitching seen, green = by context)")
    shown = order[ev[order]]
    contact_sheet(img, O["boxes"][shown].tolist(),
                  [f"{q[i]:.2f} {'SWO'[post3[i].argmax()]}" for i in shown],
                  f"{a.out_dir}/{a.tag}_crops.png", cell=56, cols=30)
    out.update(count=len(boxes), boxes=boxes, prob=q[accd].round(4).tolist(),
               pool_index=O["pool_index"][accd].tolist(), source="partial_id_context",
               objects=dict(boxes=O["boxes"].round(2).tolist(), q=q.round(4).tolist(),
                            q_other_basin=alt["q"].round(4).tolist(), theta=r["theta"].round(4).tolist(),
                            post_SWO=post3.round(4).tolist(), fixed=O["fixed"].tolist(),
                            hand=O["hand"].tolist(), votes=O["votes"].tolist()))
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    for k_ in ("n_phantoms", "appearance_confusion", "clean", "profile", "phantoms", "piles", "differential"):
        if k_ not in out:
            continue
        print(k_, out[k_])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--features", default="no size/lightness", choices=list(GROUPS))
    ap.add_argument("--no_veto", dest="veto", action="store_false")
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--kappas", type=float, nargs="+", default=[0.5, 1, 2, 4, 8, 1e6])
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--tag", default="h2_partial_id")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
