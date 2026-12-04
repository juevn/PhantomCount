"""Context as an instrument: point-identifying the count without a self-consistent loop.

Appearance leaves the count partially identified (h2_partial_id.py): a white ball without
visible stitching (W) may or may not be a baseball. Let c_i be a *context* measurement of
object i that never looks at object i itself -- here the share of stitched balls (S) among
its confidently classified neighbours (S or O; W neighbours are ignored, so nothing is fed
back). Assume (exclusion restriction)

    c_i is independent of the appearance of i given whether i is a baseball,

i.e. baseballs that hide their stitching lie where the other baseballs lie, and white
marbles lie where the other non-baseballs lie. Then the context distribution of baseballs,
F_b, can be read off the S objects and that of non-baseballs, F_n, off the O objects, and

    F_W = lambda F_b + (1 - lambda) F_n

identifies the baseball share lambda of the W objects whenever F_b != F_n (mixture
proportion estimation with known components; for a binary c this is the Rogan-Gladen
formula). The count is  N = N_S + lambda N_W, inside the appearance-only bounds by
construction. The pile phantoms (ph1b) test the estimator against known truth.
"""
import argparse
import glob
import os

import numpy as np
from scipy.stats import chi2 as chi2_dist

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from h1_context_count import kernel, match
from h2_partial_id import CLASSES, build, fit_softmax, mixture3
from ph3_phantom_fusion import FEATS, GROUPS, phantom_rows


def context(boxes, P, sigma):
    """Leave-one-out share of S among confidently classified neighbours; also the evidence mass."""
    W = kernel(boxes, sigma)
    nS, nO = W @ P[:, 0], W @ P[:, 2]
    return (nS + 1e-9) / (nS + nO + 2e-9), nS + nO


def bins_of(c, mass, n_bins, m_min):
    b = np.minimum((c * n_bins).astype(int), n_bins - 1) + 1     # 1 .. n_bins
    b[mass < m_min] = 0                                          # 0: no informative neighbours
    return b


def hist(b, w, nb):
    h = np.array([w[b == k].sum() for k in range(nb)]) + 0.5     # add-half smoothing
    return h / h.sum()


def mpe(hw, Fb, Fn):
    """ML mixture proportion on binned data."""
    lam = 0.5
    for _ in range(500):
        r = lam * Fb / (lam * Fb + (1 - lam) * Fn)
        lam = float((hw * r).sum() / max(hw.sum(), 1e-9))
    return lam


def estimate(boxes, P, sigma, n_bins, m_min, idx=None, ext=None, mode="geometric"):
    """mode: geometric (neighbour statistic) | mllm (hidden-object question, `ext`) | both."""
    c, mass = context(boxes, P, sigma)
    b = bins_of(c, mass, n_bins, m_min)
    nb = n_bins + 1
    if mode != "geometric":
        be = bins_of(np.asarray(ext, float), np.ones(len(P)), n_bins, 0) - 1          # 0 .. n_bins-1
        b, nb = (be, n_bins) if mode == "mllm" else (b * n_bins + be, (n_bins + 1) * n_bins)
    if idx is None:
        idx = np.arange(len(P))
    Pi, bi = P[idx], b[idx]
    Fb, Fn = hist(bi, Pi[:, 0], nb), hist(bi, Pi[:, 2], nb)
    hw = np.array([Pi[bi == k, 1].sum() for k in range(nb)])
    lam = mpe(hw, Fb, Fn)
    fit = lam * Fb + (1 - lam) * Fn
    # over-identification test of the exclusion restriction: n_bins equations, one unknown
    G = float(2 * (hw[hw > 0] * np.log(hw[hw > 0] / (hw.sum() * fit[hw > 0]))).sum())
    dof = max(int((hw > 0.5).sum()) - 2, 1)
    post = lam * Fb[b] / (lam * Fb[b] + (1 - lam) * Fn[b])        # P(baseball | W, context)
    NS, NW = Pi[:, 0].sum(), Pi[:, 1].sum()
    return dict(lam=lam, N=float(NS + lam * NW), NS=float(NS), NW=float(NW), Fb=Fb, Fn=Fn,
                FW=hw / max(hw.sum(), 1e-9), tv=float(0.5 * np.abs(Fb - Fn).sum()), post=post,
                q=P[:, 0] + P[:, 1] * post, c=c, mass=mass, G=G, dof=dof,
                p_overid=float(chi2_dist.sf(G, dof)))


def stratified(boxes, P, fixed, sigma, n_bins, m_min, K=4, min_S=5.0, idx=None, edges=None, unresolved=None):
    """Size-stratified version of `estimate`. Whether stitching can be seen depends on the size of a
    ball, and so may its surroundings, so the exclusion restriction is only asked to hold among balls
    of similar size: within each size stratum F_b is read off the stitched objects of that stratum.
    A stratum with fewer than `min_S` stitched objects is *unresolved* (the sensor is blind there):
    its plain balls are bounded by [0, all], and the point takes the baseball share of the resolved strata."""
    c, mass = context(boxes, P, sigma)
    b = bins_of(c, mass, n_bins, m_min)
    nb = n_bins + 1
    side = (boxes[:, 2:] - boxes[:, :2]).max(1)
    if edges is None:
        edges = np.r_[0, np.quantile(side[~fixed], np.arange(1, K) / K), 1e9]
    if idx is not None:
        b, P, side, fixed = b[idx], P[idx], side[idx], fixed[idx]
    Fn = hist(b, P[:, 2], nb)
    Nres = nres = Wun = Sun = 0.0
    rows = []
    post, unres = np.zeros(len(P)), np.zeros(len(P), bool)
    for k_, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        m = ~fixed & (side >= lo) & (side < hi)
        NS, NW = float(P[m, 0].sum()), float(P[m, 1].sum())
        lam = None
        # `unresolved` (indices of strata) overrides the rule; only used to compare two sensors on the same strata
        if (NS >= min_S) if unresolved is None else (k_ not in unresolved):
            Fb = hist(b[m], P[m, 0], nb)
            hw = np.array([P[m & (b == k), 1].sum() for k in range(nb)])
            lam = mpe(hw, Fb, Fn)
            fit = lam * Fb + (1 - lam) * Fn                      # the same over-identification test, inside the stratum
            G_ = float(2 * (hw[hw > 0] * np.log(hw[hw > 0] / (hw.sum() * fit[hw > 0]))).sum())
            p_over = float(chi2_dist.sf(G_, max(int((hw > 0.5).sum()) - 2, 1)))
            post[m] = lam * Fb[b[m]] / (lam * Fb[b[m]] + (1 - lam) * Fn[b[m]])
            Nres, nres = Nres + NS + lam * NW, nres + NS + NW
        else:
            Wun, Sun = Wun + NW, Sun + NS
            unres[m] = True
        rows.append(dict(size=[round(float(lo), 1), round(float(min(hi, side.max())), 1)], n=int(m.sum()),
                         N_S=round(NS, 1), N_W=round(NW, 1), lam=None if lam is None else round(float(lam), 3),
                         p_overid=None if lam is None else round(p_over, 4)))
    share = Nres / max(nres, 1e-9)
    # alternative for the unresolved strata: the baseball share of the nearest resolved stratum (in size)
    res = [k for k, r_ in enumerate(rows) if r_["lam"] is not None]
    sh = lambda r_: (r_["N_S"] + r_["lam"] * r_["N_W"]) / max(r_["N_S"] + r_["N_W"], 1e-9)
    N_near = Nres + Sun + sum(r_["N_W"] * sh(rows[min(res, key=lambda j: abs(j - k))])
                              for k, r_ in enumerate(rows) if r_["lam"] is None) if res else Nres + Sun
    post[unres] = share
    return dict(N=Nres + Sun + share * Wun, lo=Nres + Sun, hi=Nres + Sun + Wun, share=share, W_unresolved=Wun,
                N_resolved=Nres, n_resolved=nres, strata=rows, q=P[:, 0] + P[:, 1] * post, unresolved=unres,
                N_nearest=N_near)


def crowding(xy, size, boxes, skip=None):
    """Number of other objects whose centre lies within two diameters."""
    c = (boxes[:, :2] + boxes[:, 2:]) / 2
    d = np.linalg.norm(c - np.asarray(xy, float), axis=1)
    near = d <= 2.0 * size
    if skip is not None and skip >= 0:
        near[skip] = False
    return int(near.sum())


def fit_completeness(rows, kind):
    """P(a pasted ball of this kind ends up as a counted object | size, crowding), visible >= 0.5."""
    from sklearn.linear_model import LogisticRegression
    R = [r for r in rows if r[0] == kind and r[2] >= 0.5]
    Xc = np.array([[r[1], min(r[3], 8)] for r in R], float)
    y = np.array([r[4] for r in R], int)
    if y.min() == y.max():
        return lambda Z: np.full(len(Z), float(y.mean()))
    m = LogisticRegression(C=1.0).fit(Xc, y)
    return lambda Z: np.clip(m.predict_proba(np.c_[Z[:, 0], np.minimum(Z[:, 1], 8)])[:, 1], 0.3, 1.0)


def complete(boxes, P, post, fixed, cS, cW):
    """Horvitz-Thompson count: every counted object stands for 1 / completeness objects."""
    size = (boxes[:, 2:] - boxes[:, :2]).max(1)
    Z = np.array([[size[i], crowding((boxes[i, :2] + boxes[i, 2:]) / 2, size[i], boxes, i)] for i in range(len(boxes))])
    ev = ~fixed
    return float((P[ev, 0] / cS(Z[ev]) + post[ev] * P[ev, 1] / cW(Z[ev])).sum())


def main(a):
    spikes = sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s),
                    key=lambda s: int(s.split("spike")[-1][:-5]))
    spikes = [s for s in spikes if glob.glob(s.replace("spike", "run")[:-5] + "/f1_fusion.json")]
    rows = [r for sp in spikes for r in phantom_rows(sp, sp.replace("spike", "run")[:-5], sp[:-5] + ".png")]
    kind = np.array([CLASSES.index(r["kind"]) for r in rows])
    image = np.array([r["image"] for r in rows])
    inp = np.array([r["x"] is not None for r in rows])
    X = np.array([r["x"] if r["x"] is not None else [0.0] * len(FEATS) for r in rows])
    cols = [FEATS.index(f) for f in GROUPS[a.features]]

    def objects(run, image_path, train):
        O = build(run, image_path, fit_softmax(X[train][:, cols], kind[train], a.l2), cols, a.min_votes, a.veto)
        ev = ~O["fixed"]
        P = np.zeros((len(ev), 3))
        if a.appearance == "object":
            # object-only sensor (v3_object_only.py): P(stitching seen) with the surroundings hidden.
            # No fusion model and no neighbours enter the appearance class (Prop. 3: purity of S).
            sc = np.asarray(load_json(f"{run}/scores/{a.obj_tag}.json")["score"], float)[O["pool_index"]]
            P[ev, 0], P[ev, 1] = sc[ev], 1 - sc[ev]
            w = P[ev].mean(0)
            O["lr"] = np.where(ev, sc, 0.0)
        else:
            w, r3 = mixture3(O["f"][ev])
            P[ev] = r3
        P[~ev] = [0, 0, 1]
        return O, P, w

    def ext_scores(path, boxes):
        try:
            J = load_json(path)
        except FileNotFoundError:
            return None
        look = {tuple(np.round(b_, 1)): s_ for b_, s_ in zip(J["boxes"], J["score"])}
        got = [look.get(tuple(np.round(b_, 1))) for b_ in boxes]
        return None if any(g is None for g in got) else np.asarray(got, float)

    O, P, w = objects(a.clean, a.image, inp)
    os.makedirs(f"{a.dir}/objects", exist_ok=True)
    save_json(dict(boxes=O["boxes"].round(2).tolist()), f"{a.dir}/objects/clean.json")
    n = int((~O["fixed"]).sum())
    r = estimate(O["boxes"], P, a.sigma, a.bins, a.m_min)
    out = dict(config=vars(a), n_images=len(spikes), n_objects=n,
               n_phantoms={c: int((kind == j).sum()) for j, c in enumerate(CLASSES)},
               mixture_weights=dict(zip("SWO", np.round(w, 3).tolist())),
               bounds=[round(r["NS"], 1), round(r["NS"] + r["NW"], 1)], sweep={})
    for s in a.sigmas:
        for nb in (2, a.bins, 6):
            e = estimate(O["boxes"], P, s, nb, a.m_min)
            out["sweep"][f"sigma{s}_bins{nb}"] = dict(lam=round(e["lam"], 3), N=round(e["N"], 1),
                                                      tv=round(e["tv"], 3), p_overid=round(e["p_overid"], 4))
            st_ = stratified(O["boxes"], P, O["fixed"], s, nb, a.m_min, a.strata)      # the same sweep for the stratified estimate
            out["sweep"][f"sigma{s}_bins{nb}"].update(N_strat=round(st_["N"], 1), strat_lo=round(st_["lo"], 1), strat_hi=round(st_["hi"], 1))
    # bootstrap: phantoms (appearance model) and objects (context distributions) both resampled
    rng = np.random.default_rng(0)
    idx_in = np.where(inp)[0]
    boot = []
    for _ in range(a.boot):
        bi = rng.choice(idx_in, len(idx_in))
        if a.appearance == "object":          # no appearance model to refit: objects are resampled below
            Ob, Pb = O, P
        else:
            Ob = build(a.clean, a.image, fit_softmax(X[bi][:, cols], kind[bi], a.l2), cols, a.min_votes, a.veto)
            e_ = ~Ob["fixed"]
            _, r3 = mixture3(Ob["f"][e_])
            Pb = np.zeros((len(e_), 3))
            Pb[e_], Pb[~e_] = r3, [0, 0, 1]
        eb = estimate(Ob["boxes"], Pb, a.sigma, a.bins, a.m_min, rng.integers(0, len(Pb), len(Pb)))
        boot.append([eb["NS"], eb["NS"] + eb["NW"], eb["N"], eb["lam"]])
    boot = np.array(boot)
    ci = lambda v: [round(float(q_), 1 if v.max() > 2 else 3) for q_ in np.percentile(v, [2.5, 97.5])]
    q = r["q"]
    hand = O["hand"]
    out.update(
        sigma=a.sigma, lam=round(r["lam"], 3), lam_ci95=ci(boot[:, 3]), N_S=round(r["NS"], 1),
        N_W=round(r["NW"], 1), N=round(r["N"], 1), ci95=ci(boot[:, 2]),
        ci95_lower_bound=ci(boot[:, 0]), ci95_upper_bound=ci(boot[:, 1]),
        union_interval95=[ci(boot[:, 0])[0], ci(boot[:, 1])[1]],
        separation_tv=round(r["tv"], 3), overid_G=round(r["G"], 2), overid_dof=r["dof"],
        overid_p=round(r["p_overid"], 4),
        F_baseball=r["Fb"].round(3).tolist(), F_other=r["Fn"].round(3).tolist(), F_W=r["FW"].round(3).tolist(),
        bin_labels=["no neighbours"] + [f"{k / a.bins:.2f}-{(k + 1) / a.bins:.2f}" for k in range(a.bins)],
        n_q50=int((q >= 0.5).sum()), hand_rule=int(hand.sum()),
        hand_rule_expected_true=round(float(q[hand].sum()), 1),
        expected_missed_by_hand_rule=round(float(q[~hand].sum()), 1))

    # ---- does the context of stitched balls depend on their size? (the pooled estimator assumes not) ----
    sd_side = (O["boxes"][:, 2:] - O["boxes"][:, :2]).max(1)
    sd_b = bins_of(*context(O["boxes"], P, a.sigma), a.bins, a.m_min)
    sd_s = np.where(P[:, 0] >= 0.5)[0]
    sd_tv = lambda small: 0.5 * float(np.abs(hist(sd_b[sd_s[small]], np.ones(int(small.sum())), a.bins + 1)
                                              - hist(sd_b[sd_s[~small]], np.ones(int((~small).sum())), a.bins + 1)).sum())
    sd_small = sd_side[sd_s] < np.median(sd_side[sd_s])
    sd_obs = sd_tv(sd_small)
    sd_perm = [sd_tv(rng.permutation(sd_small)) for _ in range(2000)]
    out["size_dependence"] = dict(n_stitched=int(len(sd_s)), median_size=round(float(np.median(sd_side[sd_s])), 1),
                                  tv_small_vs_large=round(sd_obs, 3), permutation_p=round(float(np.mean(np.array(sd_perm) >= sd_obs)), 4),
                                  stitched_share_by_size={f"{lo}-{hi}": [int(((sd_side >= lo) & (sd_side < hi) & ~O["fixed"]).sum()),
                                                                        round(float(P[(sd_side >= lo) & (sd_side < hi) & ~O["fixed"], 0].mean()), 3)]
                                                          for lo, hi in ((0, 9), (9, 11), (11, 14), (14, 17), (17, 99))})

    # ---- tag and probe: balls whose classified neighbours are (almost) all stitched are, by their
    # context, baseballs; how often does such a ball show stitching itself, as a function of size?
    tp = {}
    for lo, hi in ((0, 11), (11, 14), (14, 17), (17, 99)):
        m_ = ~O["fixed"] & (sd_side >= lo) & (sd_side < hi)
        tp[f"{lo}-{hi}"] = dict(tagged=[int((m_ & (sd_b == a.bins)).sum()), round(float(P[m_ & (sd_b == a.bins), 0].mean()), 3) if (m_ & (sd_b == a.bins)).any() else None],
                               other_context=[int((m_ & (sd_b == 1)).sum()), round(float(P[m_ & (sd_b == 1), 0].mean()), 3) if (m_ & (sd_b == 1)).any() else None])
    out["tag_and_probe"] = tp

    # ---- size-stratified estimate: where is the count identified, and where is the sensor blind? ----
    out["stratified"] = {}
    for K in (2, 3, 4, 5):
        st = stratified(O["boxes"], P, O["fixed"], a.sigma, a.bins, a.m_min, K)
        bs = np.array([[v[k] for k in ("N", "lo", "hi")] for v in
                       (stratified(O["boxes"], P, O["fixed"], a.sigma, a.bins, a.m_min, K,
                                   idx=rng.integers(0, len(P), len(P))) for _ in range(a.boot))])
        out["stratified"][str(K)] = dict(
            N=round(st["N"], 1), ci95=ci(bs[:, 0]), N_nearest=round(st["N_nearest"], 1), unresolved_interval=[round(st["lo"], 1), round(st["hi"], 1)],
            unresolved_interval_ci95=[ci(bs[:, 1])[0], ci(bs[:, 2])[1]], share_resolved=round(st["share"], 3),
            W_unresolved=round(st["W_unresolved"], 1), N_resolved=round(st["N_resolved"], 1),
            n_resolved=round(st["n_resolved"], 1), strata=st["strata"])

    # ---- robustness (optional): the same estimator with a larger model as the object-only sensor.
    # Scored through a server (v3_object_only.py --base_url); nothing above or below depends on it.
    alt = f"{a.clean}/scores/{a.obj_tag}_q38.json"
    if a.appearance == "object" and os.path.exists(alt):
        sa = np.asarray(load_json(alt)["score"], float)[O["pool_index"]]
        ev_ = ~O["fixed"]
        Pa = np.zeros_like(P)
        Pa[ev_, 0], Pa[ev_, 1], Pa[~ev_, 2] = sa[ev_], 1 - sa[ev_], 1
        ea = estimate(O["boxes"], Pa, a.sigma, a.bins, a.m_min)
        sa_ = stratified(O["boxes"], Pa, O["fixed"], a.sigma, a.bins, a.m_min, a.strata)
        s8_ = stratified(O["boxes"], P, O["fixed"], a.sigma, a.bins, a.m_min, a.strata)
        un_ = np.asarray(s8_["unresolved"], bool)
        # like for like: the strata that the 8B sensor leaves unresolved are left unresolved here too
        sb_ = stratified(O["boxes"], Pa, O["fixed"], a.sigma, a.bins, a.m_min, a.strata,
                         unresolved=[k_ for k_, r_ in enumerate(s8_["strata"]) if r_["lam"] is None])
        both = (P[ev_, 0] >= 0.5) & (sa[ev_] >= 0.5)
        out["larger_sensor"] = dict(
            model="Qwen3.8-27B", seen=int((sa[ev_] >= 0.5).sum()), N_S=round(float(sa[ev_].sum()), 1),
            seen_by_both=int(both.sum()), seen_by_either=int(((P[ev_, 0] >= 0.5) | (sa[ev_] >= 0.5)).sum()),
            agree=round(float(((P[ev_, 0] >= 0.5) == (sa[ev_] >= 0.5)).mean()), 3),
            seen_among_unresolved=[int((un_ & ev_ & (sa >= 0.5)).sum()), int((un_ & ev_).sum())],
            seen_by_size={f"{lo}-{hi}": [int((ev_ & (sd_side >= lo) & (sd_side < hi)).sum()),
                                         round(float((sa[ev_ & (sd_side >= lo) & (sd_side < hi)] >= 0.5).mean()), 3),
                                         round(float((P[ev_ & (sd_side >= lo) & (sd_side < hi), 0] >= 0.5).mean()), 3)]
                          for lo, hi in ((0, 11), (11, 14), (14, 17), (17, 99))},
            pooled_N=round(ea["N"], 1), N=round(sa_["N"], 1), unresolved_interval=[round(sa_["lo"], 1), round(sa_["hi"], 1)],
            N_resolved=round(sa_["N_resolved"], 1), n_resolved=round(sa_["n_resolved"], 1), W_unresolved=round(sa_["W_unresolved"], 1),
            lowest_stratum=sa_["strata"][0],
            same_strata=dict(N=round(sb_["N"], 1), interval=[round(sb_["lo"], 1), round(sb_["hi"], 1)], share=round(sb_["share"], 3),
                             N_resolved=round(sb_["N_resolved"], 1), W_unresolved=round(sb_["W_unresolved"], 1)))

    # ---- second instrument: an MLLM asked about the hidden object (v2_context.py) -----------
    ext = ext_scores(f"{a.clean}/scores/{a.ctx_tag}.json", np.round(O["boxes"], 2))
    if ext is not None:
        out["mllm_context"] = {}
        for mode in ("mllm", "both"):
            e = estimate(O["boxes"], P, a.sigma, a.bins, a.m_min, ext=ext, mode=mode)
            bb = [estimate(O["boxes"], P, a.sigma, a.bins, a.m_min, rng.integers(0, len(P), len(P)),
                           ext=ext, mode=mode)["N"] for _ in range(a.boot)]
            out["mllm_context"][mode] = dict(
                lam=round(e["lam"], 3), N=round(e["N"], 1), ci95_objects_only=ci(np.array(bb)),
                tv=round(e["tv"], 3), overid_G=round(e["G"], 2), overid_dof=e["dof"],
                overid_p=round(e["p_overid"], 4), F_baseball=e["Fb"].round(3).tolist(),
                F_other=e["Fn"].round(3).tolist(), F_W=e["FW"].round(3).tolist(),
                agree_with_geometric=round(float(((e["q"] >= 0.5) == (q >= 0.5)).mean()), 3))
        cgeo = r["c"]
        okm = r["mass"] >= a.m_min
        out["mllm_context"]["corr_with_geometric"] = round(float(np.corrcoef(cgeo[okm], ext[okm])[0, 1]), 3)

    # ---- spiked images, appearance model fitted without the image under test ---------------
    per, pile, acc = [], dict(q=[], truth=[], kind=[]), {c: [] for c in CLASSES}
    comp = []                 # (kind, size, visible, crowding, counted as an object)
    pile_m = dict(q=[], truth=[], kind=[], score=[])
    for sp in spikes:
        tr = inp & (image != sp)
        S = load_json(sp)["phantoms"]
        Os, Ps, _ = objects(sp.replace("spike", "run")[:-5], sp[:-5] + ".png", tr)
        tag_ = os.path.basename(sp)[:-5]
        save_json(dict(boxes=Os["boxes"].round(2).tolist()), f"{a.dir}/objects/{tag_}.json")
        exs = ext_scores(f"{a.dir}/scores/{a.ctx_tag}_{tag_}.json", np.round(Os["boxes"], 2))
        if exs is not None:
            em = estimate(Os["boxes"], Ps, a.sigma, a.bins, a.m_min, ext=exs, mode="mllm")
            for p, j in zip(S, match(Os, S)):
                if "truth_baseball" in p and j >= 0:
                    pile_m["q"].append(float(em["q"][j])), pile_m["truth"].append(bool(p["truth_baseball"]))
                    pile_m["kind"].append(p["kind"]), pile_m["score"].append(float(exs[j]))
        es = estimate(Os["boxes"], Ps, a.sigma, a.bins, a.m_min)
        Oc, Pc, _ = objects(a.clean, a.image, tr)
        ec = estimate(Oc["boxes"], Pc, a.sigma, a.bins, a.m_min)
        ss_ = stratified(Os["boxes"], Ps, Os["fixed"], a.sigma, a.bins, a.m_min, a.strata)
        sc_ = stratified(Oc["boxes"], Pc, Oc["fixed"], a.sigma, a.bins, a.m_min, a.strata)
        m = match(Os, S)
        for p, j in zip(S, m):
            qj = float(es["q"][j]) if j >= 0 else 0.0
            acc[p["kind"]].append(qj)
            comp.append((p["kind"], float(p["size"]), float(p.get("visible", 1.0)),
                         crowding((p["x"], p["y"]), p["size"], Os["boxes"], int(j)), int(j >= 0)))
            if "truth_baseball" in p:
                pile["q"].append(qj), pile["truth"].append(bool(p["truth_baseball"])), pile["kind"].append(p["kind"])
        kt = sum(p.get("truth_baseball", p["kind"] == "baseball") for p in S)
        per.append(dict(image=sp, piles=any("truth_baseball" in p for p in S),
                        k_baseball=sum(p["kind"] == "baseball" for p in S),
                        k_blank=sum(p["kind"] == "blank" for p in S), k_truth=int(kt),
                        dN=round(es["N"] - ec["N"], 1), dN_strat=round(ss_["N"] - sc_["N"], 1),
                        d_lower=round(es["NS"] - ec["NS"], 1),
                        d_upper=round(es["NS"] + es["NW"] - ec["NS"] - ec["NW"], 1),
                        d_hand=int(Os["hand"].sum() - Oc["hand"].sum()),
                        lam=round(es["lam"], 3), lam_clean=round(ec["lam"], 3), N_clean=round(ec["N"], 1)))
    out["per_image"] = per
    out["phantoms"] = {c: dict(n=len(v), mean_q=round(float(np.mean(v)), 3),
                               accept=round(float((np.array(v) >= 0.5).mean()), 3)) for c, v in acc.items() if v}

    def summ(sel, key, truth):
        d = np.array([p[key] - p[truth] for p in per if sel(p)], float)
        return dict(n=len(d), mae=round(float(np.abs(d).mean()), 1), bias=round(float(d.mean()), 1)) if len(d) else None

    out["differential"] = dict(
        free_lower_vs_baseballs=summ(lambda p: not p["piles"], "d_lower", "k_baseball"),
        free_hand_vs_baseballs=summ(lambda p: not p["piles"], "d_hand", "k_baseball"),
        free_context_vs_baseballs=summ(lambda p: not p["piles"], "dN", "k_baseball"),
        free_stratified_vs_baseballs=summ(lambda p: not p["piles"], "dN_strat", "k_baseball"),
        piles_stratified_vs_truth=summ(lambda p: p["piles"], "dN_strat", "k_truth"),
        piles_context_vs_truth=summ(lambda p: p["piles"], "dN", "k_truth"),
        piles_hand_vs_truth=summ(lambda p: p["piles"], "d_hand", "k_truth"),
        piles_lower_vs_truth=summ(lambda p: p["piles"], "d_lower", "k_truth"),
        clean_N_over_models=[round(float(np.mean([p["N_clean"] for p in per])), 1),
                             round(float(np.std([p["N_clean"] for p in per])), 1)])
    if pile["q"]:
        pq, pt, pk = np.array(pile["q"]), np.array(pile["truth"]), np.array(pile["kind"])
        g = lambda m_: dict(n=int(m_.sum()), mean_q=round(float(pq[m_].mean()), 3),
                            called_baseball=round(float((pq[m_] >= 0.5).mean()), 3))
        out["piles"] = dict(n=len(pq), accuracy=round(float(((pq >= 0.5) == pt).mean()), 3),
                            W_in_baseball_pile=g((pk == "blank") & pt), W_in_marble_pile=g((pk == "blank") & ~pt),
                            S_in_baseball_pile=g(pk == "baseball"), O_in_marble_pile=g(pk == "decoy"))

    if pile_m["q"]:
        pq, pt, pk, ps_ = (np.array(pile_m[k]) for k in ("q", "truth", "kind", "score"))
        g = lambda m_: dict(n=int(m_.sum()), mean_score=round(float(ps_[m_].mean()), 3),
                            score_says_baseball=round(float((ps_[m_] >= 0.5).mean()), 3),
                            called_baseball=round(float((pq[m_] >= 0.5).mean()), 3))
        out["piles_mllm_context"] = dict(
            n=len(pq), accuracy=round(float(((pq >= 0.5) == pt).mean()), 3),
            W_in_baseball_pile=g((pk == "blank") & pt), W_in_marble_pile=g((pk == "blank") & ~pt),
            S_in_baseball_pile=g(pk == "baseball"), O_in_marble_pile=g(pk == "decoy"))

    # ---- completeness (artificial-star test): how many baseballs are never counted at all? ----
    cS, cW = fit_completeness(comp, "baseball"), fit_completeness(comp, "blank")
    N_c = complete(O["boxes"], P, r["post"], O["fixed"], cS, cW)
    rb = np.random.default_rng(1)
    fac = []
    for _ in range(200):
        cb = [comp[k] for k in rb.integers(0, len(comp), len(comp))]
        fac.append(complete(O["boxes"], P, r["post"], O["fixed"], fit_completeness(cb, "baseball"),
                            fit_completeness(cb, "blank")) / r["N"])
    rel = float(np.hypot(boot[:, 2].std() / boot[:, 2].mean(), np.std(fac) / np.mean(fac)))
    cv = [c_ for c_ in comp if c_[2] >= 0.5]
    tab = {}
    for kd in ("baseball", "blank"):
        for lo, hi in ((7, 10), (10, 13), (13, 16), (16, 21)):
            for cr, nm in ((lambda c_: c_ <= 2, "free"), (lambda c_: c_ > 2, "crowded")):
                v = [c_[4] for c_ in cv if c_[0] == kd and lo <= c_[1] < hi and cr(c_[3])]
                tab[f"{kd} {lo}-{hi}px {nm}"] = [len(v), round(float(np.mean(v)), 3) if v else None]
    out.update(N_complete=round(N_c, 1), N_complete_ci95=[round(N_c * (1 - 1.96 * rel), 1), round(N_c * (1 + 1.96 * rel), 1)],
               completeness_factor=round(N_c / r["N"], 3), completeness_table=tab,
               completeness_overall={kd: round(float(np.mean([c_[4] for c_ in cv if c_[0] == kd])), 3)
                                     for kd in ("baseball", "blank")})

    # ---- phantom scenes: whole images with known truth (ph1d_make_scene.py) -----------------
    scenes = []
    for sc in sorted(glob.glob(f"{a.dir}/scene[0-9]*.json"),
                     key=lambda s: (len(os.path.basename(s)), s)):
        if not os.path.basename(sc)[5:-5].isdigit():     # scene3_boxes.json etc.
            continue
        run = sc.replace("scene", "srun")[:-5]
        if not glob.glob(run + "/a1_tile_audit.json"):       # pipeline run not finished
            continue
        if a.appearance == "object" and not os.path.exists(f"{run}/scores/{a.obj_tag}.json"):
            continue
        J = load_json(sc)
        S = J["phantoms"]
        Os, Ps, ws = objects(run, sc[:-5] + ".png", inp)
        # `boxes` is the pool handed to the context sensor; the exact boxes, the veto and the appearance
        # classes are kept for the post-hoc source audit (ph15_source_audit.py)
        save_json(dict(boxes=Os["boxes"].round(2).tolist(), appearance=a.appearance, boxes_exact=Os["boxes"].tolist(),
                       fixed=Os["fixed"].tolist(), P=Ps.tolist()),
                  f"{a.dir}/objects/{os.path.basename(sc)[:-5]}.json")
        es = estimate(Os["boxes"], Ps, a.sigma, a.bins, a.m_min)
        m = match(Os, S) if S else np.zeros(0, int)
        qk, pk = {}, {}
        for p, j in zip(S, m):
            key = ("stitched" if p["kind"] == "baseball" else "other ball" if p["kind"] == "decoy" else
                   "plain side, baseball pile" if p["truth_baseball"] else "white, marble pile")
            qk.setdefault(key, []).append(float(es["q"][j]) if j >= 0 else 0.0)
            if j >= 0:      # appearance (S, W, O) and context posterior of the matched object
                pk.setdefault(key, []).append(Ps[j].tolist() + [float(es["post"][j])])
        fb = np.asarray(Os["F"]["boxes"], float).reshape(-1, 4)
        fc = (fb[:, :2] + fb[:, 2:]) / 2
        hit = np.array([(np.linalg.norm(fc - [p["x"], p["y"]], axis=1) <= 0.5 * p["size"]).any() for p in S], bool)
        tb = np.array([p["truth_baseball"] for p in S], bool)
        cfg = J.get("config", {})
        ho = bool(cfg.get("held_out", False))     # which sources are balls no phantom was made from
        d = dict(scene=sc, held_out=ho, held_out_part=(cfg.get("held_out_part", "both") if ho else "none"),
                 group=cfg.get("group", ""), seed=cfg.get("seed"), jpeg_of=cfg.get("jpeg_of"),
                 truth=int(J["n_truth_baseball"]), n_stitched=int(J["n_stitched"]),
                 truth_visible_half=int(sum(p["truth_baseball"] and p["visible"] >= 0.5 for p in S)),
                 N=round(es["N"], 1), lam=round(es["lam"], 3),
                 lam_truth=round(J["n_blank_in_baseball_pile"] / max(J["n_blank_in_baseball_pile"] + J["n_blank_in_marble_pile"], 1), 3),
                 bounds=[round(es["NS"], 1), round(es["NS"] + es["NW"], 1)], overid_p=round(es["p_overid"], 4),
                 hand_rule=int(Os["F"]["count"]), hand_true_pos=int((hit & tb).sum()),
                 hand_false_pos=int(Os["F"]["count"] - (hit & tb).sum()),
                 mean_q={k: [len(v), round(float(np.mean(v)), 3)] for k, v in qk.items()},
                 mean_P_post={k: np.round(np.mean(v, 0), 3).tolist() for k, v in pk.items()},
                 N_complete=round(complete(Os["boxes"], Ps, es["post"], Os["fixed"], cS, cW), 1))
        sside = (Os["boxes"][:, 2:] - Os["boxes"][:, :2]).max(1)
        d["stitched_seen_by_size"] = {f"{lo}-{hi}": [int(sum(1 for p, j in zip(S, m) if j >= 0 and p["kind"] == "baseball" and lo <= sside[j] < hi)),
                                                   round(float(np.mean([Ps[j, 0] for p, j in zip(S, m) if j >= 0 and p["kind"] == "baseball" and lo <= sside[j] < hi] or [np.nan])), 3)]
                                      for lo, hi in ((0, 11), (11, 14), (14, 17), (17, 99))}
        d["stratified"] = {}
        for K in (2, 3, 4, 5):
            st = stratified(Os["boxes"], Ps, Os["fixed"], a.sigma, a.bins, a.m_min, K)
            d["stratified"][str(K)] = dict(N=round(st["N"], 1), lo=round(st["lo"], 1), hi=round(st["hi"], 1),
                                           N_nearest=round(st["N_nearest"], 1),
                                           W_unresolved=round(st["W_unresolved"], 1))
        mm = np.array([j for j in m if j >= 0], int)
        un = np.setdiff1d(np.arange(len(es["q"])), mm)
        tbm = np.array([bool(p["truth_baseball"]) for p, j in zip(S, m) if j >= 0], bool)
        d.update(n_objects=int(len(es["q"])), matched=int(len(mm)), matched_distinct=int(len(set(mm.tolist()))),
                 q_sum_true=round(float(es["q"][mm[tbm]].sum()), 1), q_sum_false=round(float(es["q"][mm[~tbm]].sum()), 1),
                 q_sum_unmatched=round(float(es["q"][un].sum()), 1), n_unmatched=int(len(un)),
                 n_unmatched_q50=int((es["q"][un] >= 0.5).sum()), n_q50=int((es["q"] >= 0.5).sum()),
                 P_unmatched=np.round(Ps[un].sum(0), 1).tolist(),
                 unmatched_boxes=np.round(Os["boxes"][un][es["q"][un] >= 0.5], 1).tolist())
        d.update(hand_false_planted=int((hit & ~tb).sum()), n_planted_other=int((~tb).sum()))
        # Prop. 3: impurity of the stitched class, eps = share of the S mass that sits on non-baseballs
        # (white marbles, other balls, duplicates); the estimate should exceed the baseballs among
        # the objects by the factor 1 / (1 - eps)
        isb = np.zeros(len(Ps), bool)
        isb[mm[tbm]] = True
        d.update(eps_S=round(float(Ps[~isb, 0].sum() / max(Ps[:, 0].sum(), 1e-9)), 4), n_baseball_objects=int(isb.sum()),
                 stitch_rate={k: round(float(np.mean(v)), 3) for k, v in
                              {kk: [Ps[j, 0] for p, j in zip(S, m) if j >= 0 and
                                    ("stitched" if p["kind"] == "baseball" else "other ball" if p["kind"] == "decoy" else
                                     "plain side, baseball pile" if p["truth_baseball"] else "white, marble pile") == kk]
                               for kk in ("stitched", "plain side, baseball pile", "white, marble pile")}.items() if v})
        exs = ext_scores(f"{a.dir}/scores/{a.ctx_tag}_{os.path.basename(sc)[:-5]}.json", np.round(Os["boxes"], 2))
        if exs is not None:
            em = estimate(Os["boxes"], Ps, a.sigma, a.bins, a.m_min, ext=exs, mode="mllm")
            d.update(N_mllm_context=round(em["N"], 1), lam_mllm_context=round(em["lam"], 3))
            d.update(q_sum_true_mllm=round(float(em["q"][mm[tbm]].sum()), 1), q_sum_false_mllm=round(float(em["q"][mm[~tbm]].sum()), 1))
        try:
            d["audit_sum"] = load_json(run + "/a1_tile_audit.json")["sum_mllm"]
        except FileNotFoundError:
            pass
        direct = {}
        for f in sorted(glob.glob(run + "/m1_direct_*.json")):
            for r_ in load_json(f)["results"]:
                direct.setdefault(f"{os.path.basename(f)[10:-5]} / {r_['prompt']}", []).append(r_["count"])
        d["direct"] = direct
        d["countgd"] = {os.path.basename(f)[11:-5]: load_json(f)["count"] for f in sorted(glob.glob(run + "/b1_countgd_*.json"))}
        scenes.append(d)
    if scenes:
        out["scenes"] = scenes

    # ---- outputs ---------------------------------------------------------------------------
    order = np.argsort(-q)
    accd = order[q[order] >= 0.5]
    img = load_image(a.image)
    col = [(0, 90, 255) if P[i, 0] >= 0.5 else (0, 170, 0) for i in accd]
    draw_boxes(img, O["boxes"][accd].tolist(), f"{a.out_dir}/{a.tag}.png", scale=3, colors=col,
               title=f"{a.tag}: {len(accd)} baseballs (blue = stitching seen, green = by context)")
    shown = order[~O["fixed"][order]]
    contact_sheet(img, O["boxes"][shown].tolist(), [f"{q[i]:.2f} {'SWO'[P[i].argmax()]}" for i in shown],
                  f"{a.out_dir}/{a.tag}_crops.png", cell=56, cols=30)
    st_main = stratified(O["boxes"], P, O["fixed"], a.sigma, a.bins, a.m_min, a.strata)
    out.update(count=len(accd), boxes=O["boxes"][accd].tolist(), prob=q[accd].round(4).tolist(),
               pool_index=O["pool_index"][accd].tolist(), source="context_instrument",
               objects=dict(boxes=O["boxes"].round(2).tolist(), q=q.round(4).tolist(),
                            q_stratified=st_main["q"].round(4).tolist(), unresolved=st_main["unresolved"].tolist(),
                            post_SWO=P.round(4).tolist(), context=r["c"].round(3).tolist(),
                            context_mass=r["mass"].round(3).tolist(), fixed=O["fixed"].tolist(),
                            hand=hand.tolist(), votes=O["votes"].tolist(),
                            pool_index=O["pool_index"].tolist()))
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    print("phantoms", out["n_phantoms"], " objects", n, " mixture", out["mixture_weights"])
    print("appearance-only bounds", out["bounds"], " ci", out["ci95_lower_bound"], out["ci95_upper_bound"])
    print("bins", out["bin_labels"])
    for k in ("F_baseball", "F_other", "F_W"):
        print(f"  {k:11s}", out[k])
    print(f"lambda {out['lam']} {out['lam_ci95']}  N = {out['N']}  ci95 {out['ci95']}  TV {out['separation_tv']}  "
          f"overid G={out['overid_G']} dof={out['overid_dof']} p={out['overid_p']}")
    print(f"q>=0.5: {out['n_q50']}  hand rule {out['hand_rule']} -> expected true {out['hand_rule_expected_true']}, "
          f"expected missed {out['expected_missed_by_hand_rule']}")
    print(f"completeness-corrected N = {out['N_complete']}  ci95 {out['N_complete_ci95']}  factor {out['completeness_factor']}  "
          f"overall {out['completeness_overall']}")
    print("completeness", out["completeness_table"])
    print("sweep", {k: (v["N"], v["p_overid"]) for k, v in out["sweep"].items()})
    print("phantoms q", out["phantoms"])
    print("differential", out["differential"])
    print("piles", out.get("piles"))
    for d in out.get("scenes", []):
        print("scene", d)
    print("mllm context", out.get("mllm_context"))
    print("piles, mllm context", out.get("piles_mllm_context"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--features", default="no size/lightness", choices=list(GROUPS))
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--l2", type=float, default=1.0)
    ap.add_argument("--sigma", type=float, default=1.5)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.75, 1.0, 1.5, 2.0, 3.0, 4.0])
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--m_min", type=float, default=0.3)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--no_veto", dest="veto", action="store_false",
                    help="do not apply the counter's own colour / other-ball veto")
    ap.add_argument("--appearance", default="fused", choices=["fused", "object"],
                    help="fused: softmax over all pipeline evidence (v1); object: object-only stitching sensor")
    ap.add_argument("--obj_tag", default="obj_st")
    ap.add_argument("--strata", type=int, default=4, help="size strata of the stratified estimate kept per object")
    ap.add_argument("--ctx_tag", default="ctx_q3vl")
    ap.add_argument("--tag", default="h3_instrument")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
