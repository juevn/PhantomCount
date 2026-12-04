"""Latent class fusion: count without ground truth by modelling the models as noisy raters.

Epidemiology has the same problem as we do: several imperfect diagnostic tests, no
gold standard (Hui & Walter 1980); crowdsourcing calls it Dawid & Skene (1979).
Each candidate i has an unknown class z_i (baseball / other ball / clutter ...).
Each "rater" r (a model family) gives a categorical response x_ir. Assuming raters
are conditionally independent given the class,

    p(x_i) = sum_k  pi_k  prod_r  theta_r[k, x_ir]

EM estimates the class prior pi and every rater's response profile theta_r -- i.e.
each model's sensitivity and false-positive behaviour -- from agreement patterns
alone. The posterior p(z_i = baseball | x_i) replaces hand-set voting rules, and

    E[count] = sum_i p_i ,   Var[count] = sum_i p_i (1 - p_i)   (Poisson-binomial)

gives a count with an uncertainty interval. Classes that the verifier cannot name
(light balls it is split on) are handled with the Rogan-Gladen prevalence correction. Runs of the same model at different
zooms / mirror flips are merged into ONE rater with an ordinal response (how many of
its runs fired), so their strong mutual dependence does not violate the assumption.
The number of classes K is chosen by BIC.
"""
import argparse

import cv2
import numpy as np

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from p1_circle_proposals import colour_cues
from x2_pool import pool


def build_features(a, img, P):
    B = np.asarray(P["boxes"], float)
    src = P["sources"]
    n = len(B)

    def cnt(prefixes):
        return np.array([sum(s.startswith(p) for s in ss for p in prefixes) for ss in src])

    def has(prefixes):
        return (cnt(prefixes) > 0).astype(int)

    feats, names, levels = [], [], []

    def add(name, x, lv):
        feats.append(np.asarray(x, int)), names.append(name), levels.append(lv)

    add("point(Molmo2)", np.minimum(cnt(["x1_molmo2"]), 3), ["0", "1", "2", "3+"])
    add("detect(Rex-Omni)", np.minimum(cnt(["x1_rex_det"]), 3), ["0", "1", "2", "3+"])
    vj = [load_json(f) for f in a.verify]
    V = np.stack([np.asarray(j["score"], float) for j in vj], 1)
    pc = np.mean([np.asarray(j["probs"], float) for j in vj], 0)
    grp = np.stack([pc[:, 0], pc[:, 1:4].sum(1), pc[:, 4], pc[:, 5]], 1).argmax(1)
    ver = np.where((V >= 0.5).all(1), 0, grp + 1)       # 0 strong baseball, 1 weak baseball,
    add("verify(Qwen3-VL)", ver,                         # 2 named other, 3 other ball, 4 not ball
        ["baseball x3", "baseball", "tennis/basket/soccer", "other ball", "not a ball"])
    for nm, f in a.extra_verify:
        add(nm, (np.asarray(load_json(f)["score"]) >= 0.5).astype(int), ["no", "yes"])
    ctr = (B[:, :2] + B[:, 2:]) / 2
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    for nm, f in a.peaks:                                # proposal-free maps: peak on the box?
        pk = np.asarray(load_json(f)["boxes"], float).reshape(-1, 4)
        d = np.linalg.norm(ctr[:, None] - ((pk[:, :2] + pk[:, 2:]) / 2)[None], axis=2).min(1)
        add(nm, (d <= 0.5 * np.maximum(side, 10)).astype(int), ["no", "yes"])
    add("OWLv2", has(["x1_owlv2"]), ["no", "yes"])
    add("GroundingDINO", has(["x1_gdino", "x1_llmdet", "x1_mmgdino"]), ["no", "yes"])
    add("Qwen3-VL ground", has(["x1_qwen3vl"]), ["no", "yes"])
    add("exemplar(Rex)", has(["x1_rex_exemplar"]), ["no", "yes"])
    add("Hough circle", has(["p1_circles"]), ["no", "yes"])
    rgb = np.asarray(img)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = np.array([colour_cues(rgb, hsv, c[0], c[1], max(s, 6) / 2)[0]
                      for c, s in zip(ctr, side)])
    q = np.quantile(white, [1 / 3, 2 / 3])
    add("lightness", np.digitize(white, q), ["dark", "mid", "light"])
    return B, np.stack(feats, 1), names, levels, V.mean(1)


def em(X, n_lev, K, rng, iters=300, alpha=1.0, tol=1e-7):
    n, R = X.shape
    resp = rng.dirichlet(np.ones(K), n)
    ll_old = -np.inf
    for _ in range(iters):
        pi = (resp.sum(0) + alpha) / (n + K * alpha)
        theta = []
        for r in range(R):
            t = np.zeros((K, n_lev[r]))
            for v in range(n_lev[r]):
                t[:, v] = resp[X[:, r] == v].sum(0)
            t += alpha
            theta.append(t / t.sum(1, keepdims=True))
        logp = np.log(pi)[None] + sum(np.log(theta[r][:, X[:, r]]).T for r in range(R))
        m = logp.max(1, keepdims=True)
        ll = float((m[:, 0] + np.log(np.exp(logp - m).sum(1))).sum())
        resp = np.exp(logp - m)
        resp /= resp.sum(1, keepdims=True)
        if ll - ll_old < tol * abs(ll):
            break
        ll_old = ll
    return ll, pi, theta, resp


def main(a):
    rng = np.random.default_rng(a.seed)
    img = load_image(a.image)
    P = load_json(a.pool)
    B, X, names, levels, v_mean = build_features(a, img, P)
    n, R = X.shape
    n_lev = [len(l) for l in levels]
    fits = {}
    for K in a.K:
        best = max((em(X, n_lev, K, rng) for _ in range(a.restarts)), key=lambda t: t[0])
        n_par = (K - 1) + K * sum(l - 1 for l in n_lev)
        fits[K] = (best, -2 * best[0] + n_par * np.log(n))
        print(f"K={K}: loglik {best[0]:.1f}  BIC {fits[K][1]:.1f}")
    K = a.force_K or min(fits, key=lambda k: fits[k][1])
    (ll, pi, theta, resp), bic = fits[K]

    # ---- name the latent classes with the class-specific rater (the crop verifier):
    #   definite : the verifier says "baseball" for most members
    #   ambiguous: light-coloured, usually pointed at by the pointing MLLM, but the verifier
    #              is split (small / blurred / occluded balls, white marbles)
    #   other    : everything else (other balls, clutter)
    r_pt, r_ver, r_li = 0, names.index("verify(Qwen3-VL)"), names.index("lightness")
    p_point = 1 - np.array([theta[r_pt][k, 0] for k in range(K)])
    p_bb = np.array([theta[r_ver][k, :2].sum() for k in range(K)])
    p_light = np.array([theta[r_li][k, 2] for k in range(K)])
    is_bb = p_bb >= 0.5
    is_amb = ~is_bb & (p_point >= 0.5) & (p_light >= 0.5)
    post_def, post_amb = resp[:, is_bb].sum(1), resp[:, is_amb].sum(1)
    post_oth = 1 - post_def - post_amb

    # ---- Rogan-Gladen prevalence correction inside the ambiguous class.
    # A rater with sensitivity Se and false-positive rate Fp that fires on a fraction q of a
    # group implies a true prevalence  (q - Fp) / (Se - Fp).  Se is measured on the definite
    # baseballs, Fp on the "other" classes (both EM estimates, no labels). Raters disagree
    # because Se is lower on hard balls (spectrum bias), so we report the whole range.
    rg = {}
    for r in range(R):
        if names[r] in ("OWLv2", "Hough circle", "lightness", "Qwen3.6-27B"):
            continue                                   # not class-specific enough
        posv = (X[:, r] <= 1) if r == r_ver else (X[:, r] > 0)
        se = (post_def * posv).sum() / max(post_def.sum(), 1e-9)
        fp = (post_oth * posv).sum() / max(post_oth.sum(), 1e-9)
        q = (post_amb * posv).sum() / max(post_amb.sum(), 1e-9)
        if se - fp > 0.3:
            rg[names[r]] = dict(se=round(float(se), 3), fp=round(float(fp), 3),
                                q=round(float(q), 3),
                                prevalence=round(float(np.clip((q - fp) / (se - fp), 0, 1)), 3))
    prev = np.array([v["prevalence"] for v in rg.values()])
    n_amb = float(post_amb.sum())
    amb = dict(n_ambiguous=round(n_amb, 1), prevalence_by_rater=rg,
               prevalence_median=round(float(np.median(prev)), 3),
               prevalence_range=[round(float(prev.min()), 3), round(float(prev.max()), 3)])
    post = post_def                                    # per-object decision uses definite only
    exp_count, sd = float(post.sum()), float(np.sqrt((post * (1 - post)).sum()))
    est = exp_count + n_amb * np.median(prev)
    est_lo, est_hi = exp_count + n_amb * prev.min(), exp_count + n_amb * prev.max()
    sel = np.where(post >= 0.5)[0]
    keep, _ = pool(B[sel].tolist(), post[sel] + 0.01 * v_mean[sel], a.iou, a.center_frac, a.contain)
    idx = sel[keep]
    idx = idx[np.argsort(-post[idx])]
    final = B[idx].tolist()
    tag = a.tag
    col = [(0, 90, 255) if post[i] >= 0.95 else (0, 170, 0) if post[i] >= 0.8 else (255, 140, 0)
           for i in idx]
    draw_boxes(img, final, f"{a.out_dir}/{tag}.png", scale=3, colors=col,
               title=f"{tag}: {len(final)} baseballs  (blue p>=.95, green p>=.8, orange p>=.5)")
    contact_sheet(img, final, [f"{post[i]:.2f}" for i in idx], f"{a.out_dir}/{tag}_crops.png",
                  cell=56, cols=30)
    profile = {names[r]: {levels[r][v]: [round(float(theta[r][k, v]), 3) for k in range(K)]
                          for v in range(n_lev[r])} for r in range(R)}
    # sensitivity / false-positive rate of each rater's "positive" response, as estimated by EM
    w_b, w_o = post_def, post_oth
    rates = {}
    for r in range(R):
        posv = X[:, r] > 0 if names[r] != "verify(Qwen3-VL)" else X[:, r] <= 1
        if names[r] == "lightness":
            posv = X[:, r] == 2
        rates[names[r]] = dict(sensitivity=round(float((w_b * posv).sum() / w_b.sum()), 3),
                               false_pos_rate=round(float((w_o * posv).sum() / w_o.sum()), 3))
    save_json(dict(config=vars(a), count=len(final), expected_count=round(exp_count, 1),
                   estimate=round(float(est), 1),
                   estimate_range=[round(float(est_lo), 1), round(float(est_hi), 1)],
                   ambiguous=amb, ambiguous_classes=[int(k) for k in np.where(is_amb)[0]],
                   posterior_ambiguous=post_amb.tolist(),
                   count_sd=round(sd, 1),
                   ci95=[round(exp_count - 1.96 * sd, 1), round(exp_count + 1.96 * sd, 1)],
                   K=int(K), bic={str(k): round(float(v[1]), 1) for k, v in fits.items()},
                   class_prior=[round(float(x), 3) for x in pi],
                   baseball_classes=[int(k) for k in np.where(is_bb)[0]],
                   count_by_posterior={str(t): int((post >= t).sum()) for t in (0.5, 0.8, 0.95)},
                   rater_rates=rates, profile=profile, boxes=final, pool_index=idx.tolist(),
                   posterior=post.tolist(), source="latent_class"), f"{a.out_dir}/{tag}.json")
    print(f"[{tag}] K={K} prior {np.round(pi, 3)} baseball classes {np.where(is_bb)[0].tolist()}")
    for k, v in rates.items():
        print(f"   {k:20s} sens {v['sensitivity']:.2f}  fpr {v['false_pos_rate']:.2f}")
    print(f"[{tag}] ambiguous class {np.where(is_amb)[0].tolist()}: {n_amb:.0f} candidates; "
          f"Rogan-Gladen prevalence {dict((k, v['prevalence']) for k, v in rg.items())}")
    print(f"[{tag}] estimate {est:.0f}  range [{est_lo:.0f}, {est_hi:.0f}]")
    print(f"[{tag}] definite: expected {exp_count:.1f} +- {sd:.1f}; hard count {len(final)}; "
          f"by posterior {dict((t, int((post >= t).sum())) for t in (0.5, 0.8, 0.95))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--verify", nargs="+", required=True, help="main verifier, crop contexts")
    ap.add_argument("--extra_verify", nargs=2, action="append", default=[],
                    metavar=("NAME", "JSON"))
    ap.add_argument("--peaks", nargs=2, action="append", default=[], metavar=("NAME", "JSON"))
    ap.add_argument("--K", type=int, nargs="+", default=[2, 3, 4, 5, 6, 7, 8, 9, 10, 12])
    ap.add_argument("--force_K", type=int, default=0)
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--contain", type=float, default=0.6)
    ap.add_argument("--tag", default="f2_latent")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
