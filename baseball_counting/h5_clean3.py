"""Clean 3-model counting estimator with Factorized Object-Only 3-Class Sensor.

Eliminates the 6 redundant detectors, Hough, exemplar grafting, DINOv3 dense probe, and the
unmasked 3-crop verifier veto of run_all.sh. Uses ONLY three open-weight models:
  1. Molmo2-8B (pointing, 4 zooms) + Rex-Omni (detection, 4 zooms):
       multi-scale localization via symmetric consistency  n_point + n_detect >= 2.
  2. Qwen3-VL-8B on a grey-masked disc (r = 0.9 ball radii), asked two orthogonal questions:
       - identity  (obj_mc.json: 6-way)  -> suppresses coloured / named other balls
       - stitching (obj_st.json: 4-way)  -> suppresses white marbles
     Combined by exact parameter-free chain rule (conditioned on ball classes unless not-ball >= 0.5):
       q_mc = p_bb + p_oth,  q_st = p_st + p_pw,
       P(S) = p_bb * p_st,   P(W) = q_mc * q_st - P(S),   P(O) = 1 - q_mc * q_st.
     A self-calibrated lightness gate (5th percentile of high-confidence S objects, P(S) >= 0.5)
     assigns dark/coloured marbles to class O using strictly object-only pixels.
  3. Non-iterative size-stratified context instrument (Prop. 1-3, h3_instrument.py).

Produces outputs/h5_clean3.json (and optional --pool_mode 8m -> outputs/h5_clean8.json).
"""
import argparse
import glob
import os

import cv2
import numpy as np

from common import load_image, load_json, save_json
from h3_instrument import bins_of, context, estimate, hist, stratified
from p1_circle_proposals import colour_cues
from x2_pool import pool as nms_pool


def factorized_3cls(pm, ps):
    """Exact parameter-free 3-class [P(S), P(W), P(O)] from masked (r=0.9) mc & stitch probs."""
    pm = np.asarray(pm, float)
    ps = np.asarray(ps, float)
    pm5 = pm[:, :5] / (pm[:, :5].sum(1, keepdims=True) + 1e-12)
    ps3 = ps[:, :3] / (ps[:, :3].sum(1, keepdims=True) + 1e-12)
    q_mc = pm5[:, 0] + pm5[:, 4]
    q_st = ps3[:, 0] + ps3[:, 1]
    p_notO = q_mc * q_st
    p_S = pm5[:, 0] * ps3[:, 0]
    not_ball = (pm[:, 5] >= 0.5) | (ps[:, 3] >= 0.5)
    P = np.c_[p_S, np.maximum(p_notO - p_S, 0.0), np.maximum(1.0 - p_notO, 0.0)]
    P[not_ball] = [0.0, 0.0, 1.0]
    return P


def dedup_centers(B, obj):
    c = (B[obj, :2] + B[obj, 2:]) / 2
    big = np.maximum(B[obj, 2] - B[obj, 0], B[obj, 3] - B[obj, 1])
    ok = np.ones(len(obj), bool)
    for i in range(len(obj)):
        if ok[i]:
            d = np.linalg.norm(c - c[i], axis=1)
            ok[(d < 0.5 * np.minimum(big, big[i])) & (np.arange(len(obj)) > i)] = False
    return obj[ok]


def build_clean_objects(run, img_path, pool_mode="3m", light_pct=5.0):
    """Build object list (boxes, P=[S,W,O], fixed) from pool + obj_mc + obj_st + S-lightness."""
    Pp = load_json(f"{run}/pool.json")
    B = np.asarray(Pp["boxes"], float)
    src = Pp["sources"]
    if len(B) == 0:
        return np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0, bool), np.zeros(0, int)
    pm = np.asarray(load_json(f"{run}/scores/obj_mc.json")["probs"], float)
    ps = np.asarray(load_json(f"{run}/scores/obj_st.json")["probs"], float)
    Pf = factorized_3cls(pm, ps)

    n_pt = np.array([sum(x.startswith("x1_molmo2") for x in ss) for ss in src])
    n_det = np.array([sum(x.startswith("x1_rex_det") for x in ss) for ss in src])
    if pool_mode == "8m" and os.path.exists(f"{run}/f1_fusion.json"):
        F1 = load_json(f"{run}/f1_fusion.json")
        v = np.asarray(F1["all"]["votes"], float)
        loc = v >= 2
    else:
        v = (n_pt + n_det).astype(float)
        loc = v >= 2

    rgb = np.asarray(load_image(img_path))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    ctr = (B[:, :2] + B[:, 2:]) / 2
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    white = np.array([colour_cues(rgb, hsv, c[0], c[1], max(s_, 6) / 2)[0] for c, s_ in zip(ctr, side)])
    ref_S = loc & (Pf[:, 0] >= 0.5)
    w_thr = float(np.percentile(white[ref_S], light_pct)) if ref_S.sum() >= 5 else 0.0
    dark = (white < w_thr) & (Pf[:, 0] < 0.5)

    is_O = (Pf[:, 2] >= 0.5) | dark
    ev = loc & ~is_O
    oth = (loc & is_O) | (~loc & (n_det >= 1) & ((Pf[:, 2] >= 0.8) | dark))
    sel = np.where(ev | oth)[0]
    if len(sel) == 0:
        return np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0, bool), np.zeros(0, int)

    prio = loc * 10 + np.minimum(v, 5) + 0.5 * Pf[:, 0]
    keep, _ = nms_pool(B[sel].tolist(), prio[sel], 0.4, 0.5, 0.6)
    obj = dedup_centers(B, sel[keep])
    fx = ~ev[obj]
    P = Pf[obj].copy()
    P[fx] = [0.0, 0.0, 1.0]
    return B[obj], P, fx, obj


def eval_scene(sc_json, run_, img_path, a):
    J = load_json(sc_json)
    cfg = J["config"]
    T = int(J["n_truth_baseball"])
    boxes, P, fx, _ = build_clean_objects(run_, img_path, a.pool_mode, a.light_pct)
    rec = dict(scene=os.path.basename(sc_json)[:-5], group=cfg.get("group", ""),
               held_out=bool(cfg.get("held_out")), held_out_part=cfg.get("held_out_part", "both"),
               held_out_level=int(cfg.get("held_out_level", 1)) if cfg.get("held_out") else 0,
               jpeg_of=cfg.get("jpeg_of"), seed=cfg.get("seed"), truth=T,
               n_objects=int((~fx).sum()), n_fixed_O=int(fx.sum()))
    if os.path.exists(f"{run_}/a1_tile_audit.json"):
        aj = load_json(f"{run_}/a1_tile_audit.json")
        rec["audit_sum"] = aj.get("sum_mllm", aj.get("audit_total"))
    if os.path.exists(f"{run_}/f1_fusion.json"):
        rec["hand_rule"] = load_json(f"{run_}/f1_fusion.json").get("count")
    direct = {}
    for df in sorted(glob.glob(f"{run_}/m1_direct_*.json")):
        dj = load_json(df)
        for r_ in dj.get("results", []):
            key = f"{r_.get('model', os.path.basename(df))} / {r_.get('prompt', '')}"
            direct.setdefault(key, []).append(r_.get("count"))
    if direct:
        rec["direct"] = direct

    if (~fx).sum() == 0:
        rec.update(N=0.0, bounds=[0.0, 0.0], stratified={str(k): dict(N=0.0, lo=0.0, hi=0.0) for k in (2, 3, 4, 5)})
        return rec

    rp = estimate(boxes, P, a.sigma, a.bins, a.m_min)
    rec.update(N=round(rp["N"], 1), lam=round(rp["lam"], 3), overid_p=round(rp["p_overid"], 4),
               bounds=[round(float(P[~fx, 0].sum()), 1), round(float((P[~fx, 0] + P[~fx, 1]).sum()), 1)],
               stratified={})
    for K in (2, 3, 4, 5):
        rs = stratified(boxes, P, fx, a.sigma, a.bins, a.m_min, K)
        rec["stratified"][str(K)] = dict(N=round(rs["N"], 1), lo=round(rs["lo"], 1), hi=round(rs["hi"], 1),
                                         W_unresolved=round(rs["W_unresolved"], 1), N_nearest=round(rs["N_nearest"], 1))
    # Match to planted truth for impurity eps & decoy pass rate
    S = J.get("phantoms") or []
    if S:
        oc = (boxes[:, :2] + boxes[:, 2:]) / 2
        d = np.linalg.norm(oc[:, None] - np.array([[p["x"], p["y"]] for p in S])[None], axis=2)
        k = d.argmin(1)
        ok = d.min(1) <= 0.5 * np.array([p["size"] for p in S])[k]
        is_bb = np.array([S[j]["truth_baseball"] if o else False for j, o in zip(k, ok)])
        is_dec = np.array([S[j]["kind"] == "decoy" if o else False for j, o in zip(k, ok)])
        rec["eps_S"] = round(float(P[~is_bb, 0].sum() / max(P[:, 0].sum(), 1e-9)), 4)
        rec["decoy_pass_rate"] = round(float((is_dec & ~fx).sum() / max(is_dec.sum(), 1)), 4)
        # Pile breakdown (plain baseball vs white marble)
        q4 = stratified(boxes, P, fx, a.sigma, a.bins, a.m_min, a.strata)["q"]
        for lbl, cond in [
            ("plain_bb_pile", lambda p: p["kind"] == "blank" and p["truth_baseball"] and p.get("context") == "pile"),
            ("white_marble_pile", lambda p: p["kind"] == "blank" and not p["truth_baseball"] and p.get("context") == "pile"),
        ]:
            m = np.array([cond(S[j]) if o else False for j, o in zip(k, ok)])
            if m.any():
                rec[f"q_{lbl}"] = round(float(q4[m].mean()), 3)
    return rec


def main(a):
    rng = np.random.default_rng(0)
    # ---- 1) Assignment image ----
    boxes, P, fx, pool_idx = build_clean_objects(a.clean, a.image, a.pool_mode, a.light_pct)
    rp = estimate(boxes, P, a.sigma, a.bins, a.m_min)
    st4 = stratified(boxes, P, fx, a.sigma, a.bins, a.m_min, a.strata)
    ci = lambda v: [round(float(q_), 1 if v.max() > 2 else 3) for q_ in np.percentile(v, [2.5, 97.5])]

    # Fast exact bootstrap (context bin b is computed on full graph before resampling idx, identical to h3_instrument)
    c_full, m_full = context(boxes, P, a.sigma)
    b_full = bins_of(c_full, m_full, a.bins, a.m_min)
    nb = a.bins + 1
    side_full = (boxes[:, 2:] - boxes[:, :2]).max(1)
    from h3_instrument import mpe

    def fast_pool_boot(idx):
        Pi, bi = P[idx], b_full[idx]
        Fb, Fn = hist(bi, Pi[:, 0], nb), hist(bi, Pi[:, 2], nb)
        hw = np.array([Pi[bi == k, 1].sum() for k in range(nb)])
        lam = mpe(hw, Fb, Fn)
        NS, NW = float(Pi[:, 0].sum()), float(Pi[:, 1].sum())
        return [NS, NS + NW, NS + lam * NW, lam]

    def fast_strat_boot(K, idx):
        edges = np.r_[0, np.quantile(side_full[~fx], np.arange(1, K) / K), 1e9]
        bi, Pi, si, fxi = b_full[idx], P[idx], side_full[idx], fx[idx]
        Fn = hist(bi, Pi[:, 2], nb)
        Nres = nres = Wun = Sun = 0.0
        for lo_, hi_ in zip(edges[:-1], edges[1:]):
            m = ~fxi & (si >= lo_) & (si < hi_)
            NS, NW = float(Pi[m, 0].sum()), float(Pi[m, 1].sum())
            if NS >= 5.0:
                Fb = hist(bi[m], Pi[m, 0], nb)
                hw = np.array([Pi[m & (bi == k), 1].sum() for k in range(nb)])
                lam = mpe(hw, Fb, Fn)
                Nres, nres = Nres + NS + lam * NW, nres + NS + NW
            else:
                Wun, Sun = Wun + NW, Sun + NS
        sh = Nres / max(nres, 1e-9)
        return [Nres + Sun + sh * Wun, Nres + Sun, Nres + Sun + Wun]

    b_pool = np.array([fast_pool_boot(rng.integers(0, len(P), len(P))) for _ in range(a.boot)])
    out = dict(
        config=vars(a),
        n_objects=int((~fx).sum()), n_fixed_O=int(fx.sum()),
        N_S=round(float(P[~fx, 0].sum()), 1), N_W=round(float(P[~fx, 1].sum()), 1),
        bounds=[round(float(P[~fx, 0].sum()), 1), round(float((P[~fx, 0] + P[~fx, 1]).sum()), 1)],
        N=round(rp["N"], 1), lam=round(rp["lam"], 3), ci95=ci(b_pool[:, 2]),
        separation_tv=round(rp["tv"], 3), overid_p=round(rp["p_overid"], 4),
        stratified={}, sweep={},
    )
    for K in (2, 3, 4, 5):
        st = stratified(boxes, P, fx, a.sigma, a.bins, a.m_min, K)
        bs = np.array([fast_strat_boot(K, rng.integers(0, len(P), len(P))) for _ in range(a.boot)])
        out["stratified"][str(K)] = dict(
            N=round(st["N"], 1), ci95=ci(bs[:, 0]), N_nearest=round(st["N_nearest"], 1),
            unresolved_interval=[round(st["lo"], 1), round(st["hi"], 1)],
            unresolved_interval_ci95=[ci(bs[:, 1])[0], ci(bs[:, 2])[1]],
            share_resolved=round(st["share"], 3), W_unresolved=round(st["W_unresolved"], 1),
            N_resolved=round(st["N_resolved"], 1), n_resolved=round(st["n_resolved"], 1),
            strata=st["strata"],
        )
    for s in (0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        for nb in (2, 4, 6):
            ep = estimate(boxes, P, s, nb, a.m_min)
            es = stratified(boxes, P, fx, s, nb, a.m_min, a.strata)
            out["sweep"][f"sigma{s}_bins{nb}"] = dict(N=round(ep["N"], 1), N_strat=round(es["N"], 1),
                                                      lo=round(es["lo"], 1), hi=round(es["hi"], 1))

    # Per-object final data (for annotated image)
    ev = ~fx
    q = st4["q"]
    unres = st4["unresolved"]
    out["objects"] = dict(
        boxes=boxes[ev].round(2).tolist(),
        P=P[ev].round(4).tolist(),
        q=q[ev].round(4).tolist(),
        unresolved=unres[ev].tolist(),
        pool_index=pool_idx[ev].tolist(),
    )

    # ---- 2) Pile phantoms (spike13..16) ----
    piles = {"plain_bb": [], "white_marble": []}
    for i in (13, 14, 15, 16):
        sp, rn = f"{a.dir}/spike{i}.json", f"{a.dir}/run{i}"
        if not os.path.exists(f"{rn}/scores/obj_mc.json"):
            continue
        bx, Ps, fxs, _ = build_clean_objects(rn, f"{a.dir}/spike{i}.png", a.pool_mode, a.light_pct)
        qs = stratified(bx, Ps, fxs, a.sigma, a.bins, a.m_min, a.strata)["q"]
        oc = (bx[:, :2] + bx[:, 2:]) / 2
        for p in load_json(sp)["phantoms"]:
            if p["kind"] != "blank":
                continue
            d = np.linalg.norm(oc - np.array([p["x"], p["y"]]), axis=1)
            if d.min() <= 0.5 * p["size"]:
                k = d.argmin()
                key = "plain_bb" if p.get("pile_type") == "baseball" else "white_marble"
                piles[key].append(float(qs[k]))
    out["piles"] = {k: dict(n=len(v), mean_q=round(float(np.mean(v)), 3)) if v else dict(n=0) for k, v in piles.items()}

    # ---- 3) All synthetic scenes (1..56) ----
    scenes = []
    for sc in sorted(glob.glob(f"{a.dir}/scene[0-9]*.json"), key=lambda s: (len(os.path.basename(s)), s)):
        name = os.path.basename(sc)[:-5]
        if not name[5:].isdigit():
            continue
        rn = f"{a.dir}/{name.replace('scene', 'srun')}"
        if not (os.path.exists(f"{rn}/scores/obj_mc.json") and os.path.exists(f"{rn}/scores/obj_st.json")):
            continue
        scenes.append(eval_scene(sc, rn, f"{a.dir}/{name}.png", a))
    out["scenes"] = scenes

    # Summarize by family
    summary = {}
    for s in scenes:
        if s["truth"] == 0:
            summary["empty"] = dict(n=1, N=s["stratified"][str(a.strata)]["N"], n_objects=s["n_objects"])
            continue
        fam = s["group"] if s["group"] else ("unseen_B" if s["held_out"] else "seen_A")
        summary.setdefault(fam, []).append(s)
    fam_summary = {}
    for fam, lst in sorted(summary.items()):
        if fam == "empty":
            fam_summary[fam] = lst
            continue
        T = np.array([x["truth"] for x in lst], float)
        N4 = np.array([x["stratified"][str(a.strata)]["N"] for x in lst], float)
        Np = np.array([x["N"] for x in lst], float)
        lo = np.array([x["bounds"][0] for x in lst], float)
        hi = np.array([x["bounds"][1] for x in lst], float)
        aud = np.array([x.get("audit_sum", np.nan) for x in lst], float)
        fam_summary[fam] = dict(
            n=len(lst),
            strat_rel_err=round(float(np.mean(np.abs(N4 - T) / T)), 3),
            strat_bias=round(float(np.mean(N4 - T)), 1),
            pooled_rel_err=round(float(np.mean(np.abs(Np - T) / T)), 3),
            audit_rel_err=None if np.isnan(aud).all() else round(float(np.nanmean(np.abs(aud - T) / T)), 3),
            bounds_cover=[int(((lo <= T) & (T <= hi)).sum()), len(lst)],
            mean_eps_S=round(float(np.mean([x.get("eps_S", 0) for x in lst])), 4),
            mean_decoy_pass=round(float(np.mean([x.get("decoy_pass_rate", 0) for x in lst])), 4),
        )
    # Aggregates: dev_all (31), test_c_all (12), virgin_all (8)
    for agg_name, pred in [
        ("dev_all", lambda x: x["truth"] > 0 and x["group"] not in ("jpeg", "virgin_c_jpeg", "virgin_d_jpeg") and not x["group"].startswith("test")),
        ("test_c_all", lambda x: x["truth"] > 0 and x["group"].startswith("test")),
        ("virgin_all", lambda x: x["truth"] > 0 and x["group"] in ("virgin_c_jpeg", "virgin_d_jpeg")),
    ]:
        lst = [x for x in scenes if pred(x)]
        if not lst:
            continue
        T = np.array([x["truth"] for x in lst], float)
        N4 = np.array([x["stratified"][str(a.strata)]["N"] for x in lst], float)
        Np = np.array([x["N"] for x in lst], float)
        lo = np.array([x["bounds"][0] for x in lst], float)
        hi = np.array([x["bounds"][1] for x in lst], float)
        aud = np.array([x.get("audit_sum", np.nan) for x in lst], float)
        fam_summary[agg_name] = dict(
            n=len(lst),
            strat_rel_err=round(float(np.mean(np.abs(N4 - T) / T)), 3),
            strat_bias=round(float(np.mean(N4 - T)), 1),
            pooled_rel_err=round(float(np.mean(np.abs(Np - T) / T)), 3),
            audit_rel_err=None if np.isnan(aud).all() else round(float(np.nanmean(np.abs(aud - T) / T)), 3),
            bounds_cover=[int(((lo <= T) & (T <= hi)).sum()), len(lst)],
            mean_eps_S=round(float(np.mean([x.get("eps_S", 0) for x in lst])), 4),
            mean_decoy_pass=round(float(np.mean([x.get("decoy_pass_rate", 0) for x in lst])), 4),
        )
    out["family_summary"] = fam_summary

    save_json(out, f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] clean={a.clean} ({a.pool_mode}): bounds={out['bounds']} pooled={out['N']} "
          f"strat4={out['stratified']['4']['N']} range={out['stratified']['4']['unresolved_interval']} "
          f"(strat3={out['stratified']['3']['N']}, strat5={out['stratified']['5']['N']})")
    print("  piles:", out["piles"])
    for k, v in fam_summary.items():
        if k == "empty":
            print(f"  {k:16s}: {v}")
        else:
            ae = "--" if v["audit_rel_err"] is None else f"{100*v['audit_rel_err']:4.1f}%"
            print(f"  {k:16s} (n={v['n']:2d}): strat={100*v['strat_rel_err']:4.1f}% (b {v['strat_bias']:+5.1f}) "
                  f"pool={100*v['pooled_rel_err']:4.1f}% audit={ae} cov={v['bounds_cover'][0]}/{v['bounds_cover'][1]} "
                  f"eps={100*v['mean_eps_S']:4.1f}% dec={100*v['mean_decoy_pass']:4.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--pool_mode", default="3m", choices=["3m", "8m"])
    ap.add_argument("--light_pct", type=float, default=5.0)
    ap.add_argument("--sigma", type=float, default=1.5)
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--m_min", type=float, default=0.3)
    ap.add_argument("--strata", type=int, default=4)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--tag", default="h5_clean3")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
