"""Synthetic scenes as external standards: every estimator against known truth.

h3_instrument.py evaluates the calibrated estimators on each synthetic scene (ph1d_make_scene.py).
This script (1) tabulates the error of every method on the scenes, (2) checks the empty scene,
and (3) uses the scenes as a calibration curve (truth ~ b1 * N_S + b2 * lambda * N_W, fitted
leave-one-scene-out), which is the classical alternative to standard addition. Applying that
curve to the assignment image gives a scene-calibrated count; its interval comes from the
leave-one-out prediction errors.
"""
import argparse
import json

import numpy as np


K_STRAT = "4"      # number of size strata of the stratified estimator (h3_instrument.stratified)


def greedy(direct, key):
    v = [c[0] for k, c in direct.items() if k.startswith(key) and k.endswith("/ direct") and c and c[0] is not None]
    return v[0] if v else np.nan      # an answer of 0 is an answer


def table(S, title):
    """Every estimator against the known truth of the scenes in S."""
    T = np.array([s["truth"] for s in S], float)
    est = {
        "agreement rule": [s["hand_rule"] for s in S],
        "divide-and-count audit": [s.get("audit_sum", np.nan) for s in S],
        "lower bound (N_S)": [s["bounds"][0] for s in S],
        "upper bound (N_S + N_W)": [s["bounds"][1] for s in S],
        "context instrument": [s["N"] for s in S],
        "context, size-stratified": [s.get("stratified", {}).get(K_STRAT, {}).get("N", np.nan) for s in S],
        "size-stratified, lower end": [s.get("stratified", {}).get(K_STRAT, {}).get("lo", np.nan) for s in S],
        "size-stratified, upper end": [s.get("stratified", {}).get(K_STRAT, {}).get("hi", np.nan) for s in S],
        "context + completeness": [s["N_complete"] for s in S],
        "MLLM context sensor": [s.get("N_mllm_context", np.nan) for s in S],
        "direct, Qwen2.5-VL-7B": [greedy(s["direct"], "Qwen2.5") for s in S],
        "direct, Qwen3-VL-8B": [greedy(s["direct"], "Qwen3-VL") for s in S],
        "direct, Molmo2-8B": [greedy(s["direct"], "Molmo2") for s in S],
        "direct, Qwen3.8-27B": [greedy(s["direct"], "qwen3.8") for s in S],
        "CountGD++, whole image": [s.get("countgd", {}).get("whole", np.nan) for s in S],
        "CountGD++, tiles": [s.get("countgd", {}).get("tiled", np.nan) for s in S],
        "CountGD++, tiles + negatives": [s.get("countgd", {}).get("tiled_neg", np.nan) for s in S],
        "CountGD++, 192 px tiles + negatives": [s.get("countgd", {}).get("tiled192_neg", np.nan) for s in S],
    }
    out = dict(n_scenes=len(S), truth=T.tolist(), scenes=[s["scene"] for s in S], methods={})
    print(f"{title}: {len(S)} scenes, truth {T.min():.0f}-{T.max():.0f}")
    print(f"{'method':28s} {'bias':>7s} {'MAE':>7s} {'rel.err':>8s} {'r':>6s}")
    for k, v in est.items():
        v = np.array(v, float)
        ok = ~np.isnan(v)
        if ok.sum() < 2:
            continue
        d = v[ok] - T[ok]
        r = float(np.corrcoef(v[ok], T[ok])[0, 1]) if v[ok].std() > 0 and ok.sum() > 2 else float("nan")
        out["methods"][k] = dict(n=int(ok.sum()), bias=round(float(d.mean()), 1), mae=round(float(np.abs(d).mean()), 1),
                                 mean_rel_err=round(float((np.abs(d) / T[ok]).mean()), 3), r=round(r, 3),
                                 estimates=v.round(1).tolist())
        print(f"{k:28s} {d.mean():7.1f} {np.abs(d).mean():7.1f} {100 * (np.abs(d) / T[ok]).mean():7.1f}% {r:6.2f}")
    lo, hi = np.array(est["lower bound (N_S)"]), np.array(est["upper bound (N_S + N_W)"])
    out["bounds_cover_truth"] = [int(((lo <= T) & (T <= hi)).sum()), len(S)]
    lo2, hi2 = np.array(est["size-stratified, lower end"], float), np.array(est["size-stratified, upper end"], float)
    if not np.isnan(lo2).any():
        out["stratified_interval_covers_truth"] = [int(((lo2 <= T) & (T <= hi2)).sum()), len(S)]
        out["stratified_interval_width"] = round(float((hi2 - lo2).mean()), 1)
    print("bounds contain the truth in", out["bounds_cover_truth"])
    return out


def cross(X):
    """2 x 2 control: the same layouts built with seen / unseen baseball sources x seen / unseen
    other-ball sources. Which swap makes the estimate worse?"""
    cells, rows = {}, []
    for s in sorted(X, key=lambda s: (s["seed"], s["held_out_part"])):
        part = s["held_out_part"]
        wm, pm = s["mean_q"].get("white, marble pile", [0, np.nan]), s.get("mean_P_post", {}).get("white, marble pile", [np.nan] * 4)
        r = dict(scene=s["scene"], seed=s["seed"], unseen_baseballs=part in ("both", "baseball"),
                 unseen_others=part in ("both", "decoy"), truth=s["truth"], N=s["N"],
                 rel_err=round((s["N"] - s["truth"]) / s["truth"], 3), lam=s["lam"], lam_truth=s["lam_truth"],
                 rule=s["hand_rule"], bounds=s["bounds"], N_mllm=s.get("N_mllm_context"),
                 white_marble_q=wm[1], white_marble_pS=pm[0], white_marble_post=pm[3])
        rows.append(r)
        cells.setdefault((r["unseen_baseballs"], r["unseen_others"]), []).append(r)
    print("2 x 2 source control (signed relative error of the context instrument)")
    summ = []
    for (ub, uo), v in sorted(cells.items()):
        e = dict(unseen_baseballs=ub, unseen_others=uo, n=len(v),
                 mean_rel_err=round(float(np.mean([r["rel_err"] for r in v])), 3),
                 white_marble_q=round(float(np.mean([r["white_marble_q"] for r in v])), 3),
                 white_marble_pS=round(float(np.nanmean([r["white_marble_pS"] for r in v])), 3),
                 white_marble_post=round(float(np.nanmean([r["white_marble_post"] for r in v])), 3))
        summ.append(e)
        print(f"  baseballs {'unseen' if ub else 'seen  '}  others {'unseen' if uo else 'seen  '}  n {e['n']}  "
              f"error {100 * e['mean_rel_err']:+.0f}%  white marbles: q {e['white_marble_q']}  "
              f"P(S) {e['white_marble_pS']}  context posterior {e['white_marble_post']}")
    return dict(scenes=rows, cells=summ)


def main(a):
    global K_STRAT
    H = json.load(open(a.h3))
    K_STRAT = str(H.get("config", {}).get("strata", K_STRAT))      # the strata h3_instrument.py was run with
    A = [s for s in H.get("scenes", []) if s["truth"] > 0]
    ALL = [s for s in A if s.get("group") != "jpeg"]      # JPEG copies of other scenes are not new scenes
    X2 = [s for s in A if s.get("group") == "cross"]     # 2 x 2 source control, reported on its own
    G = {}                                               # later scene families: dev_small, dev_blind, test, ...
    for s in A:
        if s.get("group"):
            G.setdefault(s["group"], []).append(s)
    A = [s for s in A if not s.get("group")]
    S = [s for s in A if not s.get("held_out")]          # built from the phantom source balls
    HO = [s for s in A if s.get("held_out")]             # built from source balls no phantom used
    E = [s for s in H.get("scenes", []) if s["truth"] == 0]
    T = np.array([s["truth"] for s in S], float)
    out = table(S, "scenes")
    if len(HO) >= 2:
        out["held_out"] = table(HO, "held-out sources")
    for g, v in sorted(G.items()):
        if len(v) >= 2:
            out.setdefault("groups", {})[g] = table(v, g)
    # Prop. 3 on every scene: predicted inflation 1 / (1 - eps) against the observed one
    if ALL and "eps_S" in ALL[0]:
        pred = np.array([1 / (1 - s["eps_S"]) for s in ALL])
        obs = np.array([s["N"] / max(s["n_baseball_objects"], 1) for s in ALL])
        out["inflation"] = dict(scenes=[s["scene"] for s in ALL], eps=[s["eps_S"] for s in ALL],
                                predicted=pred.round(3).tolist(), observed=obs.round(3).tolist(),
                                r=round(float(np.corrcoef(pred, obs)[0, 1]), 3),
                                mean_abs_err_before=round(float(np.abs(obs - 1).mean()), 3),
                                mean_abs_err_after=round(float(np.abs(obs / pred - 1).mean()), 3),
                                # the direct effect alone (false S objects counted, lambda unchanged): N + eps * n_S
                                additive=[round(1 + s["eps_S"] * s["bounds"][0] / max(s["n_baseball_objects"], 1), 3) for s in ALL],
                                group=[s.get("group") or ("unseen" if s.get("held_out") else "seen") for s in ALL])
        print(f"inflation (Prop. 3): r = {out['inflation']['r']}, |err| {out['inflation']['mean_abs_err_before']} -> "
              f"{out['inflation']['mean_abs_err_after']} after dividing by 1/(1-eps), {len(ALL)} scenes")
    # how the number of size strata was chosen: mean relative error on the development scenes in which
    # small baseballs carry little or no stitching (blind, matched), pooled estimator against 2-5 strata
    DV = [s for g in ("dev_blind", "dev_matched") for s in G.get(g, []) if s.get("stratified")]
    if DV:
        Td = np.array([s["truth"] for s in DV], float)
        sel = {"pooled": round(float((np.abs(np.array([s["N"] for s in DV]) - Td) / Td).mean()), 3)}
        for K in ("2", "3", "4", "5"):
            sel[K] = round(float((np.abs(np.array([s["stratified"][K]["N"] for s in DV]) - Td) / Td).mean()), 3)
        out["strata_selection"] = dict(n_scenes=len(DV), mean_rel_err=sel, chosen=K_STRAT)
        print("strata selection on", len(DV), "blind / matched development scenes:", sel)
    # JPEG copies (ph1e_jpeg_scene.py): the same scene before and after one JPEG pass with the image's own tables
    JP = [(s, o) for s in G.get("jpeg", []) for o in H["scenes"] if str(o["scene"]).endswith(f"scene{s.get('jpeg_of')}.json")
          or str(o["scene"]) == f"scene{s.get('jpeg_of')}"]
    if JP:
        rel = lambda s_, key: ((s_["stratified"][K_STRAT]["N"] if key == "strat" else s_[key] if key != "lo" else s_["bounds"][0])
                               - s_["truth"]) / s_["truth"]
        rows = [dict(jpeg=s_["scene"], original=o["scene"], truth=s_["truth"],
                     stitched_seen=[round(o["bounds"][0], 1), round(s_["bounds"][0], 1)],
                     unresolved_W=[o["stratified"][K_STRAT].get("W_unresolved"), s_["stratified"][K_STRAT].get("W_unresolved")],
                     interval_jpeg=[s_["stratified"][K_STRAT]["lo"], s_["stratified"][K_STRAT]["hi"]],
                     **{k: [round(rel(o, key), 3), round(rel(s_, key), 3)] for k, key in
                        (("stratified", "strat"), ("pooled", "N"), ("agreement_rule", "hand_rule"))}) for s_, o in JP]
        mean = lambda k, j: round(float(np.mean([abs(r_[k][j]) for r_ in rows])), 3)
        out["jpeg_pairs"] = dict(pairs=rows, n=len(rows),
                                 mean_rel_err={k: dict(original=mean(k, 0), jpeg=mean(k, 1)) for k in ("stratified", "pooled", "agreement_rule")},
                                 stitched_seen_ratio=round(float(np.mean([r_["stitched_seen"][1] / r_["stitched_seen"][0] for r_ in rows])), 3),
                                 interval_covers=[int(sum(r_["interval_jpeg"][0] <= r_["truth"] <= r_["interval_jpeg"][1] for r_ in rows)), len(rows)])
        print("JPEG copies:", out["jpeg_pairs"]["mean_rel_err"], "stitching seen x", out["jpeg_pairs"]["stitched_seen_ratio"])
    if X2:
        out["cross"] = cross(X2 + [s for s in HO if s.get("seed") in {x.get("seed") for x in X2}])
    if E:
        out["empty_scene"] = [dict(scene=s["scene"], agreement_rule=s["hand_rule"], context=s["N"],
                                   n_objects=s.get("n_objects")) for s in E]
        print("empty scene:", out["empty_scene"])

    # ---- calibration curve from the scenes (external standards), leave-one-scene-out ----------
    if len(S) >= 5:
        NS = np.array([s["bounds"][0] for s in S])
        LW = np.array([s["N"] - s["bounds"][0] for s in S])            # lambda * N_W
        models = {"b * N": lambda: np.c_[NS + LW], "b1 * N_S + b2 * lambda N_W": lambda: np.c_[NS, LW]}
        x_real = dict(NS=H["N_S"], LW=H["N"] - H["N_S"])
        cal = {}
        for name, fX in models.items():
            X = fX()
            beta = np.linalg.lstsq(X, T, rcond=None)[0]
            loo = np.array([X[i] @ np.linalg.lstsq(np.delete(X, i, 0), np.delete(T, i), rcond=None)[0]
                            for i in range(len(T))])
            res = loo - T
            xr = np.array([x_real["NS"] + x_real["LW"]]) if X.shape[1] == 1 else np.array([x_real["NS"], x_real["LW"]])
            pred = float(xr @ beta)
            rel = float(np.sqrt(np.mean((res / T) ** 2)))               # relative LOO error
            cal[name] = dict(beta=beta.round(3).tolist(), loo_mae=round(float(np.abs(res).mean()), 1),
                             loo_bias=round(float(res.mean()), 1), loo_rel_rmse=round(rel, 3),
                             count_on_image=round(pred, 1),
                             interval95=[round(pred * (1 - 1.96 * rel), 1), round(pred * (1 + 1.96 * rel), 1)])
            if len(HO) >= 2:      # the curve fitted on the scenes above, applied to the held-out scenes
                Th = np.array([s["truth"] for s in HO], float)
                nh, lh = np.array([s["bounds"][0] for s in HO]), np.array([s["N"] - s["bounds"][0] for s in HO])
                ph = (np.c_[nh + lh] if X.shape[1] == 1 else np.c_[nh, lh]) @ beta
                cal[name]["held_out"] = dict(pred=ph.round(1).tolist(), mae=round(float(np.abs(ph - Th).mean()), 1),
                                             mean_rel_err=round(float((np.abs(ph - Th) / Th).mean()), 3))
            print(f"calibration [{name}] beta {beta.round(3)}  LOO MAE {np.abs(res).mean():.1f} (bias {res.mean():+.1f}, "
                  f"rel. RMSE {100 * rel:.1f}%)  ->  image: {pred:.1f} {cal[name]['interval95']}")
        out["calibration"] = cal
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3", default="outputs/h3_instrument.json")
    ap.add_argument("--out", default="outputs/phantom/scene_calibration.json")
    main(ap.parse_args())
