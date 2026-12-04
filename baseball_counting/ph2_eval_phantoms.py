"""Analyse the spiked (phantom) runs: measured recall, false acceptance, standard addition,
and a phantom-calibrated count for the clean image.

Inputs: outputs/phantom/spike{i}.json (what was pasted where) and outputs/phantom/run{i}/
(the complete pipeline rerun on that image). Everything below is computed from objects
whose label we know *by construction*; no human looked at any detection.

1. Recovery        P(counted | baseball phantom) by size and context = detection function g(s)
                   P(counted | decoy), P(counted | blank = baseball without stitching)
2. Standard addition  count(k) for k added baseballs; slope = sensitivity; the background
                   count must not move (no matrix effect)
3. Rater check     sensitivity / false-positive rate of every model measured on phantoms,
                   next to the label-free latent class estimates of the clean run
4. Calibrated count  every object with >= 2 pieces of evidence is explained as a mixture of
                   three *measured* response profiles (baseball / blank / decoy):
                       h(c | size) = sum_j  w_j  P_j(c | size),   c = (votes, vetoed)
                   EM gives the mixture weights; dividing the baseball part by the measured
                   P(votes >= 2 | baseball, size) is a Horvitz-Thompson correction for the
                   baseballs the pipeline misses. Bootstrap gives the interval.
5. Psychometrics   verifier P(baseball) on baseball vs. blank phantoms by size (AUC):
                   below which size does the stitching stop carrying information?
"""
import argparse
import glob

import numpy as np

from common import load_json, save_json
from x2_pool import pool

KINDS = ["baseball", "blank", "decoy"]
EV = ["point", "point_again", "detect", "verify", "dense"]
GEN = {"point(Molmo2)": ["x1_molmo2"], "detect(Rex-Omni)": ["x1_rex_det"], "OWLv2": ["x1_owlv2"],
       "GroundingDINO": ["x1_gdino", "x1_llmdet", "x1_mmgdino"], "Qwen3-VL ground": ["x1_qwen3vl"],
       "exemplar(Rex)": ["x1_rex_exemplar"], "Hough circle": ["p1_circles"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(float(c - h), 3), round(float(c + h), 3)]


def rate(x):
    x = np.asarray(x, bool)
    return dict(n=int(x.size), k=int(x.sum()), rate=round(float(x.mean()), 3) if x.size else None,
                ci95=wilson(int(x.sum()), int(x.size)))


def objects(P, F):
    """Unique objects with >= 2 pieces of evidence (before the veto), as in the fusion."""
    A = F["all"]
    votes, B = np.asarray(A["votes"]), np.asarray(P["boxes"], float)
    veto = np.asarray(A["veto_verifier"]) | np.asarray(A["veto_colour"])
    prio = votes + 0.5 * np.asarray(A["v_mean"])
    sel = np.where(votes >= 2)[0]
    keep, _ = pool(B[sel].tolist(), prio[sel], 0.4, 0.5, 0.6)
    return sel[keep], votes, veto, B


def read_run(spike, run):
    S = load_json(spike)["phantoms"]
    P, F = load_json(f"{run}/pool.json"), load_json(f"{run}/f1_fusion.json")
    B = np.asarray(P["boxes"], float)
    ctr, side = (B[:, :2] + B[:, 2:]) / 2, (B[:, 2:] - B[:, :2]).max(1)
    A = F["all"]
    votes, E = np.asarray(A["votes"]), np.asarray(A["E"])
    veto = np.asarray(A["veto_verifier"]) | np.asarray(A["veto_colour"])
    vm = np.asarray(A["v_mean"])
    fb = np.asarray(F["boxes"], float).reshape(-1, 4)
    fctr = (fb[:, :2] + fb[:, 2:]) / 2
    f_used = np.zeros(len(fb), bool)
    rows = []
    for p in S:
        c, s = np.array([p["x"], p["y"]]), p["size"]
        d = np.linalg.norm(fctr - c, axis=1)
        hit = d <= 0.5 * s
        f_used |= hit
        dp = np.linalg.norm(ctr - c, axis=1)
        cand = np.where((dp <= 0.5 * s) & (side <= 2.2 * s) & (side >= 0.45 * s))[0]
        r = dict(kind=p["kind"], size=s, context=p["context"], counted=bool(hit.any()),
                 visible=p.get("visible", 1.0), round=(int(spike.split("spike")[-1][:-5]) - 1) // 4 + 1,
                 truth=bool(p.get("truth_baseball", p["kind"] == "baseball")),
                 in_pool=len(cand) > 0, pile_type=p.get("pile_type", ""))
        if len(cand):
            j = cand[np.argmax(votes[cand] + 0.5 * vm[cand] - 2 * veto[cand])]
            r.update(votes=int(votes[j]), veto=bool(veto[j]), v_mean=float(vm[j]),
                     **{e: bool(E[j, k]) for k, e in enumerate(EV)},
                     **{g: any(x.startswith(q) for i in cand for x in P["sources"][i] for q in pref)
                        for g, pref in GEN.items()})
        else:
            r.update(votes=0, veto=False, v_mean=0.0, **{e: False for e in EV},
                     **{g: False for g in GEN})
        rows.append(r)
    return rows, dict(count=int(F["count"]), background=int((~f_used).sum()),
                      k_baseball=sum(p["kind"] == "baseball" for p in S), n_phantoms=len(S))


def logistic(x, y, iters=50):
    """1-D logistic regression by Newton's method: P(y=1) = sigmoid(a + b x)."""
    X = np.stack([np.ones_like(x), x], 1)
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2)
        w += np.linalg.solve(H, X.T @ (y - p))
    return w


def cat(votes, veto):
    return (np.clip(votes, 2, 5) - 2) * 2 + veto.astype(int)          # 8 categories


def mixture(obs_c, obs_bin, ph, edges, rng=None):
    """EM for mixture weights with fixed, phantom-measured components, per size bin."""
    res = dict(n_obj=0.0, detected_baseball=0.0, N_baseball=0.0, blank_like=0.0, decoy_like=0.0)
    for b in range(len(edges) + 1):
        comp, p2 = [], []
        for k in KINDS:
            m = (ph["kind"] == k) & (ph["bin"] == b)
            idx = np.where(m)[0]
            if rng is not None and len(idx):
                idx = rng.choice(idx, len(idx))
            ok = ph["votes"][idx] >= 2
            h = np.bincount(cat(ph["votes"][idx][ok], ph["veto"][idx][ok]), minlength=8) + 0.5
            comp.append(h / h.sum())
            p2.append((ok.sum() + 0.5) / (len(idx) + 1))
        comp = np.stack(comp)                                            # [3, 8]
        c = obs_c[obs_bin == b]
        if rng is not None and len(c):
            c = rng.choice(c, len(c))
        h = np.bincount(c, minlength=8).astype(float)
        w = np.ones(3) / 3
        for _ in range(500):
            r = w[:, None] * comp
            r /= r.sum(0, keepdims=True) + 1e-12
            w = (r * h[None]).sum(1) / max(h.sum(), 1e-9)
        res["n_obj"] += h.sum()
        res["detected_baseball"] += w[0] * h.sum()
        res["N_baseball"] += w[0] * h.sum() / p2[0]
        res["blank_like"] += w[1] * h.sum()
        res["decoy_like"] += w[2] * h.sum()
    return res


def main(a):
    rows, runs = [], []
    for sp in sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s), key=lambda s: int(s.split("spike")[-1][:-5])):
        run = sp.replace("spike", "run").replace(".json", "")
        try:
            r, info = read_run(sp, run)
        except FileNotFoundError:
            continue
        rows += r
        runs.append(dict(spike=sp, **info))
    kind = np.array([r["kind"] for r in rows])
    size = np.array([r["size"] for r in rows])
    ctx = np.array([r["context"] for r in rows])
    counted = np.array([r["counted"] for r in rows])
    out = dict(config=vars(a), runs=runs, n_phantoms={k: int((kind == k).sum()) for k in KINDS})

    # 1. recovery ---------------------------------------------------------------------------
    edges = [11, 14, 17]
    names = ["8-11", "11-14", "14-17", "17-20"]
    sb = np.digitize(size, edges)
    rec = {}
    for k in KINDS:
        m = kind == k
        rec[k] = dict(all=rate(counted[m]),
                      by_size={names[b]: rate(counted[m & (sb == b)]) for b in range(4)},
                      by_context={c: rate(counted[m & (ctx == c)]) for c in ("free", "pile")},
                      by_votes={str(v): rate(np.array([r["votes"] >= v and not r["veto"]
                                                       for r in rows])[m]) for v in (2, 3, 4)})
    out["recovery"] = rec
    mb = kind == "baseball"
    w = logistic(size[mb] - 14, counted[mb].astype(float))
    out["detection_function"] = dict(intercept_at_14px=round(float(w[0]), 3),
                                     slope_per_px=round(float(w[1]), 3))
    g = lambda s: 1 / (1 + np.exp(-(w[0] + w[1] * (np.clip(s, 8, 20) - 14))))

    # 2. standard addition --------------------------------------------------------------------
    C0 = load_json(a.clean_final)
    r1 = [r for r in runs if int(r["spike"].split("spike")[-1][:-5]) <= 4]   # round 1: k = 15..60
    k = np.array([0] + [r["k_baseball"] for r in r1], float)
    C = np.array([C0["count"]] + [r["count"] for r in r1], float)
    bg = [C0["count"]] + [r["background"] for r in runs]
    slope, icpt = np.polyfit(k, C, 1)
    out["standard_addition"] = dict(k=k.tolist(), count=C.tolist(), background=bg,
                                    slope=round(float(slope), 3), intercept=round(float(icpt), 1),
                                    x_intercept_N=round(float(icpt / slope), 1))

    # 3. raters: phantom-measured vs latent class ---------------------------------------------
    L = load_json(a.latent)["rater_rates"] if a.latent else {}
    rat = {}
    inp = np.array([r["in_pool"] for r in rows])
    for nm in list(GEN) + EV:
        x = np.array([r[nm] for r in rows])
        key = {"verify": "verify(Qwen3-VL)", "dense": "dense(DINOv3)"}.get(nm, nm)
        rat[nm] = dict(se_phantom=rate(x[mb & inp])["rate"], se_uncond=rate(x[mb])["rate"],
                       fp_blank=rate(x[(kind == "blank") & inp])["rate"],
                       fp_decoy=rate(x[(kind == "decoy") & inp])["rate"],
                       se_latent=L.get(key, {}).get("sensitivity"),
                       fp_latent=L.get(key, {}).get("false_pos_rate"))
    out["raters"] = rat

    # 4. by experimental round, by visibility; interference with the natural objects --------
    rid = np.array([r["round"] for r in rows])
    vis = np.array([r["visible"] for r in rows])
    out["by_round"] = {str(q): {k_: rate(counted[(rid == q) & (kind == k_)]) for k_ in KINDS}
                       for q in sorted(set(rid))}
    out["baseball_by_visibility"] = {
        nm: rate(counted[mb & (vis >= lo) & (vis < hi)])
        for nm, lo, hi in (("<0.5", 0, 0.5), ("0.5-0.7", 0.5, 0.7), ("0.7-0.9", 0.7, 0.9),
                           (">=0.9", 0.9, 1.01))}
    pt = np.array([r["pile_type"] for r in rows])
    if (pt != "").any():           # round 4: phantom piles with known composition
        out["piles_hand_rule"] = {
            "stitched, baseball pile": rate(counted[(pt == "baseball") & (kind == "baseball")]),
            "plain side, baseball pile": rate(counted[(pt == "baseball") & (kind == "blank")]),
            "white, marble pile": rate(counted[(pt == "marble") & (kind == "blank")]),
            "other ball, marble pile": rate(counted[(pt == "marble") & (kind == "decoy")])}
        for ev_ in ("point", "verify", "dense"):
            e_ = np.array([bool(r.get(ev_, False)) for r in rows])
            out["piles_hand_rule"][f"{ev_}: plain side in baseball pile / white in marble pile"] = [
                rate(e_[(pt == "baseball") & (kind == "blank")])["rate"],
                rate(e_[(pt == "marble") & (kind == "blank")])["rate"]]
    c0 = (np.asarray(C0["boxes"], float)[:, :2] + np.asarray(C0["boxes"], float)[:, 2:]) / 2
    s0 = (np.asarray(C0["boxes"], float)[:, 2:] - np.asarray(C0["boxes"], float)[:, :2]).max(1)
    inter = []
    for r in runs:
        fb = np.asarray(load_json(r["spike"].replace("spike", "run")[:-5] + "/f1_fusion.json")["boxes"], float)
        fc_ = (fb[:, :2] + fb[:, 2:]) / 2
        S = load_json(r["spike"])["phantoms"]
        pc_ = np.array([[p["x"], p["y"]] for p in S])
        ps_ = np.array([p["size"] for p in S])
        near = (np.linalg.norm(c0[:, None] - pc_[None], axis=2) < 1.5 * ps_[None]).any(1)
        kept = (np.linalg.norm(c0[:, None] - fc_[None], axis=2).min(1) <= 0.5 * s0)
        isph = (np.linalg.norm(fc_[:, None] - pc_[None], axis=2) <= 0.5 * ps_[None]).any(1)
        new_bg = (~isph) & (np.linalg.norm(fc_[:, None] - c0[None], axis=2).min(1) > 0.5 * 10)
        inter.append(dict(kept_far=float(kept[~near].mean()), kept_near=float(kept[near].mean()),
                          n_near=int(near.sum()), new_background=int(new_bg.sum())))
    out["interference"] = dict(
        kept_far_from_phantoms=round(float(np.mean([i_["kept_far"] for i_ in inter])), 3),
        kept_next_to_phantoms=round(float(np.mean([i_["kept_near"] for i_ in inter])), 3),
        new_background_per_image=round(float(np.mean([i_["new_background"] for i_ in inter])), 1),
        per_image=inter)

    # 5. verifier psychometrics on the phantom boxes themselves -------------------------------
    psy = {}
    sc, kk, ss = [], [], []
    for sp in sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s), key=lambda s: int(s.split("spike")[-1][:-5])):
        f = sp.replace("spike", "scores/phantom_q3vl_spike")
        try:
            sc += load_json(f)["score"]
        except FileNotFoundError:
            continue
        S = load_json(sp)["phantoms"]
        kk += [p["kind"] for p in S]
        ss += [p["size"] for p in S]
    if sc:
        sc, kk, ss = np.array(sc), np.array(kk), np.array(ss)
        for nm, lo, hi in (("8-12", 8, 12), ("12-16", 12, 16), ("16-20", 16, 20.01)):
            m = (ss >= lo) & (ss < hi)
            pb, pl = sc[m & (kk == "baseball")], sc[m & (kk == "blank")]
            auc = float((pb[:, None] > pl[None]).mean() + 0.5 * (pb[:, None] == pl[None]).mean())
            psy[nm] = dict(n_baseball=len(pb), n_blank=len(pl), auc=round(auc, 3),
                           accept_baseball=round(float((pb >= 0.5).mean()), 3),
                           accept_blank=round(float((pl >= 0.5).mean()), 3),
                           accept_decoy=round(float((sc[m & (kk == "decoy")] >= 0.5).mean()), 3))
        out["verifier_psychometrics"] = psy

    save_json(out, f"{a.dir}/phantom_eval.json")
    save_json(rows, f"{a.dir}/phantom_rows.json")
    print("phantoms", out["n_phantoms"])
    for k_ in KINDS:
        r = rec[k_]
        print(f"  {k_:9s} counted {r['all']['rate']} {r['all']['ci95']}  by size "
              f"{[v['rate'] for v in r['by_size'].values()]}  free/pile "
              f"{[v['rate'] for v in r['by_context'].values()]}  votes>=2/3/4 "
              f"{[v['rate'] for v in r['by_votes'].values()]}")
    print("standard addition", out["standard_addition"])
    print("raters (se phantom | se latent | fp blank | fp decoy | fp latent)")
    for nm, v in rat.items():
        print(f"  {nm:18s} {v['se_phantom']} | {v['se_latent']} | {v['fp_blank']} | "
              f"{v['fp_decoy']} | {v['fp_latent']}")
    print("by round", {q: {k_: v["rate"] for k_, v in d.items()} for q, d in out["by_round"].items()})
    print("baseball by visibility", {k_: (v["k"], v["n"]) for k_, v in out["baseball_by_visibility"].items()})
    for k_, v in out.get("piles_hand_rule", {}).items():
        print("piles |", k_, (v["k"], v["n"], v["rate"]) if isinstance(v, dict) else v)
    print("interference", {k_: v for k_, v in out["interference"].items() if k_ != "per_image"})
    print("psychometrics", psy)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean_final", default="outputs/f1_fusion.json")
    ap.add_argument("--latent", default="outputs/f2_latent.json")
    main(ap.parse_args())
