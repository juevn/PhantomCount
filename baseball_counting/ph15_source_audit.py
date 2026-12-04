"""Post-hoc audit of the scene tests: which pasted objects carry the error of the final estimator?

Written after the third-set test had been evaluated; it changes nothing in the estimator.
Every scene object is traced back to the source ball it was copied from. For each other-ball
source we record how many of its copies the pipeline's veto removed, on how many the object-only
sensor reports stitching, and how much of the estimate sits on them.

A source is called *disputed* when the two automatic labellers disagree about it: the source
selection (ph1_make_phantoms.pick_sources: Qwen2.5-VL and SigLIP2 both say "a ball, not a baseball")
put it into the other-ball set, but the object-only sensor (v3_object_only.py) reports stitching on
that very ball in the original illustration (score >= 0.5). Nobody looked at the balls to decide
this. Two counterfactuals are computed with the frozen estimator:

    left out    the objects on copies of disputed sources are removed, as if never pasted
    relabelled  the copies of disputed sources are counted as baseballs in the truth

Leaving out the sources on which the sensor fires removes the sensor's own false alarms by
construction, so these numbers bound what cleaner sources could give; they are not a test result.

Two oracle variants use the truth of the scene to say which step the error comes from:

    oracle veto     every pasted other ball is removed as "other" (a perfect veto)
    oracle pure S   stitching seen on anything that is not a baseball is turned into "plain"

And when <run>/scores/obj_st_q38.json exists (ph14_object_sensor.sh with Q38_URL), the same
estimator is evaluated with the larger sensor's scores in place of the 8B ones.

Needs outputs/phantom/objects/scene*.json as written by `h3_instrument.py --appearance object`.
"""
import argparse
import glob
import os

import numpy as np

from common import load_json, save_json
from h3_instrument import estimate, stratified


def family(cfg):
    g = cfg.get("group", "")
    return g if g else ("unseen" if cfg.get("held_out") else "seen")


def main(a):
    pool = np.asarray(load_json(f"{a.clean}/pool.json")["boxes"], float)
    own = np.asarray(load_json(f"{a.clean}/scores/{a.obj_tag}.json")["score"], float)
    big = f"{a.clean}/scores/{a.obj_tag}_q38.json"
    own_big = np.asarray(load_json(big)["score"], float) if os.path.exists(big) else None
    scenes = []
    for sc in sorted(glob.glob(f"{a.dir}/scene[0-9]*.json"), key=lambda s: (len(os.path.basename(s)), s)):
        name = os.path.basename(sc)[:-5]
        if not name[5:].isdigit() or not os.path.exists(f"{a.dir}/objects/{name}.json"):
            continue
        J, D = load_json(sc), load_json(f"{a.dir}/objects/{name}.json")
        if D.get("appearance") != "object" or J["config"].get("group") == "jpeg" or not J["phantoms"]:
            continue
        S = J["phantoms"]
        ob, fx, P = np.asarray(D["boxes_exact"], float), np.asarray(D["fixed"], bool), np.asarray(D["P"], float)
        oc = (ob[:, :2] + ob[:, 2:]) / 2
        d = np.linalg.norm(oc[:, None] - np.array([[p["x"], p["y"]] for p in S])[None], axis=2)
        k = d.argmin(1)                                   # nearest pasted object of every scene object
        ok = d.min(1) <= 0.5 * np.array([p["size"] for p in S])[k]
        kind = np.array([("baseball" if S[j]["truth_baseball"] else S[j]["kind"]) if o else "none" for j, o in zip(k, ok)])
        src = np.array([S[j]["source"] if o else -1 for j, o in zip(k, ok)])
        Pb = None
        run_ = f"{a.dir}/{name.replace('scene', 'srun')}"
        if os.path.exists(f"{run_}/scores/{a.obj_tag}_q38.json"):      # the same objects, scored by the larger sensor
            pb = np.asarray(load_json(f"{run_}/pool.json")["boxes"], float)
            dd = np.abs(ob[:, None] - pb[None]).max(2)
            assert dd.min(1).max() < 0.01
            sb = np.asarray(load_json(f"{run_}/scores/{a.obj_tag}_q38.json")["score"], float)[dd.argmin(1)]
            Pb = np.where(fx[:, None], P, np.c_[sb, 1 - sb, np.zeros(len(sb))])
        scenes.append(dict(name=name, fam=family(J["config"]), Pb=Pb, level=int(J["config"].get("held_out_level", 1)) if J["config"].get("held_out") else 0,
                           part=J["config"].get("held_out_part", "both") if J["config"].get("held_out") else "none",
                           truth=int(J["n_truth_baseball"]), S=S, ob=ob, fx=fx, P=P, kind=kind, src=src))

    # ---- per other-ball source ---------------------------------------------------------------
    rows = {}
    for s in scenes:
        q = stratified(s["ob"], s["P"], s["fx"], a.sigma, a.bins, a.m_min, a.strata)["q"]
        s["q"] = q
        lev = s["level"] if s["part"] in ("both", "decoy") else 0      # 2 x 2 control: only one kind is swapped
        for p in s["S"]:
            if p["kind"] == "decoy":
                r = rows.setdefault(int(p["source"]), dict(sets=set(), placed=0, found=0, not_vetoed=0, stitching_seen=0,
                                                           S_mass=0.0, q_mass=0.0))
                r["placed"] += 1
                r["sets"].add(lev)
        for i in np.where(s["kind"] == "decoy")[0]:
            r = rows[int(s["src"][i])]
            r["found"] += 1
            r["not_vetoed"] += int(not s["fx"][i])
            r["stitching_seen"] += int(s["P"][i, 0] >= 0.5)
            r["S_mass"] += float(s["P"][i, 0])
            r["q_mass"] += float(q[i])
    sources = []
    for sid, r in sorted(rows.items()):
        b = pool[sid]
        sets = r.pop("sets")
        assert len(sets) == 1, (sid, sets)
        sources.append(dict(source=sid, set="ABC"[sets.pop()], box=np.round(b, 1).tolist(),
                            side=round(float(max(b[2] - b[0], b[3] - b[1])), 1),
                            sensor_on_original=round(float(own[sid]), 3),
                            larger_sensor_on_original=None if own_big is None else round(float(own_big[sid]), 3),
                            **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}))
    disputed = [r["source"] for r in sources if r["sensor_on_original"] >= 0.5]

    # ---- the frozen estimator with the disputed sources left out / relabelled --------------------
    def run(s, drop=(), relabel=(), oracle="", big=False):
        keep = ~(np.isin(s["src"], list(drop)) & (s["kind"] == "decoy"))
        P, fx = (s["Pb"] if big else s["P"]).copy(), s["fx"].copy()
        if oracle == "veto":
            m = s["kind"] == "decoy"
            fx[m], P[m] = True, [0, 0, 1]
        elif oracle == "pure":
            m = (s["kind"] != "baseball") & ~fx
            P[m] = np.c_[np.zeros(m.sum()), P[m, 0] + P[m, 1], P[m, 2]]
        N = stratified(s["ob"][keep], P[keep], fx[keep], a.sigma, a.bins, a.m_min, a.strata)["N"]
        Np = estimate(s["ob"][keep], P[keep], a.sigma, a.bins, a.m_min)["N"]
        t = s["truth"] + sum(1 for p in s["S"] if p["kind"] == "decoy" and p["source"] in relabel)
        return t, float(N), float(Np)

    def table(sel):
        out = {}
        variants = [("as evaluated", {}), ("left out", dict(drop=disputed)), ("relabelled", dict(relabel=disputed)),
                    ("oracle veto", dict(oracle="veto")), ("oracle pure S", dict(oracle="pure"))]
        if all(s["Pb"] is not None for s in sel):
            variants += [("larger sensor", dict(big=True)), ("larger sensor, oracle veto", dict(big=True, oracle="veto"))]
        for nm, kw in variants:
            v = np.array([run(s, **kw) for s in sel], float)
            out[nm] = dict(stratified=round(float(np.mean(np.abs(v[:, 1] - v[:, 0]) / v[:, 0])), 4),
                           pooled=round(float(np.mean(np.abs(v[:, 2] - v[:, 0]) / v[:, 0])), 4),
                           bias=round(float(np.mean(v[:, 1] - v[:, 0])), 1))
        nb = np.concatenate([s["P"][s["kind"] != "baseball", 0] for s in sel])       # S mass on non-baseballs
        on = np.concatenate([np.isin(s["src"], disputed) & (s["kind"] == "decoy") for s in sel])[
            np.concatenate([s["kind"] != "baseball" for s in sel])]
        fq = np.concatenate([s["q"][s["kind"] != "baseball"] for s in sel])
        out.update(n_scenes=len(sel), false_S_mass=round(float(nb.sum()), 1),
                   false_S_mass_on_disputed=round(float(nb[on].sum()), 1),
                   false_q_mass=round(float(fq.sum()), 1), false_q_mass_on_disputed=round(float(fq[on].sum()), 1),
                   decoys_not_vetoed=[int(sum((~s["fx"][s["kind"] == "decoy"]).sum() for s in sel)),
                                      int(sum((s["kind"] == "decoy").sum() for s in sel))])
        return out

    # ---- the illustration itself: where do the same labellers disagree with the sensor? ------------
    image = None
    if os.path.exists(a.h3):
        O = load_json(a.h3)["objects"]
        ob, fx, P = np.asarray(O["boxes"], float), np.asarray(O["fixed"], bool), np.asarray(O["post_SWO"], float)
        d = np.abs(ob[:, None] - pool[None]).max(2)
        pi = d.argmin(1)
        assert d.min(1).max() < 0.01
        p1 = np.asarray(load_json(f"{a.clean}/scores/q25_mc.json")["probs"], float)[pi]
        p2 = np.asarray(load_json(f"{a.clean}/scores/siglip.json")["probs"], float)[pi]
        seen = ~fx & (P[:, 0] >= 0.5)
        both_b = seen & (p1.argmax(1) == 0) & (p2.argmax(1) == 0)
        both_n = seen & (p1.argmax(1) != 0) & (p2.argmax(1) != 0)
        N0 = stratified(ob, P, fx, a.sigma, a.bins, a.m_min, a.strata)
        P2 = P.copy()
        P2[both_n] = np.c_[np.zeros(both_n.sum()), P[both_n, 0] + P[both_n, 1], P[both_n, 2]]     # stitched -> plain
        N1 = stratified(ob, P2, fx, a.sigma, a.bins, a.m_min, a.strata)
        keep = ~both_n                                                                         # or not objects at all
        N2 = stratified(ob[keep], P[keep], fx[keep], a.sigma, a.bins, a.m_min, a.strata)
        image = dict(stitching_seen=int(seen.sum()), both_raters_baseball=int(both_b.sum()),
                     both_raters_not_baseball=int(both_n.sum()), pool_index_both_not=pi[both_n].tolist(),
                     N=round(N0["N"], 1), N_if_those_are_plain=round(N1["N"], 1), range_if_plain=[round(N1["lo"], 1), round(N1["hi"], 1)],
                     N_if_those_are_removed=round(N2["N"], 1), range_if_removed=[round(N2["lo"], 1), round(N2["hi"], 1)])
        print("image:", image)

    fams = {}
    for s in scenes:
        fams.setdefault(s["fam"], []).append(s)
    out = dict(config=vars(a), n_scenes=len(scenes), sources=sources, disputed=disputed, image=image,
               families={f: table(v) for f, v in fams.items()},
               third_set=table([s for s in scenes if s["fam"].startswith("test")]),
               development=table([s for s in scenes if not s["fam"].startswith("test")]))
    save_json(out, a.out)
    print("disputed other-ball sources (sensor fires on the original):",
          [(r["source"], r["set"], r["sensor_on_original"], r["larger_sensor_on_original"]) for r in sources if r["source"] in disputed])
    for f, t in list(out["families"].items()) + [("third set, all", out["third_set"]), ("development, all", out["development"])]:
        print(f"{f:18s} n={t['n_scenes']:2d}  " + "  ".join(f"{k} {100 * v['stratified']:.1f}%" for k, v in t.items() if isinstance(v, dict)) + "  "
              f"false S mass {t['false_S_mass']:.0f} ({t['false_S_mass_on_disputed']:.0f} on disputed)  "
              f"decoys not vetoed {t['decoys_not_vetoed'][0]}/{t['decoys_not_vetoed'][1]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--obj_tag", default="obj_st")
    ap.add_argument("--sigma", type=float, default=1.5)
    ap.add_argument("--bins", type=int, default=4)
    ap.add_argument("--m_min", type=float, default=0.3)
    ap.add_argument("--strata", type=int, default=4)
    ap.add_argument("--h3", default="outputs/h3_object.json")
    ap.add_argument("--out", default="outputs/phantom/source_audit.json")
    main(ap.parse_args())
