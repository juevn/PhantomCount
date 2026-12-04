"""Appearance sensors on objects of known identity (see ph13_sensor_ablation.sh).

For every variant: the baseball-vs-blank AUC on the 922 phantoms by size, and on scene objects
the share reported as "stitching seen" by planted class and by whether the scene's source balls
were used for the phantoms. A white marble reported as stitched is what inflates the count
(Prop. 3), so that rate is the number to look at.
"""
import argparse
import glob
import json
import os

import numpy as np

D = "outputs/phantom"
COND = {"none": "seen sources", "baseball": "unseen baseballs", "decoy": "unseen other balls", "both": "both unseen"}
NAMES = {"plain_mc": "crop x1.2, identity question (pipeline verifier)", "plain_st": "crop x1.3, stitching question",
         "mask_mc": "surroundings hidden (r 1.05), identity question", "mask_st": "surroundings hidden (r 1.05), stitching question",
         "mask_st448": "same, 448 px input", "mask_st_r09": "surroundings hidden (r 0.9), stitching question (v2)",
         "factorized_r09": "surroundings hidden (r 0.9), factorized mc x stitch (ours, v3)",
         "q38_st_r09": "same view and question, Qwen3.8-27B (robustness check, not used)"}


def load_scores(n, stem):
    if n == "factorized_r09":
        pm = np.asarray(json.load(open(f"{D}/e1/scores/e1_mask_mc_r09_{stem}.json"))["probs"], float)
        ps = np.asarray(json.load(open(f"{D}/e1/scores/e1_mask_st_r09_{stem}.json"))["probs"], float)
        pm5 = pm[:, :5] / (pm[:, :5].sum(1, keepdims=True) + 1e-12)
        ps3 = ps[:, :3] / (ps[:, :3].sum(1, keepdims=True) + 1e-12)
        s = pm5[:, 0] * ps3[:, 0]
        s[(pm[:, 5] >= 0.5) | (ps[:, 3] >= 0.5)] = 0.0
        return s.tolist()
    return json.load(open(f"{D}/e1/scores/e1_{n}_{stem}.json"))["score"]


def auc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    if not len(pos) or not len(neg):
        return None
    r = np.argsort(np.argsort(np.r_[pos, neg], kind="mergesort"), kind="mergesort") + 1.0
    v = np.r_[pos, neg]                       # average ranks for ties
    for u in np.unique(v):
        r[v == u] = r[v == u].mean()
    return round(float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))), 3)


def main(a):
    out = {}
    for n in NAMES:
        src_n = "mask_mc_r09" if n == "factorized_r09" else n
        files = glob.glob(f"{D}/e1/scores/e1_{src_n}_spike*.json")
        files = [f for f in files if os.path.basename(f)[len(f"e1_{src_n}_spike"):-5].isdigit()]
        if len(files) < 16:
            continue
        sc, kind, size = [], [], []
        for i in range(1, 17):
            s = load_scores(n, f"spike{i}")
            P = json.load(open(f"{D}/spike{i}.json"))["phantoms"]
            sc += s
            kind += [p["kind"] for p in P]
            size += [p["size"] for p in P]
        sc, kind, size = np.array(sc), np.array(kind), np.array(size)
        e = dict(name=NAMES[n], n_phantoms=len(sc),
                 mean={k: round(float(sc[kind == k].mean()), 3) for k in ("baseball", "blank", "decoy")},
                 auc={f"{lo}-{hi}px": auc(sc[(kind == "baseball") & (size >= lo) & (size < hi)],
                                          sc[(kind == "blank") & (size >= lo) & (size < hi)])
                      for lo, hi in ((7, 10), (10, 13), (13, 22))},
                 auc_all=auc(sc[kind == "baseball"], sc[kind == "blank"]), scenes={})
        agg, jp = {}, []
        for f in sorted(glob.glob(f"{D}/e1/scores/e1_{src_n}_scene*.json")):
            i = os.path.basename(f)[len(f"e1_{src_n}_scene"):-5]
            if not i.isdigit():
                continue
            J = json.load(open(f"{D}/scene{i}.json"))
            cfg = J["config"]
            c = ("third set" if cfg.get("held_out_level", 1) >= 2 else
                 COND[cfg.get("held_out_part", "both") if cfg.get("held_out") else "none"])
            if cfg.get("group") == "jpeg":           # JPEG copy of another scene: compared with its original below
                Jo, fo = json.load(open(f"{D}/scene{cfg['jpeg_of']}.json")), f"{D}/e1/scores/e1_{src_n}_scene{cfg['jpeg_of']}.json"
                if os.path.exists(fo):
                    for p, v, vo in zip(J["phantoms"], load_scores(n, f"scene{i}"), load_scores(n, f"scene{cfg['jpeg_of']}")):
                        if p.get("visible", 1) >= 0.7:
                            lab = "stitched" if p["kind"] == "baseball" else "other" if p["kind"] == "decoy" else "plain"
                            jp.append((lab, p["size"], vo >= 0.5, v >= 0.5))
                continue
            if cfg.get("blind_below", 0) > 0 or (cfg.get("group") or "").startswith("dev"):
                continue                            # stitching removed by construction / not scored for every variant
            for p, v in zip(J["phantoms"], load_scores(n, f"scene{i}")):
                if p.get("visible", 1) < 0.7:
                    continue
                lab = ("stitched" if p["kind"] == "baseball" else "other ball" if p["kind"] == "decoy" else
                       "plain side, baseball pile" if p["truth_baseball"] else "white, marble pile")
                agg.setdefault(c, {}).setdefault(lab, []).append(v)
        for c, d in agg.items():
            e["scenes"][c] = {lab: dict(n=len(v), mean=round(float(np.mean(v)), 3), seen=round(float((np.array(v) >= 0.5).mean()), 3))
                              for lab, v in d.items()}
        if jp:      # stitching seen before and after one JPEG pass with the assignment image's tables, by size
            lab_, sz_ = np.array([r[0] for r in jp]), np.array([r[1] for r in jp])
            png_, jpg_ = np.array([r[2] for r in jp]), np.array([r[3] for r in jp])
            e["jpeg"] = {f"{lo}-{hi}": [int(m.sum()), round(float(png_[m].mean()), 3), round(float(jpg_[m].mean()), 3)]
                         for lo, hi in ((0, 11), (11, 14), (14, 17), (17, 99))
                         for m in [(lab_ == "stitched") & (sz_ >= lo) & (sz_ < hi)] if m.sum()}
            e["jpeg"]["plain"] = [int((lab_ == "plain").sum()), round(float(png_[lab_ == "plain"].mean()), 3),
                                  round(float(jpg_[lab_ == "plain"].mean()), 3)]
        out[n] = e
        print(f"{NAMES[n]}\n   phantoms: AUC {e['auc']}  all {e['auc_all']}   mean score {e['mean']}")
        if "jpeg" in e:
            print("   stitching seen, PNG -> one JPEG pass:", "  ".join(f"{k}: {100 * v[1]:.0f} -> {100 * v[2]:.0f}% (n {v[0]})" for k, v in e["jpeg"].items()))
        for c in list(COND.values()) + ["third set"]:
            if c in e["scenes"]:
                print(f"   {c:19s}", "  ".join(f"{lab}: {100 * v['seen']:.0f}% (n {v['n']})" for lab, v in e["scenes"][c].items()))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{D}/sensor_eval.json")
    main(ap.parse_args())
