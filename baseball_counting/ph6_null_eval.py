"""Null test: the complete pipeline re-run on the *unmodified* image (and on spiked images).

Separates two reasons why a natural detection may disappear in a spiked run:
  run-to-run noise of the pipeline itself (seen in the null runs), and
  interference caused by the added objects (the excess seen in the spiked runs).
Also gives the test-retest reliability of the final decision by evidence tier.
"""
import argparse
import glob

import numpy as np

from common import load_json, save_json


def centres(F):
    b = np.asarray(F["boxes"], float)
    return (b[:, :2] + b[:, 2:]) / 2, (b[:, 2:] - b[:, :2]).max(1)


def compare(F0, F1, exclude=None):
    c0, s0 = centres(F0)
    c1, _ = centres(F1)
    if exclude is not None and len(exclude):
        pc, ps = exclude
        c1 = c1[~(np.linalg.norm(c1[:, None] - pc[None], axis=2) <= 0.5 * ps[None]).any(1)]
    d = np.linalg.norm(c0[:, None] - c1[None], axis=2)
    kept = d.min(1) <= 0.5 * s0
    new = d.min(0) > 5
    ev = np.asarray(F0["votes"])
    tier = {str(k): [int(kept[ev == k].sum()), int((ev == k).sum())] for k in sorted(set(ev.tolist()))}
    return dict(count=int(len(c1)), kept=round(float(kept.mean()), 3), lost=int((~kept).sum()),
                new=int(new.sum()), kept_by_evidence=tier), kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--extra", nargs="*", default=[], help="other complete runs on the clean image")
    a = ap.parse_args()
    F0 = load_json(f"{a.clean}/f1_fusion.json")
    out = dict(clean_count=F0["count"], null={}, spiked={})
    keeps = []
    for r in sorted(glob.glob(f"{a.dir}/nrun*/f1_fusion.json")) + [f"{e}/f1_fusion.json" for e in a.extra]:
        out["null"][r], k = compare(F0, load_json(r))
        keeps.append(k)
    sk = []
    for sp in sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s),
                     key=lambda s: int(s.split("spike")[-1][:-5])):
        f = sp.replace("spike", "run")[:-5] + "/f1_fusion.json"
        if not glob.glob(f):
            continue
        S = load_json(sp)["phantoms"]
        ex = (np.array([[p["x"], p["y"]] for p in S]), np.array([p["size"] for p in S]))
        out["spiked"][sp], k = compare(F0, load_json(f), ex)
        sk.append(k)
    sk = np.array(sk)
    ev = np.asarray(F0["votes"])
    out["summary"] = dict(
        null_kept=[v["kept"] for v in out["null"].values()],
        null_count=[v["count"] for v in out["null"].values()],
        spiked_kept_mean=round(float(sk.mean()), 3),
        spiked_background_count=[v["count"] for v in out["spiked"].values()],
        spiked_background_mean_sd=[round(float(np.mean([v["count"] for v in out["spiked"].values()])), 1),
                                   round(float(np.std([v["count"] for v in out["spiked"].values()])), 1)],
        always_kept=int(sk.all(0).sum()), kept_in_90pct=int((sk.mean(0) >= 0.9).sum()),
        kept_in_half=int((sk.mean(0) >= 0.5).sum()),
        stability_by_evidence={str(k): round(float(sk[:, ev == k].mean()), 3) for k in sorted(set(ev.tolist()))})
    # replicate consensus: cluster the natural detections of all runs (clean + spiked), and
    # count the clusters found in at least a share f of the runs (stability selection)
    reps = [np.c_[centres(F0)[0], centres(F0)[1]]]
    for sp in out["spiked"]:
        F1 = load_json(sp.replace("spike", "run")[:-5] + "/f1_fusion.json")
        S = load_json(sp)["phantoms"]
        pc, ps = np.array([[p["x"], p["y"]] for p in S]), np.array([p["size"] for p in S])
        c1, s1 = centres(F1)
        m = ~(np.linalg.norm(c1[:, None] - pc[None], axis=2) <= 0.5 * ps[None]).any(1)
        reps.append(np.c_[c1[m], s1[m]])
    cl = []                                             # [x, y, size, set(run ids)]
    for ri, R in enumerate(reps):
        for x, y, s_ in R:
            j = next((j for j, c in enumerate(cl) if np.hypot(c[0] - x, c[1] - y) <= 0.5 * max(c[2], 6)
                      and ri not in c[3]), None)
            if j is None:
                cl.append([x, y, s_, {ri}])
            else:
                cl[j][3].add(ri)
    freq = np.array([len(c[3]) / len(reps) for c in cl])
    out["summary"]["replicates"] = len(reps)
    out["summary"]["consensus_count"] = {str(f): int((freq >= f).sum()) for f in (0.25, 0.5, 0.75, 0.9, 1.0)}
    out["summary"]["expected_count_sum_of_frequencies"] = round(float(freq.sum()), 1)
    out["consensus"] = dict(x=[round(c[0], 1) for c in cl], y=[round(c[1], 1) for c in cl],
                            size=[round(c[2], 1) for c in cl], freq=freq.round(3).tolist())
    if keeps:
        kk = np.array(keeps)
        out["summary"]["null_stability_by_evidence"] = {
            str(k): round(float(kk[:, ev == k].mean()), 3) for k in sorted(set(ev.tolist()))}
    save_json(dict(out, per_object_stability=sk.mean(0).round(3).tolist()), f"{a.dir}/null_eval.json")
    for k, v in out["summary"].items():
        print(k, v)
