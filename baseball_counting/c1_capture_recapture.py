"""How many baseballs did *no* model find?  Capture-recapture (ecology).

Ecologists estimate the size of an animal population from repeated trapping: if two
independent surveys catch n1 and n2 animals and m of them are caught twice, the
population is about n1*n2/m (Lincoln-Petersen). With many surveys, the number of
animals seen exactly once (f1) and exactly twice (f2) gives Chao's lower bound

    N >= S_obs + f1^2 / (2 f2)            (bias-corrected form is used below)

Here an "animal" is a baseball and a "survey" is one detector run. A ball that is easy
to see is caught by every survey; a hard one by one or none. Because we do not know
which candidates are baseballs, every candidate is weighted by its posterior from the
latent class model, so f1, f2, n1, n2, m are all *expected* counts.

Estimates reported
  - Lincoln-Petersen (Chapman's unbiased form) for pairs of different model families
  - Chao lower bound across model families
  - Chao lower bound across repeated runs of one model (zoom levels / mirror flips)
  - coverage (share of the estimated population that was observed), also per ball size
Heterogeneous catchability (small, blurred balls are missed by all surveys alike) makes
the surveys positively dependent, so these are lower bounds on the missed part.
"""
import argparse
import itertools

import numpy as np

from common import load_json, save_json

FAMILIES = {"Molmo2 (point)": ["x1_molmo2"], "Rex-Omni (detect)": ["x1_rex_det"],
            "Rex-Omni (point)": ["x1_rex_pt"], "Rex-Omni (exemplar)": ["x1_rex_exemplar"],
            "OWLv2": ["x1_owlv2"], "Grounding DINO": ["x1_gdino", "x1_llmdet", "x1_mmgdino"],
            "Qwen3-VL (ground)": ["x1_qwen3vl"], "Hough circles": ["p1_circles"]}


def chao(w, k):
    """Weighted bias-corrected Chao1. w: weights, k: number of captures (>= 1)."""
    S = w[k >= 1].sum()
    f1, f2 = w[k == 1].sum(), w[k == 2].sum()
    f0 = f1 * max(f1 - 1, 0) / (2 * (f2 + 1))
    return dict(observed=round(float(S), 1), f1=round(float(f1), 1), f2=round(float(f2), 1),
                unseen=round(float(f0), 1), N=round(float(S + f0), 1),
                coverage=round(float(S / max(S + f0, 1e-9)), 3))


def main(a):
    P = load_json(a.pool)
    L = load_json(a.latent)
    src = P["sources"]
    B = np.asarray(P["boxes"], float)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    w_def = np.asarray(L["posterior"])
    w_all = w_def + L["ambiguous"]["prevalence_median"] * np.asarray(L["posterior_ambiguous"])
    cap = np.stack([[any(s.startswith(p) for s in ss for p in pref) for ss in src]
                    for pref in FAMILIES.values()], 1)                 # [n, families]
    fam = list(FAMILIES)
    out = dict(config=vars(a))
    for label, w in (("definite", w_def), ("definite+ambiguous", w_all)):
        res = {}
        # Lincoln-Petersen / Chapman for every pair of families
        lp = {}
        for i, j in itertools.combinations(range(len(fam)), 2):
            n1, n2 = (w * cap[:, i]).sum(), (w * cap[:, j]).sum()
            m = (w * cap[:, i] * cap[:, j]).sum()
            if min(n1, n2) >= 20:
                lp[f"{fam[i]} x {fam[j]}"] = round(float((n1 + 1) * (n2 + 1) / (m + 1) - 1), 1)
        res["lincoln_petersen"] = lp
        v = np.array(list(lp.values()))
        res["lp_median"], res["lp_range"] = float(np.median(v)), [float(v.min()), float(v.max())]
        res["chao_families"] = chao(w, cap.sum(1))
        # repeated runs of one model as capture occasions
        for name, pref in (("Molmo2 runs", "x1_molmo2"), ("Rex-Omni runs", "x1_rex_det")):
            k = np.array([sum(s.startswith(pref) for s in ss) for ss in src])
            res[f"chao_{name}"] = dict(n_runs=len([n for n in P["names"] if n.startswith(pref)]),
                                       **chao(w, k))
        # catchability by size: small balls are seen by fewer surveys
        q = np.quantile(side[w > 0.5], [1 / 3, 2 / 3]) if (w > 0.5).sum() > 10 else [10, 14]
        strata = {}
        for nm, msk in (("small", side < q[0]), ("medium", (side >= q[0]) & (side < q[1])),
                        ("large", side >= q[1])):
            c = chao(w * msk, cap.sum(1))
            c["mean_captures"] = round(float((w * msk * cap.sum(1)).sum() / max((w * msk).sum(), 1e-9)), 2)
            strata[f"{nm} (<{q[0]:.0f}px)" if nm == "small" else nm] = c
        res["by_size"] = strata
        res["chao_stratified_N"] = round(sum(c["N"] for c in strata.values()), 1)
        out[label] = res
        print(f"[{label}] observed {res['chao_families']['observed']}  "
              f"Chao N>={res['chao_families']['N']} (coverage {res['chao_families']['coverage']})  "
              f"size-stratified N>={res['chao_stratified_N']}  "
              f"LP median {res['lp_median']:.0f} range {res['lp_range']}")
        for k_, v_ in strata.items():
            print(f"    {k_:16s} obs {v_['observed']:6.1f} unseen {v_['unseen']:5.1f} "
                  f"coverage {v_['coverage']:.2f} mean captures {v_['mean_captures']}")
        for nm in ("Molmo2 runs", "Rex-Omni runs"):
            print(f"    {nm}: {res['chao_' + nm]}")
    save_json(out, f"{a.out_dir}/{a.tag}.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--latent", default="outputs/f2_latent.json")
    ap.add_argument("--tag", default="c1_capture")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
