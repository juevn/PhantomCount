"""Counting with non-selective sensors: a generalized standard addition method (GSAM).

Analytical chemistry meets the same problem as we do. A sensor responds to the analyte *and*
to interferents; several such sensors, none of them selective, can still measure every
component if their response matrix K is known, and K is obtained by *standard additions*:
known amounts are added to the sample itself (Saxberg & Kowalski 1979).

Here the "analytes" are four latent kinds of ball and every model is a sensor:

    S   ball with visible stitching                     (baseball phantoms)
    Wb  stitch-less white ball in a baseball pile       (blank phantoms in baseball piles)
    Wm  stitch-less white ball among other balls        (blank phantoms in marble piles)
    O   other ball                                      (decoy phantoms)

    C_r = sum_t K[r, t] N_t   (+ noise),      number of baseballs  N = N_S + N_Wb.

K[r, t] = probability that sensor r fires on a phantom of kind t, measured on the spiked
images (the phantoms went through the complete pipeline). C_r is the number of objects in
the clean image on which sensor r fires. N is the non-negative least-squares solution,
weighted by the test-retest noise of each sensor (measured: the same natural objects were
re-analysed in every spiked image).

Identifiability is a rank condition: N is identified iff (1, 1, 0, 0) lies in the row space
of K. A sensor that only sees one crop cannot tell Wb from Wm (equal columns), so with such
sensors alone only N_Wb + N_Wm is identified and N is merely bounded:
N_S <= N <= N_S + N_W. Sensors that see context (tile-level pointing, the divide-and-count
audit) have different Wb / Wm columns and restore the rank.
"""
import argparse
import glob

import numpy as np
from scipy.optimize import nnls

from common import load_json, save_json
from ph3_phantom_fusion import FEATS, features
from x2_pool import pool

TYPES = ["S", "Wb", "Wm", "O"]
F_ = FEATS.index
SENSORS = {
    "in object set": lambda X, hand: np.ones(len(X), bool),
    "point >=1 zoom (Molmo2)": lambda X, hand: X[:, F_("n_point")] >= 0.25,
    "point >=2 zooms": lambda X, hand: X[:, F_("n_point")] >= 0.5,
    "point all 4 zooms": lambda X, hand: X[:, F_("n_point")] >= 1.0,
    "detect >=1 zoom (Rex-Omni)": lambda X, hand: X[:, F_("n_detect")] >= 0.25,
    "detect >=2 zooms": lambda X, hand: X[:, F_("n_detect")] >= 0.5,
    "exemplar (Rex-Omni)": lambda X, hand: X[:, F_("exemplar")] > 0,
    "Grounding DINO family": lambda X, hand: X[:, F_("gdino")] > 0,
    "Qwen3-VL grounding": lambda X, hand: X[:, F_("qwen_ground")] > 0,
    "verify, crop x1.2": lambda X, hand: X[:, F_("ver_c1.2")] >= 0.5,
    "verify, crop x1.6": lambda X, hand: X[:, F_("ver_c1.6")] >= 0.5,
    "verify, crop x2.4": lambda X, hand: X[:, F_("ver_c2.4")] >= 0.5,
    "verifier: other ball": lambda X, hand: (X[:, F_("ver_named_other")] + X[:, F_("ver_other_ball")]) >= 0.5,
    "dense probe peak": lambda X, hand: X[:, F_("dense")] > 0,
    "agreement fusion (hand rule)": lambda X, hand: hand,
}
CROP_ONLY = ["verify, crop x1.2", "verify, crop x1.6", "verifier: other ball", "in object set"]


def objects(run, image, min_votes=2):
    B, X, votes, veto, vm, F = features(run, image)
    named = X[:, F_("ver_named_other")] + X[:, F_("ver_other_ball")]
    other = (votes < min_votes) & (named >= 0.8)
    sel = np.where((votes >= min_votes) | other)[0]
    prio = (votes >= min_votes) * 10 + votes + 0.5 * vm
    keep, _ = pool(B[sel].tolist(), prio[sel], 0.4, 0.5, 0.6)
    obj = sel[keep]
    hand = np.isin(obj, F["pool_index"])
    R = np.stack([f(X[obj], hand) for f in SENSORS.values()], 1)
    return B[obj], R


def ptype(p, proxy):
    if p["kind"] == "baseball":
        return "So" if "So" in TYPES and p.get("visible", 1.0) < 0.9 else "S"
    if p["kind"] == "decoy":
        return "O"
    if "truth_baseball" in p:
        return "Wb" if p["truth_baseball"] else "Wm"
    return ("Wb" if p["context"] == "pile" else "Wm") if proxy else None


def phantom_table(spikes, proxy):
    """One row per phantom: type, image, sensor responses (zeros if it is not in the object set)."""
    rows = []
    for sp in spikes:
        Bo, R = objects(sp.replace("spike", "run")[:-5], sp[:-5] + ".png")
        c, side = (Bo[:, :2] + Bo[:, 2:]) / 2, (Bo[:, 2:] - Bo[:, :2]).max(1)
        for p in load_json(sp)["phantoms"]:
            d = np.linalg.norm(c - [p["x"], p["y"]], axis=1)
            m = np.where((d <= 0.5 * p["size"]) & (side <= 2.2 * p["size"]) & (side >= 0.45 * p["size"]))[0]
            r = R[m[np.argmax(R[m].sum(1))]] if len(m) else np.zeros(R.shape[1], bool)
            rows.append(dict(image=sp, type=ptype(p, proxy), kind=p["kind"], context=p["context"],
                             x=p["x"], y=p["y"], r=r))
    return rows


def audit_tiles(path):
    d = load_json(path)
    return {tuple(t["tile"]): t["mllm"] for t in d["tiles"]}, d["sum_mllm"]


def solve(K, C, sd):
    A, b = K / sd[:, None], C / sd
    N, _ = nnls(A, b)
    return N


def profile(K, C, sd, base, grid):
    """Profile of the weighted residual over the number of baseballs N = base . n:
    chi2(N) = min_{n >= 0, base.n = N} |(K n - C) / sd|^2   (the constraint as a stiff row)."""
    A, b = K / sd[:, None], C / sd
    big = 1e3
    out = []
    for N in grid:
        n, _ = nnls(np.vstack([A, big * base]), np.append(b, big * N))
        out.append(float((((A @ n) - b) ** 2).sum()))
    return np.array(out)


def interval(grid, chi2, dof):
    """Profile interval; chi2 is rescaled by the Birge ratio when the fit is poor (chi2_min/dof > 1),
    the usual treatment of unexplained scatter in metrology."""
    scale = max(chi2.min() / max(dof, 1), 1.0)
    ok = grid[(chi2 - chi2.min()) / scale <= 3.84]
    return [float(ok.min()), float(ok.max())], float(np.sqrt(scale))


def main(a):
    global TYPES
    if a.occluded:                 # fifth analyte: partly hidden baseball (visible share < 0.9)
        TYPES = ["S", "So", "Wb", "Wm", "O"]
    T = TYPES.index
    base = np.array([t in ("S", "So", "Wb") for t in TYPES], float)       # baseballs
    wtot = np.array([t in ("Wb", "Wm") for t in TYPES], float)
    split = np.zeros(len(TYPES)); split[T("Wb")], split[T("Wm")] = 1, -1
    spikes = sorted((s for s in glob.glob(f"{a.dir}/spike*.json") if "_boxes" not in s),
                    key=lambda s: int(s.split("spike")[-1][:-5]))
    spikes = [s for s in spikes if glob.glob(s.replace("spike", "run")[:-5] + "/f1_fusion.json")]
    rows = phantom_table(spikes, a.w_proxy)
    typ = np.array([r["type"] or "-" for r in rows])
    img = np.array([r["image"] for r in rows])
    Rph = np.stack([r["r"] for r in rows]).astype(float)
    names = list(SENSORS)
    if a.pile_context_only:        # natural balls live in piles: use phantoms placed in piles
        use = np.array([r["context"] == "pile" or r["type"] in ("Wb", "Wm") for r in rows])
    else:
        use = np.ones(len(rows), bool)

    def Kmat(mask):
        return np.stack([Rph[mask & (typ == t)].mean(0) if (mask & (typ == t)).any()
                         else np.zeros(len(names)) for t in TYPES], 1)           # [sensors, types]

    K = Kmat(use)
    Bc, Rc = objects(a.clean, a.image)
    C = Rc.sum(0).astype(float)

    # test-retest noise of every sensor: the natural objects, re-analysed in each spiked image
    bg = []
    for sp in spikes:
        Bo, R = objects(sp.replace("spike", "run")[:-5], sp[:-5] + ".png")
        c = (Bo[:, :2] + Bo[:, 2:]) / 2
        S = load_json(sp)["phantoms"]
        pc = np.array([[p["x"], p["y"]] for p in S])
        ps = np.array([p["size"] for p in S])
        isph = (np.linalg.norm(c[:, None] - pc[None], axis=2) <= 0.6 * ps[None]).any(1)
        bg.append(R[~isph].sum(0))
    bg = np.array(bg, float)
    sd = np.sqrt(bg.var(0) + 1.0)
    bias = bg.mean(0) - C

    # optional scene-level sensor: divide-and-count audit (tile-level standard addition)
    scene = {}
    try:
        t0, s0 = audit_tiles(f"{a.clean}/a1_tile_audit.json")
        Xr, yr, sums = [], [], []
        for sp in spikes:
            ts, ss = audit_tiles(sp.replace("spike", "run")[:-5] + "/a1_tile_audit.json")
            sums.append(ss)
            for t, v in ts.items():
                k = [sum(1 for r in rows if r["image"] == sp and r["type"] == ty and
                         t[0] <= r["x"] < t[2] and t[1] <= r["y"] < t[3]) for ty in TYPES]
                if None not in (v, t0.get(t)):
                    Xr.append(k), yr.append(v - t0[t])
        Xr, yr = np.array(Xr, float), np.array(yr, float)
        beta, res, _, _ = np.linalg.lstsq(Xr, yr, rcond=None)
        dof = max(len(yr) - len(TYPES), 1)
        s2 = float(((yr - Xr @ beta) ** 2).sum() / dof)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(Xr.T @ Xr)))
        scene = dict(name="divide-and-count audit", K=beta.round(3).tolist(), K_se=se.round(3).tolist(),
                     C=float(s0), sd=float(np.std(np.array(sums) - s0 - (np.array(
                         [[sum(1 for r in rows if r["image"] == sp and r["type"] == ty) for ty in TYPES]
                          for sp in spikes]) @ beta))) + 1.0, n_tile_obs=len(yr))
    except FileNotFoundError:
        pass

    def stack(K_, C_, sd_, keep, with_scene):
        Ks, Cs, ss = K_[keep], C_[keep], sd_[keep]
        if with_scene and scene:
            Ks = np.vstack([Ks, scene["K"]])
            Cs, ss = np.append(Cs, scene["C"]), np.append(ss, scene["sd"])
        return Ks, Cs, ss

    allk = np.ones(len(names), bool)
    crop = np.array([n in CROP_ONLY for n in names])
    sets = {"all sensors": (allk, True), "object-level sensors": (allk, False),
            "crop-only sensors": (crop, False)}
    rng = np.random.default_rng(0)
    out = dict(config=vars(a), types=TYPES, sensors=names, n_images=len(spikes),
               n_phantoms={t: int((use & (typ == t)).sum()) for t in TYPES},
               K=K.round(3).tolist(), C=C.tolist(), sensor_sd=sd.round(2).tolist(),
               retest_bias=bias.round(1).tolist(), scene=scene, estimates={})
    for nm, (keep, ws) in sets.items():
        Ks, Cs, ss = stack(K, C, sd, keep, ws)
        N = solve(Ks, Cs, ss)
        boot = []
        idx = np.where(use)[0]
        for _ in range(a.boot):
            bi = rng.choice(idx, len(idx))
            Kb = np.stack([Rph[bi][typ[bi] == t].mean(0) if (typ[bi] == t).any()
                           else K[:, j] for j, t in enumerate(TYPES)], 1)
            Cb = C + rng.normal(0, sd)
            Kb_, Cb_, sb_ = stack(Kb, Cb, sd, keep, False)
            if ws and scene:
                Kb_ = np.vstack([Kb_, np.array(scene["K"]) + rng.normal(0, scene["K_se"])])
                Cb_ = np.append(Cb_, scene["C"] + rng.normal(0, scene["sd"]))
                sb_ = np.append(sb_, scene["sd"])
            boot.append(solve(Kb_, Cb_, sb_))
        boot = np.array(boot)
        A = Ks / ss[:, None]
        sv = np.linalg.svd(A, compute_uv=False)
        # how well is the split Wb - Wm determined? (direction (0, 1, -1, 0))
        cov = np.linalg.pinv(A.T @ A)
        ci = lambda v: [round(float(q), 1) for q in np.percentile(v, [2.5, 97.5])]
        out["estimates"][nm] = dict(
            N={t: round(float(v), 1) for t, v in zip(TYPES, N)},
            N_baseball=round(float(N @ base), 1), ci95_baseball=ci(boot @ base),
            ci95={t: ci(boot[:, j]) for j, t in enumerate(TYPES)},
            N_W_total=round(float(N @ wtot), 1), ci95_W_total=ci(boot @ wtot),
            bounds=[round(float(N @ base - N[T("Wb")]), 1), round(float(N @ base + N[T("Wm")]), 1)],
            n_sensors=int(len(Cs)), condition_number=round(float(sv[0] / max(sv[-1], 1e-12)), 1),
            sd_split_Wb_minus_Wm=round(float(np.sqrt(split @ cov @ split)), 1),
            residual_rms_in_sd=round(float(np.sqrt((((Ks @ N) - Cs) / ss) ** 2).mean()), 2))
        grid = np.arange(0, 601, 2.0)
        chi = profile(Ks, Cs, ss, base, grid)
        iv, birge = interval(grid, chi, len(Cs) - len(TYPES))
        out["estimates"][nm].update(profile_interval95=iv, birge_ratio=round(birge, 2),
                                    profile=dict(N=grid.tolist(), chi2=chi.round(2).tolist()))

    # leave-one-image-out differential test with known additions
    diff = []
    for sp in spikes:
        Kl = Kmat(use & (img != sp))
        Bo, R = objects(sp.replace("spike", "run")[:-5], sp[:-5] + ".png")
        Ns = solve(Kl, R.sum(0).astype(float), sd)
        Nc = solve(Kl, C, sd)
        k = [int(((img == sp) & (typ == t)).sum()) for t in TYPES]
        kb = int(sum(1 for r in rows if r["image"] == sp and r["kind"] == "blank"))
        diff.append(dict(image=sp, added=k, added_blank_any=kb, dN=(Ns - Nc).round(1).tolist()))
    out["differential"] = diff
    vis = np.array([t in ("S", "So") for t in TYPES], float)
    dS = np.array([np.array(d["dN"]) @ vis - np.array(d["added"]) @ vis for d in diff])
    out["differential_summary"] = dict(mae_S=round(float(np.abs(dS).mean()), 1),
                                       bias_S=round(float(dS.mean()), 1))
    r4 = [d for d in diff if np.array(d["added"]) @ wtot > 0 and not a.w_proxy]
    if r4:
        e = np.array([np.array(d["dN"]) @ base - np.array(d["added"]) @ base for d in r4])
        out["differential_summary"].update(
            piles_mae_baseball=round(float(np.abs(e).mean()), 1), piles_bias_baseball=round(float(e.mean()), 1),
            piles_true=[int(np.array(d["added"]) @ base) for d in r4],
            piles_est=[round(float(np.array(d["dN"]) @ base), 1) for d in r4])
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    print("phantoms", out["n_phantoms"])
    print(f"{'sensor':32s} {'C':>5s} {'sd':>5s}   K: " + "  ".join(f"{t:>5s}" for t in TYPES))
    for i, n in enumerate(names):
        print(f"{n:32s} {C[i]:5.0f} {sd[i]:5.1f}      " + "  ".join(f"{v:5.2f}" for v in K[i]))
    if scene:
        print(f"{scene['name']:32s} {scene['C']:5.0f} {scene['sd']:5.1f}      " +
              "  ".join(f"{v:5.2f}" for v in scene["K"]), " se", scene["K_se"])
    for nm, e in out["estimates"].items():
        print(nm, {k: v for k, v in e.items() if k != "profile"})
    print("differential", out["differential_summary"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--w_proxy", action="store_true",
                    help="no pile phantoms yet: use blank-in-pile / blank-free as Wb / Wm")
    ap.add_argument("--pile_context_only", action="store_true")
    ap.add_argument("--occluded", action="store_true", help="split S into fully visible / partly hidden")
    ap.add_argument("--boot", type=int, default=500)
    ap.add_argument("--tag", default="g1_gsam")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
