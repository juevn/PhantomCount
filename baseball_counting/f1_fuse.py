"""Final count by evidence fusion over the candidate pool.

Each pooled candidate collects up to five pieces of evidence:

  point  : a pointing MLLM (Molmo2) pointed at it            (semantic, "this is a baseball")
  point_again : ... and pointed at it again in a run with a different zoom / tiling
  detect : a detection MLLM (Rex-Omni / Qwen3-VL grounding) boxed it at
           >= `det_min` different zoom levels                 (multi-scale consistency)
  verify : a verifier MLLM that only sees the zoomed crop says "baseball"
           (mean over several crop contexts = test-time augmentation)
  dense  : the self-distilled DINOv3 centre-ness heat-map has a peak on it

A candidate is counted if it has >= `min_votes` pieces of evidence. Because they
come from different models and different views of the image (whole tile vs. single
crop vs. dense features), agreement is a usable confidence signal without ground truth:
  votes >= 4 -> "certain",  3 -> "probable",  2 -> "possible".

Veto. The detector/pointer evidence is not always class-specific (Rex-Omni boxes every
ball when asked for baseballs). So a candidate is dropped when the multiple-choice
verifier confidently names a different kind of ball for it.
"""
import argparse

import numpy as np

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from x2_pool import pool

COL = {2: (255, 140, 0), 3: (0, 170, 0), 4: (0, 90, 255), 5: (0, 90, 255)}


def main(a):
    img = load_image(a.image)
    P = load_json(a.pool)
    B = np.asarray(P["boxes"], float)
    src = P["sources"]
    n = len(B)
    ctr = (B[:, :2] + B[:, 2:]) / 2
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])

    n_point = np.array([sum(s.startswith(a.point_prefix) for s in ss) for ss in src])
    e_point = n_point >= 1
    e_point2 = n_point >= a.point_min2     # pointed at again at another zoom level
    n_det = np.array([sum(s.startswith(p) for s in ss for p in a.det_prefix) for ss in src])
    e_det = n_det >= a.det_min
    vj = [load_json(f) for f in a.verify]
    V = np.stack([np.asarray(j["score"], float) for j in vj], 1)
    v_mean = V.mean(1)
    # class probabilities of the multiple-choice verifier, averaged over crop contexts:
    # [baseball, tennis ball, basketball, soccer ball, other ball/marble, not a ball]
    pc_ = np.mean([np.asarray(j["probs"], float) for j in vj], 0)
    p_named, p_other = pc_[:, 1:4].sum(1), pc_[:, 4]
    e_ver = v_mean >= a.verify_thr
    D = load_json(a.dense)
    pk = np.asarray(D["boxes"], float).reshape(-1, 4)
    pc = (pk[:, :2] + pk[:, 2:]) / 2
    d = np.linalg.norm(ctr[:, None] - pc[None], axis=2)            # [n, peaks]
    e_dense = (d.min(1) <= a.dense_frac * np.maximum(side, a.dense_min_side)
               if len(pk) else np.zeros(n, bool))

    E = np.stack([e_point, e_point2, e_det, e_ver, e_dense], 1)
    votes = E.sum(1)
    # priority for the final duplicate suppression: more evidence first, then verifier score
    prio = votes + 0.5 * v_mean + 0.01 * np.minimum(n_det, 4)
    # veto: the verifier confidently *names another kind of ball* (tennis / basketball /
    # soccer), or says "other ball / marble" while the candidate has only minimal support.
    veto = (p_named >= a.veto_thr) | ((p_other >= a.veto_thr) & (votes <= a.min_votes))
    # colour prior, self-calibrated: "a baseball is a light ball". The lightness threshold
    # is not hand-set: it is the `colour_pct`-th percentile of the candidates that already
    # have >= `certain_votes` pieces of evidence. It only applies to less certain candidates.
    import cv2
    from p1_circle_proposals import colour_cues
    rgb = np.asarray(img)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = np.array([colour_cues(rgb, hsv, c[0], c[1], max(s_, 6) / 2)[0]
                      for c, s_ in zip(ctr, side)])
    certain = white[votes >= a.certain_votes]
    white_thr = float(np.percentile(certain, a.colour_pct)) if len(certain) else 0.0
    veto_colour = (white < white_thr) & (votes < a.certain_votes)
    veto_mllm = veto.copy()
    veto = veto | veto_colour
    sel = np.where((votes >= a.min_votes) & ~veto)[0]
    keep, _ = pool(B[sel].tolist(), prio[sel], a.iou, a.center_frac, a.contain)
    idx = sel[keep]
    idx = idx[np.argsort(-prio[idx])]
    final = B[idx].tolist()
    fv = votes[idx]

    tag = a.tag
    draw_boxes(img, final, f"{a.out_dir}/{tag}.png", scale=3,
               colors=[COL[int(min(v, 5))] for v in fv],
               title=f"{tag}: {len(final)} baseballs  (orange=2, green=3, blue=4+ pieces of evidence)")
    contact_sheet(img, final, [f"{int(v)}v {v_mean[i]:.2f}" for i, v in zip(idx, fv)],
                  f"{a.out_dir}/{tag}_crops.png", cell=56, cols=30)
    names = ["point", "point_again", "detect", "verify", "dense"]
    by_votes = {str(k): int((fv >= k).sum()) for k in (2, 3, 4, 5)}
    single = {nm: int(E[:, j].sum()) for j, nm in enumerate(names)}
    loo = {}
    for j, nm in enumerate(names):     # leave-one-evidence-out: how much does each one matter?
        v2 = np.delete(E, j, 1).sum(1)
        s2 = np.where((v2 >= a.min_votes) & ~veto)[0]
        loo[f"without_{nm}"] = len(pool(B[s2].tolist(), prio[s2], a.iou, a.center_frac,
                                         a.contain)[0])
    save_json(dict(config=vars(a), count=len(final), n_candidates=n, count_by_min_votes=by_votes,
                   candidates_with_evidence=single, leave_one_out=loo,
                   n_vetoed=int(((votes >= a.min_votes) & veto).sum()),
                   n_vetoed_verifier=int(((votes >= a.min_votes) & veto_mllm).sum()),
                   n_vetoed_colour_only=int(((votes >= a.min_votes) & veto_colour
                                             & ~veto_mllm).sum()),
                   white_thr=round(white_thr, 3),
                   count_without_veto=len(pool(B[votes >= a.min_votes].tolist(),
                                               prio[votes >= a.min_votes], a.iou,
                                               a.center_frac, a.contain)[0]),
                   boxes=final, votes=fv.tolist(), verify_mean=v_mean[idx].tolist(),
                   evidence=[[nm for j, nm in enumerate(names) if E[i, j]] for i in idx],
                   pool_index=idx.tolist(), source="fusion",
                   # per pool candidate (used by the phantom analysis)
                   all=dict(votes=votes.tolist(), E=E.astype(int).tolist(),
                            veto_verifier=veto_mllm.tolist(), veto_colour=veto_colour.tolist(),
                            v_mean=v_mean.round(4).tolist())), f"{a.out_dir}/{tag}.json")
    print(f"[{tag}] candidates {n}; evidence {single}")
    print(f"[{tag}] final {len(final)}  by min votes {by_votes}  leave-one-out {loo}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--verify", nargs="+", required=True)
    ap.add_argument("--dense", default="outputs/d1_dense.json")
    ap.add_argument("--point_prefix", default="x1_molmo2")
    ap.add_argument("--det_prefix", nargs="+", default=["x1_rex_det", "x1_qwen3vl"])
    ap.add_argument("--point_min2", type=int, default=2)
    ap.add_argument("--det_min", type=int, default=2)
    ap.add_argument("--verify_thr", type=float, default=0.5)
    ap.add_argument("--dense_frac", type=float, default=0.5)
    ap.add_argument("--dense_min_side", type=float, default=10)
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--veto_thr", type=float, default=0.5)
    ap.add_argument("--certain_votes", type=int, default=4)
    ap.add_argument("--colour_pct", type=float, default=5)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--contain", type=float, default=0.6)
    ap.add_argument("--tag", default="f1_fusion")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
