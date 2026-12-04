"""Test-time self-distillation: turn noisy MLLM verifiers into an image-specific classifier.

Motivation. A zero-shot verifier judges every crop independently, on a 15-pixel
object, and is unsure for many of them. But this single image contains hundreds
of baseballs drawn in the *same style*. So we let the verifiers label only the
crops they agree on (confident positives / negatives = pseudo-labels), fit a small
linear probe on frozen SigLIP2 crop embeddings, and let the probe decide the
uncertain crops. No human label is used anywhere.

  1. consensus = mean of verifier scores
  2. pseudo-pos : consensus >= pos_thr and every verifier >= pos_min
     pseudo-neg : consensus <= neg_thr and every verifier <= neg_max
  3. logistic regression on embeddings, K-fold cross-fitting (a pseudo-labelled
     crop is always scored by a model that did not train on it)
  4. final = (probe + consensus) / 2  ->  repeat from 2 with `final` (self-training)
  5. keep final >= thr, then a last duplicate/part-box suppression

Everything (thresholds, folds, seed) is fixed before looking at the result.
"""
import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from common import contact_sheet, draw_boxes, load_image, load_json, save_json
from x2_pool import pool


def fit_predict(X, lab, C, folds, seed):
    """lab: 1 / 0 / -1 (unlabelled). Out-of-fold probability for labelled rows."""
    idx = np.where(lab >= 0)[0]
    p = np.zeros(len(X))
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    cnt = np.zeros(len(X))
    for tr, te in skf.split(idx, lab[idx]):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(X[idx[tr]], lab[idx[tr]])
        p[idx[te]] = clf.predict_proba(X[idx[te]])[:, 1]
        un = np.where(lab < 0)[0]
        p[un] += clf.predict_proba(X[un])[:, 1]
        cnt[un] += 1
    p[lab < 0] /= np.maximum(cnt[lab < 0], 1)
    return p


def main(a):
    img = load_image(a.image)
    P = load_json(a.pool)
    boxes = P["boxes"]
    S = np.stack([np.asarray(load_json(f)["score"], float) for f in a.scores], 1)
    X = np.load(a.emb)
    assert len(X) == len(boxes) == len(S)
    cons = S.mean(1)
    score, hist = cons.copy(), []
    lo_all, hi_all = S.min(1), S.max(1)
    for it in range(a.iters):
        if it == 0:
            pos = (score >= a.pos_thr) & (lo_all >= a.pos_min)
            neg = (score <= a.neg_thr) & (hi_all <= a.neg_max)
        else:
            pos, neg = score >= a.pos_thr, score <= a.neg_thr
        lab = np.where(pos, 1, np.where(neg, 0, -1))
        if min(pos.sum(), neg.sum()) < a.folds:   # too few pseudo-labels of one class
            print(f"pseudo-labels: {int(pos.sum())} pos / {int(neg.sum())} neg -> no probe")
            probe = cons.copy()
            break
        probe = fit_predict(X, lab, a.C, a.folds, a.seed)
        score = (probe + cons) / 2
        oof = ((probe[lab >= 0] >= 0.5) == lab[lab >= 0]).mean()
        hist.append(dict(iter=it, n_pos=int(pos.sum()), n_neg=int(neg.sum()),
                         n_unlabelled=int((lab < 0).sum()), oof_acc=round(float(oof), 4),
                         n_final=int((score >= a.thr).sum())))
        print(hist[-1])

    sel = np.where(score >= a.thr)[0]
    keep, _ = pool([boxes[i] for i in sel], score[sel], a.iou, a.center_frac, a.contain)
    final_idx = sel[keep]
    final = [boxes[i] for i in final_idx]
    tag = a.tag
    draw_boxes(img, final, f"{a.out_dir}/{tag}.png", scale=3,
               title=f"{tag}: {len(final)} baseballs")
    order = np.argsort(-score)
    contact_sheet(img, [boxes[i] for i in order], [f"{score[i]:.2f}" for i in order],
                  f"{a.out_dir}/{tag}_crops.png", cell=48, cols=40)
    save_json(dict(config=vars(a), count=len(final), n_candidates=len(boxes),
                   n_above_thr=int(len(sel)), history=hist, boxes=final,
                   final_index=final_idx.tolist(), all_boxes=boxes, score=score.tolist(),
                   probe=probe.tolist(), consensus=cons.tolist(),
                   count_by_thr={str(t): int((score >= t).sum()) for t in (0.3, 0.4, 0.5, 0.6, 0.7)},
                   n_unsure=int(((score >= 0.3) & (score < 0.7)).sum()),
                   source="selftrain"), f"{a.out_dir}/{tag}.json")
    print(f"[{tag}] candidates {len(boxes)} -> above thr {len(sel)} -> final {len(final)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--tag", default="s1_selftrain")
    ap.add_argument("--pos_thr", type=float, default=0.75)
    ap.add_argument("--pos_min", type=float, default=0.5)
    ap.add_argument("--neg_thr", type=float, default=0.2)
    ap.add_argument("--neg_max", type=float, default=0.5)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--contain", type=float, default=0.6)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
