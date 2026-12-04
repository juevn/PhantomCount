"""Pool candidates from several generators into one candidate table.

Duplicates are merged with three rules: IoU, centre distance, and containment
(a small box mostly inside another box is a part of the same ball; OWLv2 often
emits such part-boxes). The pool keeps which sources proposed each candidate.
"""
import argparse

import numpy as np

from common import draw_boxes, iou_matrix, load_image, load_json, save_json


def containment(B):
    """C[i, j] = area(i & j) / area(i)."""
    ix0 = np.maximum(B[:, None, 0], B[None, :, 0])
    iy0 = np.maximum(B[:, None, 1], B[None, :, 1])
    ix1 = np.minimum(B[:, None, 2], B[None, :, 2])
    iy1 = np.minimum(B[:, None, 3], B[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (area[:, None] + 1e-9)


def group_boxes(B, small=0.75, apart=0.25, min_inside=2):
    """Boxes drawn around a *group* of balls (e.g. a whole bucket): they contain the
    centres of >= `min_inside` clearly smaller boxes that are not just their own duplicates."""
    B = np.asarray(B, float).reshape(-1, 4)
    ctr = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    inside = ((ctr[None, :, 0] >= B[:, None, 0]) & (ctr[None, :, 0] <= B[:, None, 2]) &
              (ctr[None, :, 1] >= B[:, None, 1]) & (ctr[None, :, 1] <= B[:, None, 3]))
    smaller = side[None, :] <= small * side[:, None]
    off = np.linalg.norm(ctr[:, None] - ctr[None], axis=2) > apart * side[:, None]
    return (inside & smaller & off).sum(1) >= min_inside


def pool(boxes, prio, iou_thr=0.4, center_frac=0.5, contain_thr=0.7, max_ratio=4.0):
    """Greedy merge in priority order. Returns (keep indices, owner index per box)."""
    B = np.asarray(boxes, float).reshape(-1, 4)
    n = len(B)
    if n == 0:
        return np.zeros(0, int), np.zeros(0, int)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    ctr = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    iou = iou_matrix(B, B)
    con = containment(B)
    dist = np.linalg.norm(ctr[:, None] - ctr[None], axis=2)
    dup = (iou >= iou_thr) | (dist < center_frac * np.minimum(side[:, None], side[None]))
    owner = -np.ones(n, int)
    keep = []
    for i in np.argsort(-np.asarray(prio, float), kind="stable"):
        if owner[i] >= 0:
            continue
        keep.append(int(i))
        free = owner < 0
        # j is absorbed if duplicate of i, or j is a part-box mostly inside i
        # (only if i is not much larger than j: a big box must not swallow separate balls)
        absorb = free & (dup[i] | ((con[:, i] >= contain_thr) & (area[i] <= max_ratio * area)))
        owner[absorb] = i
    return keep, owner


def main(args):
    img = load_image(args.image)
    boxes, prio, src = [], [], []
    names = []
    for k, spec in enumerate(args.inputs):
        path, _, w = spec.partition(":")
        d = load_json(path)
        name = path.split("/")[-1].replace(".json", "")
        names.append(name)
        b = d.get("all_boxes") or d["boxes"]
        s = d.get("scores") or d.get("det_scores") or [1.0] * len(b)
        s = np.asarray(s, float)
        # rank-normalise scores inside a source so sources are comparable
        r = (np.argsort(np.argsort(s)) + 1) / max(len(s), 1)
        boxes += b
        prio += (float(w or 1.0) + 0.01 * r).tolist()
        src += [k] * len(b)
    g = group_boxes(boxes)
    n_all = len(boxes)
    boxes = [b for b, x in zip(boxes, g) if not x]
    prio = [p for p, x in zip(prio, g) if not x]
    src = [k for k, x in zip(src, g) if not x]
    print(f"dropped {int(g.sum())} group boxes of {n_all}")
    keep, owner = pool(boxes, prio, args.iou, args.center_frac, args.contain)
    out_boxes = [boxes[i] for i in keep]
    sources = [sorted({names[src[j]] for j in np.where(owner == i)[0]}) for i in keep]
    by_src = {n: sum(n in s for s in sources) for n in names}
    draw_boxes(img, out_boxes, f"{args.out_dir}/{args.tag}.png", scale=3, numbers=False,
               title=f"{args.tag}: {len(out_boxes)} pooled candidates")
    save_json(dict(config=vars(args), count=len(out_boxes), boxes=out_boxes, sources=sources,
                   n_votes=[len(s) for s in sources], by_source=by_src, names=names,
                   source="pool"), f"{args.out_dir}/{args.tag}.json")
    print(f"[{args.tag}] {len(boxes)} -> {len(out_boxes)} candidates; per source {by_src}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="json paths, optionally path:priority (higher = box kept on merge)")
    ap.add_argument("--tag", default="pool")
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--contain", type=float, default=0.7)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
