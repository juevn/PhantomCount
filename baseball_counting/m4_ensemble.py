"""Combine detections from several methods (e.g. m2 tile+verify, m3, m5).

Each detection becomes a 'cluster' of boxes that point to the same ball.
votes = number of different methods that found it.
--min_votes 1 : union (high recall)   --min_votes 2 : agreement (high precision)
Also reports pairwise agreement, which works as a sanity check without ground truth.
"""
import argparse
import itertools

import numpy as np

from common import draw_boxes, iou_matrix, load_image, load_json, save_json

COLORS = {1: (255, 140, 0), 2: (0, 160, 0), 3: (0, 90, 255)}


def cluster(all_boxes, iou_thr, center_frac):
    B = np.asarray(all_boxes, float)
    ctr = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    iou = iou_matrix(B, B)
    dist = np.linalg.norm(ctr[:, None] - ctr[None], axis=2)
    same = (iou >= iou_thr) | (dist < center_frac * np.minimum(side[:, None], side[None]))
    seen, groups = np.zeros(len(B), bool), []
    for i in range(len(B)):  # connected components
        if seen[i]:
            continue
        stack, g = [i], []
        seen[i] = True
        while stack:
            j = stack.pop()
            g.append(j)
            for k in np.where(same[j] & ~seen)[0]:
                seen[k] = True
                stack.append(int(k))
        groups.append(g)
    return groups


def main(args):
    img = load_image(args.image)
    runs = [load_json(p) for p in args.inputs]
    names = [p.split("/")[-1].replace(".json", "") for p in args.inputs]
    all_boxes, src = [], []
    for r_i, r in enumerate(runs):
        all_boxes += r["boxes"]
        src += [r_i] * len(r["boxes"])
    groups = cluster(all_boxes, args.iou, args.center_frac)

    clusters = []
    for g in groups:
        b = np.mean([all_boxes[j] for j in g], 0).tolist()  # average box
        clusters.append(dict(box=b, votes=len({src[j] for j in g}),
                             sources=sorted({names[src[j]] for j in g})))
    final = [c for c in clusters if c["votes"] >= args.min_votes]

    by_votes = {v: sum(c["votes"] >= v for c in clusters) for v in range(1, len(runs) + 1)}
    pair = {}
    for a, b in itertools.combinations(range(len(runs)), 2):
        both = sum(names[a] in c["sources"] and names[b] in c["sources"] for c in clusters)
        na, nb = len(runs[a]["boxes"]), len(runs[b]["boxes"])
        pair[f"{names[a]} & {names[b]}"] = dict(both=both, only_a=na - both, only_b=nb - both,
                                                 agreement=round(2 * both / max(na + nb, 1), 3))

    tag = f"m4_ensemble_v{args.min_votes}"
    draw_boxes(img, [c["box"] for c in final], f"{args.out_dir}/{tag}.png",
               colors=[COLORS.get(min(c["votes"], 3)) for c in final],
               title=f"ensemble (votes>={args.min_votes}): {len(final)} baseballs")
    save_json(dict(config=vars(args), inputs={n: r["count"] for n, r in zip(names, runs)},
                   count=len(final), count_by_min_votes=by_votes, pairwise=pair,
                   boxes=[c["box"] for c in final], clusters=clusters, source="ensemble"),
              f"{args.out_dir}/{tag}.json")
    print("per method:", {n: r["count"] for n, r in zip(names, runs)})
    print("count by min votes:", by_votes)
    for k, v in pair.items():
        print(k, v)
    print(f"[{tag}] final {len(final)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--min_votes", type=int, default=2)
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--center_frac", type=float, default=0.6)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
