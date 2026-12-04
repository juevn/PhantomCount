"""Baseline: CountGD++ (CVPR 2026), a specialist open-world counting model.

Independent of the rest of the pipeline: no MLLM, no pool, no verifier.
The model is prompted with a text ("baseball") and, optionally, negative
texts for things that must NOT be counted ("tennis ball", "marble", ...).

  --tiles 0    whole image in one pass (the model resizes it to 800 px short side)
  --tiles 256  overlapping 256 px tiles, each upscaled x4 before the model sees
               it; detections are mapped back to image pixels and duplicates
               from the tile overlaps are merged (centers closer than --merge_dist).

Needs its own env (old transformers), run from the project directory:
  CUDA_VISIBLE_DEVICES=3 /mnt/sde/jekim/envs/countgd/bin/python b1_countgd.py \
      --image baseball_image.jpeg --out outputs/b1_countgd_tiled.json --tiles 256

Several images can be given at once (the model is loaded only once):
  --image a.png b.png --out a.json b.json
"""
import argparse
import sys
import time

import numpy as np
import torch

if torch.cuda.is_available():   # shared GPU: never take more than ~8.5 GB of 48 GB
    torch.cuda.set_per_process_memory_fraction(0.18)

from common import crop_upscale, load_image, make_tiles, save_json, set_seed


def load_model(args):
    """Code comes from the cloned HF repo, weights from a local folder."""
    sys.path.insert(0, args.repo)
    from countgdpp import CountGDPlusPlus, count
    model = CountGDPlusPlus.from_pretrained(args.weights).to(args.device).eval()
    return model, count


def detect(model, count, img, args):
    """One model pass. Returns boxes [x0, y0, x1, y1] in pixels of `img` and scores."""
    r = count(model, img, args.text, negative_texts=args.neg or None, conf_thresh=args.thr)
    b = np.asarray(r["boxes"], dtype=float).reshape(-1, 4)       # normalized cx, cy, w, h
    W, H = img.size
    xyxy = np.stack([(b[:, 0] - b[:, 2] / 2) * W, (b[:, 1] - b[:, 3] / 2) * H,
                     (b[:, 0] + b[:, 2] / 2) * W, (b[:, 1] + b[:, 3] / 2) * H], 1)
    return xyxy, np.asarray(r["scores"], dtype=float).reshape(-1)


def merge_close(boxes, scores, dist):
    """Greedy merge: keep the best-scored box, drop every box whose center is < dist away."""
    ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
    keep, removed = [], np.zeros(len(boxes), bool)
    for i in np.argsort(-scores):
        if removed[i]:
            continue
        keep.append(int(i))
        removed |= np.linalg.norm(ctr - ctr[i], axis=1) < dist
    return keep


def count_image(model, count, img, args):
    W, H = img.size
    if args.tiles <= 0:                                   # whole image, raw model output
        boxes, scores = detect(model, count, img, args)
        return boxes, scores, len(boxes), 1
    tiles = make_tiles(W, H, args.tiles, args.overlap)
    all_b, all_s = [], []
    for t in tiles:
        b, s = detect(model, count, crop_upscale(img, t, args.scale), args)
        all_b.append(b / args.scale + np.array([t[0], t[1], t[0], t[1]]))   # back to image pixels
        all_s.append(s)
    boxes, scores = np.concatenate(all_b), np.concatenate(all_s)
    keep = merge_close(boxes, scores, args.merge_dist)
    return boxes[keep], scores[keep], len(boxes), len(tiles)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", nargs="+", default=["baseball_image.jpeg"])
    ap.add_argument("--out", nargs="+", default=["outputs/b1_countgd.json"], help="one json per image")
    ap.add_argument("--text", default="baseball")
    ap.add_argument("--neg", default="", help='negative texts, comma separated, e.g. "tennis ball,basketball,marble"')
    ap.add_argument("--tiles", type=int, default=0, help="tile size in px; 0 = whole image in one pass")
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--scale", type=float, default=4.0, help="upscale factor of each tile")
    ap.add_argument("--merge_dist", type=float, default=5.0, help="px; about half a ball diameter")
    ap.add_argument("--thr", type=float, default=0.23, help="score threshold (0.23 = the model's default)")
    ap.add_argument("--repo", default="/mnt/sde/jekim/third_party/CountGDPlusPlus")
    ap.add_argument("--weights", default="/mnt/sde/jekim/vl_models/CountGDPlusPlus")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    assert len(args.image) == len(args.out), "give one --out per --image"
    args.neg = [s.strip() for s in args.neg.split(",") if s.strip()]
    set_seed(args.seed)

    model, count = load_model(args)
    for path, out in zip(args.image, args.out):
        img = load_image(path)
        t0 = time.time()
        boxes, scores, n_raw, n_pass = count_image(model, count, img, args)
        sec = round(time.time() - t0, 2)
        points = ((boxes[:, :2] + boxes[:, 2:]) / 2).round(1).tolist()
        cfg = dict(vars(args), image=path, out=out, model="nikigoli/CountGDPlusPlus")
        save_json(dict(config=cfg, count=len(boxes), n_before_merge=n_raw, n_passes=n_pass,
                       seconds=sec, points=points, boxes=boxes.round(1).tolist(),
                       scores=scores.round(3).tolist()), out)
        print(f"{path}  count={len(boxes)}  raw={n_raw}  passes={n_pass}  {sec}s  -> {out}", flush=True)
