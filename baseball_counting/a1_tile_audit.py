"""Consistency audit without ground truth: divide-and-count vs. detection.

MLLMs are bad at counting hundreds of objects but fairly reliable for small
numbers. So we cut the image into small non-overlapping tiles, zoom in, and ask
the MLLM to count the baseballs in each tile. The per-tile answers are compared
with the number of final detections whose centre falls in that tile.

Outputs: per-tile table, Pearson r, mean abs. difference, and the sum of the
tile answers (= a "divide-and-count" estimate; the prompt asks to count a ball cut by
a tile border only if at least half of it is visible).
"""
import argparse
import re
import time

import numpy as np

from common import crop_upscale, load_image, load_json, save_json

PROMPT = ("This is a zoomed-in part of a cartoon illustration. Count the baseballs "
          "(white or cream balls with red stitching lines). Do not count tennis balls, "
          "basketballs, soccer balls, marbles or other balls. Count a baseball only if at "
          "least half of it is visible in this image. Answer with a single number.")


def main(a):
    from mllm import MLLM
    img = load_image(a.image)
    W, H = img.size
    # a true partition of the image (border tiles are clipped), so no ball is asked twice
    tiles = [(x, y, min(x + a.tile, W), min(y + a.tile, H))
             for y in range(0, H, a.tile) for x in range(0, W, a.tile)]
    m = MLLM(a.model)
    t0 = time.time()
    dets = {p: np.asarray(load_json(p)["boxes"], float).reshape(-1, 4) for p in a.dets}
    rows = []
    for t in tiles:
        text = m.chat(crop_upscale(img, t, a.scale), PROMPT, max_new_tokens=16)
        n = re.findall(r"\d+", text)
        row = dict(tile=list(t), mllm=int(n[0]) if n else None, raw=text)
        for p, B in dets.items():
            cx, cy = (B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2
            row[p] = int(((cx >= t[0]) & (cx < t[2]) & (cy >= t[1]) & (cy < t[3])).sum())
        rows.append(row)
        print(row["tile"], row["mllm"], [row[p] for p in dets], flush=True)
    y = np.array([r["mllm"] if r["mllm"] is not None else 0 for r in rows], float)
    stats = {}
    for p in dets:
        x = np.array([r[p] for r in rows], float)
        r_ = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
        stats[p] = dict(pearson=None if r_ is None else round(r_, 3),
                        mean_abs_diff=round(float(np.abs(x - y).mean()), 2),
                        sum_det_in_tiles=int(x.sum()))
    out = dict(config=vars(a), seconds=round(time.time() - t0, 1), n_tiles=len(tiles),
               sum_mllm=int(y.sum()), stats=stats, tiles=rows)
    save_json(out, f"{a.out_dir}/{a.tag}.json")
    print(f"[{a.tag}] sum of tile answers = {int(y.sum())}", stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--dets", nargs="+", required=True, help="result jsons to compare")
    ap.add_argument("--tag", default="a1_tile_audit")
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--scale", type=float, default=6.0)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
