"""An MLLM context sensor that never sees the object it is asked about.

The object is covered by a neutral disc and the model is asked what kind of ball most
likely lies under it, judging from its neighbours. By construction the answer cannot depend
on the appearance of the object itself, which is exactly the property the context
instrument of h3_instrument.py requires (and which a crop verifier cannot have).
"""
import argparse
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from common import load_image, load_json, save_json

Q = ("This is a zoomed-in crop from a cartoon illustration in which many small balls lie in piles "
     "and containers, sorted by kind. One ball at the exact center has been covered with a gray disc. "
     "Judging only from the balls right around the disc, what is the hidden ball most likely to be?\n"
     "A. a baseball (white ball with red stitching)\n"
     "B. another kind of ball or marble\n"
     "Answer with the letter only.")


def view(img, b, ctx, size, cover):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    side = max(b[2] - b[0], b[3] - b[1], 6)
    s = side * ctx
    pad = int(np.ceil(s / 2)) + 1                      # replicate the border instead of black bars
    big = Image.fromarray(np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="edge"))
    c = big.crop((cx + pad - s / 2, cy + pad - s / 2, cx + pad + s / 2, cy + pad + s / 2)).resize(
        (size, size), Image.LANCZOS)
    r = cover * side / 2 * size / s
    d = ImageDraw.Draw(c)
    d.ellipse([size / 2 - r, size / 2 - r, size / 2 + r, size / 2 + r], fill=(128, 128, 128),
              outline=(0, 0, 0), width=2)
    return c


def main(a):
    from mllm import MLLM
    os.makedirs(f"{a.out_dir}/scores", exist_ok=True)
    img = load_image(a.image)
    J = load_json(a.pool)
    boxes = J["objects"]["boxes"] if "objects" in J else J["boxes"]
    views = [[view(img, b, a.ctx, a.size, a.cover)] for b in boxes]
    if a.preview:
        W = 8
        sheet = Image.new("RGB", (W * a.size, 2 * a.size))
        for k, v in enumerate(views[:2 * W]):
            sheet.paste(v[0], ((k % W) * a.size, (k // W) * a.size))
        sheet.save(a.preview)
    t0 = time.time()
    m = MLLM(a.model)
    p = m.option_probs(views, Q, [["A"], ["B"]], a.batch)
    score = [x[0] for x in p]
    save_json(dict(config=vars(a), n=len(boxes), seconds=round(time.time() - t0, 1), score=score,
                   boxes=boxes), f"{a.out_dir}/scores/{a.tag}.json")
    s = np.asarray(score)
    print(f"[{a.tag}] n={len(s)}  P(baseball pile)>=0.5: {(s >= 0.5).sum()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/h3_instrument.json")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--tag", default="ctx_q3vl")
    ap.add_argument("--ctx", type=float, default=6.0, help="crop side / object side")
    ap.add_argument("--cover", type=float, default=1.25, help="disc diameter / object side")
    ap.add_argument("--size", type=int, default=336)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--preview", default="")
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
