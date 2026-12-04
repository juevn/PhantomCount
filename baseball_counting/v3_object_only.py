"""Object-only appearance sensor: does THIS ball show stitching, with its surroundings hidden?

The crop verifier (v1_score.py) sees the neighbours of a candidate, so its answer mixes what
the ball looks like with where it lies (white marbles next to red balls get "stitching").
Here everything outside the ball is replaced by a flat grey before the model is asked, and
the question is about the stitching, not about the identity:

    --view masked   crop x`ctx`, pixels outside a disc of `mask_r` ball radii set to grey
    --view plain    the same crop, nothing hidden (control)
    --question stitch | mc   (mc = the multiple-choice identity question of v1_score.py)

Several (image, pool) jobs can be scored with one model load:  --jobs image:pool:tag ...
Output per job: <out_dir>/scores/<tag>.json with `score` = P(first option).

With --base_url the same views and question go to an OpenAI-compatible server instead of the
local model (used only for the robustness check with Qwen3.8-27B; not part of the estimator).
"""
import argparse
import base64
import io
import json
import math
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from common import load_image, load_json, save_json
from v1_score import MC_Q

STITCH_Q = ("This is a zoomed-in crop of one ball from a cartoon illustration; everything around "
            "the ball may be hidden by grey. Look only at the surface of the ball. Which is it?\n"
            "A. a white or cream ball with red stitching lines (thin red curved seams) on it\n"
            "B. a plain white or cream ball, no red lines on its surface\n"
            "C. a ball of another colour\n"
            "D. not a ball\n"
            "Answer with the letter only.")


def view(img, b, ctx, size, mask_r, grey=(128, 128, 128), feather=0.04):
    """Square crop (side = ctx * box side) resized to `size`; mask_r > 0 hides everything
    farther than mask_r ball radii from the box centre."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    side = max(b[2] - b[0], b[3] - b[1])
    s = max(side * ctx, 8)
    c = img.crop((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2)).resize((size, size), Image.BICUBIC)
    if mask_r <= 0:
        return c
    r = mask_r * (side / 2) * size / s                      # disc radius in output pixels
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).ellipse((size / 2 - r, size / 2 - r, size / 2 + r, size / 2 + r), fill=255)
    m = m.filter(ImageFilter.GaussianBlur(feather * size)) if feather > 0 else m
    return Image.composite(c, Image.new("RGB", (size, size), grey), m)


def ask_api(a, im, q, opts):
    """Option probabilities from the logprobs of the first generated token (thinking off)."""
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = dict(model=a.model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20,
                chat_template_kwargs=dict(enable_thinking=False),
                messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)),
                                                     dict(type="text", text=q)])])
    req = urllib.request.Request(a.base_url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer x"})
    for k in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                top = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            p = np.zeros(len(opts))
            for t in top:
                s = t["token"].strip()
                if len(s) == 1 and s in opts:
                    p[opts.index(s)] += math.exp(t["logprob"])
            return (p / p.sum()).tolist() if p.sum() > 0 else [0.0] * (len(opts) - 1) + [1.0]
        except Exception as e:          # noqa: BLE001 -- shared server: wait and retry
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"request failed: {err}")


def main(a):
    q, opts = (STITCH_Q, "ABCD") if a.question == "stitch" else (MC_Q, "ABCDEF")
    if not a.base_url:
        from mllm import MLLM
        m = MLLM(a.model)
    for job in a.jobs:
        parts = job.split(":")
        image, pool, tag = parts[:3]
        out_dir = parts[3] if len(parts) > 3 else a.out_dir
        out_path = f"{out_dir}/scores/{tag}.json"
        if a.skip_existing and os.path.exists(out_path):
            continue
        img = load_image(image)
        boxes = load_json(pool)["boxes"]
        t0 = time.time()
        views = [[view(img, b, a.ctx, a.size, a.mask_r if a.view == "masked" else 0)] for b in boxes]
        if a.save_views and len(views):
            k = min(len(views), 60)
            sheet = Image.new("RGB", (10 * 96, ((k + 9) // 10) * 96))
            for i in range(k):
                sheet.paste(views[i * len(views) // k][0].resize((96, 96)), ((i % 10) * 96, (i // 10) * 96))
            sheet.save(f"{out_dir}/scores/{tag}_views.jpg")
        if a.base_url:
            with ThreadPoolExecutor(a.workers) as ex:
                p = list(ex.map(lambda v: ask_api(a, v[0], q, opts), views))
        else:
            p = m.option_probs(views, q, [[c] for c in opts], a.batch) if len(views) else []
        os.makedirs(f"{out_dir}/scores", exist_ok=True)
        save_json(dict(config=dict(vars(a), image=image, pool=pool, tag=tag), n=len(boxes),
                       seconds=round(time.time() - t0, 1), boxes=boxes, score=[x[0] for x in p], probs=p),
                  out_path)
        s = np.asarray([x[0] for x in p])
        print(f"[{tag}] n={len(s)}  >=0.5: {(s >= 0.5).sum()}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True, help="image:pool:tag")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--view", choices=["masked", "plain"], default="masked")
    ap.add_argument("--question", choices=["stitch", "mc"], default="stitch")
    ap.add_argument("--ctx", type=float, default=1.3, help="crop side / box side")
    ap.add_argument("--mask_r", type=float, default=1.05, help="visible disc radius / ball radius")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--base_url", default="", help="OpenAI-compatible server; empty = local model")
    ap.add_argument("--workers", type=int, default=4, help="concurrent requests with --base_url")
    ap.add_argument("--save_views", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--out_dir", default="outputs/phantom")
    main(ap.parse_args())
