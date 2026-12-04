"""Same multiple-choice verifier as v1_score.py (mllm_mc), but through an OpenAI-compatible
endpoint (e.g. a vLLM server). The option probabilities are read from the logprobs of the
first generated token, with thinking switched off.

  python v1_score_api.py --base_url http://127.0.0.1:18038/v1 --model qwen3.8-27b \
      --pool outputs/pool.json --ctx 1.6 --tag q38_mc_c1.6
"""
import argparse
import base64
import io
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import load_image, load_json, save_json
from v1_score import CLASSES, MC_Q, crop


def ask(a, im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    body = dict(model=a.model, max_tokens=1, temperature=0, logprobs=True, top_logprobs=20,
                chat_template_kwargs=dict(enable_thinking=False),
                messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)),
                                                     dict(type="text", text=MC_Q)])])
    req = urllib.request.Request(a.base_url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer x"})
    for k in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                top = json.load(r)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
            p = np.zeros(6)
            for t in top:
                s = t["token"].strip()
                if len(s) == 1 and s in "ABCDEF":
                    p["ABCDEF".index(s)] += math.exp(t["logprob"])
            return (p / p.sum()).tolist() if p.sum() > 0 else [0.0] * 5 + [1.0]
        except Exception as e:          # noqa: BLE001 -- shared server: wait and retry
            err = e
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"request failed: {err}")


def main(a):
    import os
    os.makedirs(f"{a.out_dir}/scores", exist_ok=True)
    img = load_image(a.image)
    J = load_json(a.pool)
    boxes = J["boxes"] if "boxes" in J else J["objects"]["boxes"]
    if a.limit:
        boxes = boxes[:a.limit]
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        probs = list(ex.map(lambda b: ask(a, crop(img, b, a.ctx, a.size)), boxes))
    score = [p[0] for p in probs]
    save_json(dict(config=vars(a), n=len(boxes), seconds=round(time.time() - t0, 1), score=score,
                   probs=probs, classes=CLASSES, boxes=boxes), f"{a.out_dir}/scores/{a.tag}.json")
    s = np.asarray(score)
    print(f"[{a.tag}] n={len(s)}  >=0.5: {(s >= 0.5).sum()}  >=0.9: {(s >= 0.9).sum()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--base_url", default="http://127.0.0.1:18038/v1")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctx", type=float, default=1.6)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
