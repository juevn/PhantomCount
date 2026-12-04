"""Baseline: ask an MLLM directly how many baseballs there are.

Two prompts (direct / step-by-step) x N samples. Greedy run + sampled runs
show how unstable a direct answer is.
"""
import argparse
import base64
import io
import os
import time

from common import load_image, parse_count, save_json, set_seed

PROMPTS = {
    "direct": "How many baseballs are in this image? Answer with only a number.",
    "cot": ("Count all the baseballs in this image. A baseball is a white ball with red "
            "stitching. Do not count tennis balls, basketballs, soccer balls or other balls. "
            "Go region by region (top-left, top-right, bottom-left, bottom-right), give a "
            "count for each region, then add them up. End with 'Answer: N'."),
}


def run_qwen(args, img):
    from mllm import MLLM   # any chat MLLM: Qwen2.5-VL, Qwen3-VL, Qwen3.6, Molmo2, ...
    m = MLLM(args.model)
    rows = []
    for name, prompt in PROMPTS.items():
        for k in range(args.samples):
            temp = 0.0 if k == 0 else args.temperature
            t0 = time.time()
            text = m.chat(img, prompt, max_new_tokens=1024, temperature=temp)
            rows.append(dict(model=args.model, prompt=name, sample=k, temperature=temp,
                             count=parse_count(text), seconds=round(time.time() - t0, 2),
                             raw=text))
            print(name, k, rows[-1]["count"])
    return rows


def run_openai(args, img):
    """Optional: GPT-4o etc. Needs OPENAI_API_KEY and `pip install openai`."""
    from openai import OpenAI
    client = OpenAI()
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    rows = []
    for name, prompt in PROMPTS.items():
        for k in range(args.samples):
            temp = 0.0 if k == 0 else args.temperature
            r = client.chat.completions.create(
                model=args.openai_model, temperature=temp,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": url, "detail": "high"}}]}])
            text = r.choices[0].message.content
            rows.append(dict(model=args.openai_model, prompt=name, sample=k,
                             temperature=temp, count=parse_count(text), raw=text))
            print(name, k, rows[-1]["count"])
    return rows


def run_api(args, img):
    """Any OpenAI-compatible server (e.g. vLLM): --base_url http://127.0.0.1:18038/v1 --model qwen3.8-27b.
    The direct prompt is also asked with the model's thinking mode on."""
    import json
    import urllib.request
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    rows = []
    variants = [(k, v, False) for k, v in PROMPTS.items()]
    if args.thinking:
        variants.append(("direct+thinking", PROMPTS["direct"], True))
    for name, prompt, think in variants:
        for k in range(args.samples):
            temp = 0.0 if k == 0 else args.temperature
            body = dict(model=args.model, temperature=temp, max_tokens=8192 if think else 1024, seed=args.seed + k,
                        chat_template_kwargs=dict(enable_thinking=think),
                        messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url=url)),
                                                             dict(type="text", text=prompt)])])
            req = urllib.request.Request(args.base_url + "/chat/completions", json.dumps(body).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer x"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=1200) as r:
                text = json.load(r)["choices"][0]["message"]["content"] or ""
            rows.append(dict(model=args.model, prompt=name, sample=k, temperature=temp, count=parse_count(text),
                             seconds=round(time.time() - t0, 2), raw=text))
            print(name, k, rows[-1]["count"])
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--attn", default=None)
    ap.add_argument("--samples", type=int, default=5, help="1 greedy + (N-1) sampled")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--openai_model", default=None, help="e.g. gpt-4o (optional)")
    ap.add_argument("--thinking", action="store_true", help="--base_url only: also ask with thinking on")
    ap.add_argument("--base_url", default=None, help="OpenAI-compatible server; --model is then its model name")
    ap.add_argument("--out", default="outputs/m1_direct.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)

    img = load_image(args.image)
    rows = run_api(args, img) if args.base_url else run_qwen(args, img)
    if args.openai_model and os.environ.get("OPENAI_API_KEY"):
        rows += run_openai(args, img)
    save_json(dict(config=vars(args), results=rows), args.out)
    print("saved", args.out)
