"""Score every pooled candidate with a verifier. One file of scores per verifier.

Scorers
  mllm_yes : P(yes) for "is the centre object a baseball?"          (binary)
  mllm_mc  : P(baseball) in a multiple-choice question that names the
             confusable classes (tennis ball, basketball, ...)       (multi-class)
  siglip   : SigLIP2 zero-shot softmax over the same classes; also saves the
             image embeddings (used later for self-training)

Each candidate is shown as a zoomed crop. With --two_view the MLLM gets a tight
crop and a wider context crop of the same candidate (object + surroundings).
"""
import argparse
import time

import numpy as np
import torch
from PIL import Image

from common import load_image, load_json, save_json

CLASSES = ["baseball", "tennis ball", "basketball", "soccer ball",
           "another kind of ball or marble", "not a ball"]
YES_Q = ("Is the object in the center of this image a baseball (a white ball with red "
         "stitching)? Answer with Yes or No.")
MC_Q = ("This is a zoomed-in crop from a cartoon illustration. What is the object at the "
        "exact center of the image?\n"
        "A. a baseball (white or cream ball with red stitching lines)\n"
        "B. a tennis ball (yellow-green)\n"
        "C. a basketball (orange with black lines)\n"
        "D. a soccer ball (black and white patches)\n"
        "E. another kind of ball, marble or bead\n"
        "F. not a ball (bucket, wood, machine part, background)\n"
        "Answer with the letter only.")


def crop(img, b, ctx, size):
    """Square crop centred on the box; side = ctx * box size; padded with edge colour."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(max(b[2] - b[0], b[3] - b[1]) * ctx, 8)
    c = img.crop((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2))
    return c.resize((size, size), Image.LANCZOS)


def run_mllm(args, img, boxes):
    from mllm import MLLM
    m = MLLM(args.model)
    views = [[crop(img, b, args.ctx, args.size)] +
             ([crop(img, b, args.ctx_wide, args.size)] if args.two_view else [])
             for b in boxes]
    extra = {}
    if args.scorer == "mllm_yes":
        q = YES_Q
        if args.two_view:
            q = "The two images show the same object: a close-up and a wider view. " + q
        p = m.option_probs(views, q, [["Yes", "yes"], ["No", "no"]], args.batch)
        score = [x[0] for x in p]
    else:
        q = MC_Q
        if args.two_view:
            q = ("The two images show the same object: a close-up and a wider view "
                 "(the object is at the center of both). ") + MC_Q
        p = m.option_probs(views, q, [[c] for c in "ABCDEF"], args.batch)
        score = [x[0] for x in p]
        extra["probs"] = p
        extra["classes"] = CLASSES
    return score, extra


def run_siglip(args, img, boxes):
    from transformers import AutoModel, AutoProcessor
    from mllm import resolve
    path = resolve(args.model)
    model = AutoModel.from_pretrained(path, dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(path)
    texts = [f"a cartoon drawing of a {c}" if c != "not a ball" else
             "a cartoon drawing of a bucket, wood or machine part" for c in CLASSES]
    with torch.no_grad():
        ti = proc(text=texts, padding="max_length", max_length=64, return_tensors="pt").to("cuda")
        te = model.get_text_features(**ti)
        te = getattr(te, "pooler_output", te).float()
        te = te / te.norm(dim=-1, keepdim=True)
        embs = []
        for i in range(0, len(boxes), args.batch):
            ims = [crop(img, b, args.ctx, args.size) for b in boxes[i:i + args.batch]]
            ii = proc(images=ims, return_tensors="pt").to("cuda")
            ii = {k: (v.half() if v.is_floating_point() else v) for k, v in ii.items()}
            e = model.get_image_features(**ii)
            e = getattr(e, "pooler_output", e).float()
            embs.append(e / e.norm(dim=-1, keepdim=True))
        E = torch.cat(embs)
        logits = E @ te.T * model.logit_scale.exp().float() + model.logit_bias.float()
        p = torch.softmax(logits, -1).cpu().numpy()
    np.save(f"{args.out_dir}/scores/{args.tag}_emb.npy", E.cpu().numpy().astype(np.float32))
    return p[:, 0].tolist(), dict(probs=p.tolist(), classes=CLASSES)


def main(args):
    import os
    os.makedirs(f"{args.out_dir}/scores", exist_ok=True)
    img = load_image(args.image)
    boxes = load_json(args.pool)["boxes"]
    t0 = time.time()
    score, extra = (run_siglip if args.scorer == "siglip" else run_mllm)(args, img, boxes)
    save_json(dict(config=vars(args), n=len(boxes), seconds=round(time.time() - t0, 1),
                   score=score, **extra), f"{args.out_dir}/scores/{args.tag}.json")
    s = np.asarray(score)
    print(f"[{args.tag}] n={len(s)}  >=0.5: {(s >= 0.5).sum()}  >=0.9: {(s >= 0.9).sum()}  "
          f"<=0.1: {(s <= 0.1).sum()}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--pool", default="outputs/pool.json")
    ap.add_argument("--scorer", choices=["mllm_yes", "mllm_mc", "siglip"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ctx", type=float, default=1.6, help="crop side / box side")
    ap.add_argument("--ctx_wide", type=float, default=4.0)
    ap.add_argument("--two_view", action="store_true")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
