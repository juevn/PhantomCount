"""Tiled zoom-in detection with interchangeable backends (candidate generators).

Every backend sees the same upscaled overlapping tiles and returns boxes that are
mapped back to the original image, filtered by the tile-core ownership rule and
merged. No verification here: the output is a candidate set with scores.

Backends
  gdino    : any HF zero-shot detector (Grounding DINO, MM-Grounding-DINO, LLMDet)
  owlv2    : OWLv2 text-conditioned detection
  rexomni  : Rex-Omni (detection MLLM, next-point prediction)      [task=detection|pointing]
  rexomni_vp : Rex-Omni visual prompting with grafted exemplars (no text prompt)
  qwen     : Qwen2.5-VL / Qwen3-VL grounding (bbox JSON)
  molmo2   : Molmo2 pointing
"""
import argparse
import os
import re
import time

import torch

from common import (box_to_global, center_in, clip_box, crop_upscale, draw_boxes, load_image,
                    make_tiles, merge_duplicates, parse_bboxes, save_json, set_seed, tile_core,
                    valid_box)

MODEL_DIR = os.environ.get("VL_MODEL_DIR", "/mnt/sde/jekim/vl_models")


def resolve(name):
    """Use a local copy under $VL_MODEL_DIR if it exists, else the HF hub id."""
    local = os.path.join(MODEL_DIR, name.split("/")[-1])
    return local if os.path.isdir(local) else name


# ------------------------------------------------------------------ backends
class GDino:
    def __init__(self, model, args):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.p = AutoProcessor.from_pretrained(model)
        self.m = AutoModelForZeroShotObjectDetection.from_pretrained(model).cuda().eval()
        self.args = args

    @torch.no_grad()
    def __call__(self, img):
        a = self.args
        inp = self.p(images=img, text=a.text, return_tensors="pt").to("cuda")
        out = self.m(**inp)
        kw = dict(text_threshold=a.text_thr, target_sizes=[img.size[::-1]])
        try:
            r = self.p.post_process_grounded_object_detection(out, inp.input_ids,
                                                              threshold=a.box_thr, **kw)[0]
        except TypeError:
            r = self.p.post_process_grounded_object_detection(out, inp.input_ids,
                                                              box_threshold=a.box_thr, **kw)[0]
        return r["boxes"].cpu().tolist(), r["scores"].cpu().tolist(), None


class Owlv2:
    def __init__(self, model, args):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.p = Owlv2Processor.from_pretrained(model)
        self.m = Owlv2ForObjectDetection.from_pretrained(model).cuda().eval()
        self.args = args

    @torch.no_grad()
    def __call__(self, img):
        a = self.args
        texts = [[t.strip() for t in a.text.split(".") if t.strip()]]
        inp = self.p(text=texts, images=img, return_tensors="pt").to("cuda")
        out = self.m(**inp)
        # OWLv2 pads the image to a square: boxes are relative to the padded size
        s = max(img.size)
        r = self.p.post_process_grounded_object_detection(
            out, threshold=a.box_thr, target_sizes=torch.tensor([[s, s]]))[0]
        return r["boxes"].cpu().tolist(), r["scores"].cpu().tolist(), None


class RexOmni:
    def __init__(self, model, args):
        from rex_omni import RexOmniWrapper
        self.m = RexOmniWrapper(model_path=model, backend="transformers",
                                max_tokens=args.max_new_tokens, attn_implementation="sdpa")
        self.args = args

    def __call__(self, img):
        a = self.args
        cats = [t.strip() for t in a.text.split(".") if t.strip()]
        r = self.m.inference(images=img, task=a.task, categories=cats)[0]
        boxes = []
        for preds in r.get("extracted_predictions", {}).values():
            for p in preds:
                c = p["coords"]
                if p["type"] == "box":
                    boxes.append(list(map(float, c[:4])))
                elif p["type"] == "point":
                    rr = a.radius * a.scale
                    boxes.append([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr])
        return boxes, [1.0] * len(boxes), r.get("raw_output")


class RexOmniExemplar:
    """Rex-Omni visual prompting ("find all objects similar to these reference boxes").

    Exemplar grafting: the reference baseballs are verified detections taken from
    anywhere in the image. Their crops are pasted into a strip under every tile and
    given as the reference boxes, so every tile is searched with the same in-context
    examples -- no text prompt, no class name. Detections inside the strip are dropped.
    """

    def __init__(self, model, args):
        from rex_omni import RexOmniWrapper
        from common import load_image, load_json
        self.m = RexOmniWrapper(model_path=model, backend="transformers",
                                max_tokens=args.max_new_tokens, attn_implementation="sdpa")
        self.args = args
        d = load_json(args.seeds)
        import numpy as np
        sc = np.asarray(d.get("score") or d.get("scores") or [1.0] * len(d["boxes"]))
        boxes = d.get("all_boxes") or d["boxes"]
        order = np.argsort(-sc)[: args.n_exemplars]
        img = load_image(args.image)
        self.ex = []
        for i in order:
            b = boxes[i]
            p = 0.15 * max(b[2] - b[0], b[3] - b[1])
            self.ex.append(img.crop((b[0] - p, b[1] - p, b[2] + p, b[3] + p)))
        self.pad_frac = 0.15 / 1.3

    def __call__(self, img):
        from PIL import Image
        a = self.args
        S = a.scale
        crops = [c.resize((round(c.width * S), round(c.height * S)), Image.LANCZOS)
                 for c in self.ex]
        gap = 24
        sh = max(c.height for c in crops) + 2 * gap
        canvas = Image.new("RGB", (img.width, img.height + sh), (255, 255, 255))
        canvas.paste(img, (0, 0))
        x, refs = gap, []
        for c in crops:
            if x + c.width + gap > img.width:
                break
            y = img.height + gap
            canvas.paste(c, (x, y))
            px, py = self.pad_frac * c.width, self.pad_frac * c.height
            refs.append([x + px, y + py, x + c.width - px, y + c.height - py])
            x += c.width + gap
        r = self.m.inference(images=canvas, task="visual_prompting",
                             visual_prompt_boxes=refs)[0]
        boxes = []
        for preds in r.get("extracted_predictions", {}).values():
            for p in preds:
                c = p["coords"]
                if p["type"] == "box" and (c[1] + c[3]) / 2 < img.height:
                    boxes.append(list(map(float, c[:4])))
        return boxes, [1.0] * len(boxes), r.get("raw_output")


QWEN_PROMPT = (
    "Find every baseball in this image. A baseball is a white ball with red stitching. "
    "Do not include tennis balls, basketballs, soccer balls, golf balls or other balls. "
    "Output the bounding box of each baseball in JSON format like "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "baseball"}]. If there is none, output [].')


class Qwen:
    """Qwen2.5-VL (absolute pixel coords) or Qwen3-VL (coords normalised to 0-1000)."""

    def __init__(self, model, args):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.m = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map="auto").eval()
        self.p = AutoProcessor.from_pretrained(model)
        self.norm1000 = "2.5-VL" not in model and "2_5" not in model
        self.args = args

    @torch.no_grad()
    def __call__(self, img):
        conv = [{"role": "user", "content": [{"type": "image", "image": img},
                                              {"type": "text", "text": QWEN_PROMPT}]}]
        inp = self.p.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt",
                                         enable_thinking=False).to(self.m.device)
        out = self.m.generate(**inp, max_new_tokens=self.args.max_new_tokens, do_sample=False)
        text = self.p.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                   skip_special_tokens=True)[0]
        if self.norm1000:
            sx, sy = img.width / 1000.0, img.height / 1000.0
        else:
            _, gh, gw = inp["image_grid_thw"][0].tolist()
            sx, sy = img.width / (gw * 14), img.height / (gh * 14)
        boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in parse_bboxes(text)]
        return boxes, [1.0] * len(boxes), text


_PT = re.compile(r"([\d.]+)\s+([\d.]+)")


class Molmo2:
    def __init__(self, model, args):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        # native Molmo2 classes (transformers >= 5); the repo's remote code is not needed
        self.p = AutoProcessor.from_pretrained(model)
        self.m = AutoModelForImageTextToText.from_pretrained(
            model, dtype=torch.bfloat16, device_map="auto").eval()
        self.args = args

    @torch.no_grad()
    def __call__(self, img):
        a = self.args
        conv = [{"role": "user", "content": [{"type": "image", "image": img},
                                              {"type": "text", "text": a.molmo_prompt}]}]
        inp = self.p.apply_chat_template(conv, tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt").to(self.m.device)
        out = self.m.generate(**inp, max_new_tokens=a.max_new_tokens, do_sample=False)
        text = self.p.batch_decode(out[:, inp["input_ids"].shape[1]:],
                                   skip_special_tokens=True)[0]
        pts = parse_molmo2_points(text, img.width, img.height)
        rr = a.radius * a.scale
        boxes = [[x - rr, y - rr, x + rr, y + rr] for x, y in pts]
        return boxes, [1.0] * len(boxes), text


_COORD = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
_FRAME = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
_POINT = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")


def parse_molmo2_points(text, W, H):
    """Molmo2 output: <points coords="1 1 x y 2 x y ...">, x/y scaled by 1000
    (regexes from the Molmo2 model card)."""
    pts = []
    for coord in _COORD.finditer(text):
        for grp in _FRAME.finditer(coord.group(1)):
            for p in _POINT.finditer(grp.group(2)):
                x, y = float(p.group(2)) / 1000 * W, float(p.group(3)) / 1000 * H
                if 0 <= x <= W and 0 <= y <= H:
                    pts.append((x, y))
    return pts


BACKENDS = dict(gdino=GDino, owlv2=Owlv2, rexomni=RexOmni, rexomni_vp=RexOmniExemplar,
                qwen=Qwen, molmo2=Molmo2)


# ------------------------------------------------------------------ main
def main(args):
    set_seed(args.seed)
    orig = load_image(args.image)
    # metamorphic test-time augmentation: run on a mirrored copy, map the boxes back
    from PIL import Image
    img = {"none": orig, "h": orig.transpose(Image.FLIP_LEFT_RIGHT),
           "v": orig.transpose(Image.FLIP_TOP_BOTTOM)}[args.flip]
    W, H = img.size
    det = BACKENDS[args.backend](resolve(args.model), args)
    t0 = time.time()
    cands, scores, raws = [], [], []
    for t in make_tiles(W, H, args.tile, args.overlap):
        sub = crop_upscale(img, t, args.scale)
        boxes, sc, raw = det(sub)
        core = tile_core(t, W, H, args.overlap)
        k = 0
        for b, s in zip(boxes, sc):
            g = clip_box(box_to_global(b, t, args.scale), W, H)
            if center_in(g, core) and valid_box(g, args.min_side, args.max_side):
                cands.append(g)
                scores.append(float(s))
                k += 1
        raws.append(dict(tile=list(t), n=len(boxes), kept=k, raw=raw))
        print(f"tile {t}: {len(boxes)} det, kept {k}", flush=True)
    keep = merge_duplicates(cands, scores, args.iou, args.center_frac)
    boxes = [cands[i] for i in keep]
    scores = [scores[i] for i in keep]
    if args.flip == "h":
        boxes = [[W - b[2], b[1], W - b[0], b[3]] for b in boxes]
    elif args.flip == "v":
        boxes = [[b[0], H - b[3], b[2], H - b[1]] for b in boxes]
    img = orig
    tag = args.tag
    draw_boxes(img, boxes, f"{args.out_dir}/{tag}.png", scale=3, numbers=False,
               title=f"{tag}: {len(boxes)} candidates")
    save_json(dict(config=vars(args), count=len(boxes), n_raw=len(cands),
                   seconds=round(time.time() - t0, 1), boxes=boxes, scores=scores,
                   source=tag, tiles=raws), f"{args.out_dir}/{tag}.json")
    print(f"[{tag}] raw {len(cands)} -> merged {len(boxes)}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--backend", choices=list(BACKENDS), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="output name, e.g. x1_rexomni")
    ap.add_argument("--text", default="baseball.")
    ap.add_argument("--task", default="detection", help="rexomni: detection | pointing")
    ap.add_argument("--seeds", default=None, help="rexomni_vp: json with boxes (+score)")
    ap.add_argument("--n_exemplars", type=int, default=6)
    ap.add_argument("--molmo_prompt", default="Point to all the baseballs.")
    ap.add_argument("--flip", choices=["none", "h", "v"], default="none")
    ap.add_argument("--tile", type=int, default=160)
    ap.add_argument("--overlap", type=int, default=48)
    ap.add_argument("--scale", type=float, default=5.0)
    ap.add_argument("--box_thr", type=float, default=0.15)
    ap.add_argument("--text_thr", type=float, default=0.15)
    ap.add_argument("--radius", type=float, default=6, help="point -> box half size (orig px)")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--min_side", type=float, default=4)
    ap.add_argument("--max_side", type=float, default=32)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
