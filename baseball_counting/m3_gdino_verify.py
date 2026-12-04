"""Open-vocabulary detector + MLLM verifier (tool-augmented pipeline).

1. Grounding DINO with text "baseball." on upscaled overlapping tiles,
   low threshold for high recall.
2. Map to global coords, keep by tile core, merge duplicates.
3. Qwen2.5-VL looks at each crop and gives P(yes it is a baseball).
4. Keep crops with P >= threshold.

All candidates and their scores are saved, so the threshold can be changed
later with --rescore without running the models again.
"""
import argparse
import time

import torch

from common import (box_to_global, center_in, clip_box, contact_sheet, crop_box, crop_upscale,
                    draw_boxes, load_image, load_json, make_tiles, merge_duplicates, save_json,
                    set_seed, tile_core, valid_box)

VERIFY_Q = "Is the object in the center of this image a baseball (a white ball with red stitching)?"


class GDino:
    def __init__(self, name="IDEA-Research/grounding-dino-base", device="cuda"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.device = device
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def detect(self, img, text, box_thr, text_thr):
        inputs = self.processor(images=img, text=text, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        kw = dict(text_threshold=text_thr, target_sizes=[img.size[::-1]])
        try:  # newer transformers
            r = self.processor.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=box_thr, **kw)[0]
        except TypeError:  # older transformers
            r = self.processor.post_process_grounded_object_detection(
                out, inputs.input_ids, box_threshold=box_thr, **kw)[0]
        return r["boxes"].cpu().tolist(), r["scores"].cpu().tolist()


def detect_tiles(args, img):
    W, H = img.size
    det = GDino(args.detector, args.device)
    cands, scores = [], []
    for t in make_tiles(W, H, args.tile, args.overlap):
        sub = crop_upscale(img, t, args.scale)
        boxes, sc = det.detect(sub, args.text, args.box_thr, args.text_thr)
        core = tile_core(t, W, H, args.overlap)
        k = 0
        for b, s in zip(boxes, sc):
            g = clip_box(box_to_global(b, t, args.scale), W, H)
            if center_in(g, core) and valid_box(g, args.min_side, args.max_side):
                cands.append(g)
                scores.append(float(s))
                k += 1
        print(f"tile {t}: {len(boxes)} det, kept {k}")
    del det
    torch.cuda.empty_cache()
    keep = merge_duplicates(cands, scores, args.iou, args.center_frac)
    return [cands[i] for i in keep], [scores[i] for i in keep], len(cands)


def finish(args, img, boxes, det_scores, p_yes, n_raw, seconds):
    final_idx = [i for i, p in enumerate(p_yes) if p >= args.verify_thr]
    final = [boxes[i] for i in final_idx]
    tag = "m3_gdino_only" if args.no_verify else "m3_gdino_verify"
    if args.rescore:
        tag += f"_thr{args.verify_thr}"
    draw_boxes(img, final, f"{args.out_dir}/{tag}.png", title=f"{tag}: {len(final)} baseballs")
    draw_boxes(img, boxes, f"{args.out_dir}/{tag}_candidates.png",
               colors=[(0, 160, 0) if p >= args.verify_thr else (255, 0, 0) for p in p_yes],
               title=f"candidates {len(boxes)} (green=kept, red=rejected)")
    order = sorted(range(len(boxes)), key=lambda i: -p_yes[i])
    contact_sheet(img, [boxes[i] for i in order], [f"{p_yes[i]:.2f}" for i in order],
                  f"{args.out_dir}/{tag}_crops.png")
    unsure = [i for i, p in enumerate(p_yes) if 0.3 <= p < 0.7]
    save_json(dict(config=vars(args), count=len(final), n_raw=n_raw, n_candidates=len(boxes),
                   n_unsure=len(unsure), seconds=seconds,
                   boxes=final, all_boxes=boxes, det_scores=det_scores, p_yes=p_yes,
                   source="gdino_verify"), f"{args.out_dir}/{tag}.json")
    print(f"[{tag}] raw {n_raw} -> candidates {len(boxes)} -> final {len(final)} "
          f"(unsure 0.3-0.7: {len(unsure)})")


def main(args):
    set_seed(args.seed)
    img = load_image(args.image)
    if args.rescore:  # reuse saved candidates/scores, only change threshold
        d = load_json(args.rescore)
        finish(args, img, d["all_boxes"], d["det_scores"], d["p_yes"], d["n_raw"], d["seconds"])
        return
    t0 = time.time()
    boxes, det_scores, n_raw = detect_tiles(args, img)
    if args.no_verify:
        p_yes = [1.0] * len(boxes)
    else:
        from qwen_vl import QwenVL
        m = QwenVL(args.verifier, attn=args.attn)
        p_yes = m.yes_prob([crop_box(img, b) for b in boxes], VERIFY_Q, args.batch)
    finish(args, img, boxes, det_scores, p_yes, n_raw, round(time.time() - t0, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--detector", default="IDEA-Research/grounding-dino-base")
    ap.add_argument("--verifier", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--attn", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--text", default="baseball.")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--box_thr", type=float, default=0.20)
    ap.add_argument("--text_thr", type=float, default=0.20)
    ap.add_argument("--min_side", type=float, default=3)
    ap.add_argument("--max_side", type=float, default=60)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--verify_thr", type=float, default=0.5)
    ap.add_argument("--no_verify", action="store_true", help="detector only (ablation)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rescore", default=None, help="path to a saved m3 json")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
