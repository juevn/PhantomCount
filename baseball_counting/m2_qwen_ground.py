"""MLLM grounding: ask Qwen2.5-VL for a box around every baseball.

--mode full : one call on the whole image (MLLM grounding without zoom)
--mode tile : split into overlapping tiles, upscale each (zoom-in), ground,
              map boxes back, merge duplicates. Same idea as DeepEyes /
              ZoomEye-style "look closer", but with a fixed tiling rule.
--verify    : optional second pass, Qwen judges each crop (yes/no).
"""
import argparse
import time

from common import (box_to_global, center_in, clip_box, contact_sheet, crop_box, crop_upscale,
                    draw_boxes, load_image, make_tiles, merge_duplicates, parse_bboxes, save_json,
                    set_seed, tile_core, valid_box)

GROUND_PROMPT = (
    "Find every baseball in this image. A baseball is a white ball with red stitching. "
    "Do not include tennis balls, basketballs, soccer balls, golf balls or other balls. "
    "Output the bounding box of each baseball in JSON format like "
    '[{"bbox_2d": [x1, y1, x2, y2], "label": "baseball"}]. If there is none, output [].')
VERIFY_Q = "Is the object in the center of this image a baseball (a white ball with red stitching)?"


def ground(m, img, max_new_tokens):
    text, (ih, iw) = m.chat(img, GROUND_PROMPT, max_new_tokens=max_new_tokens,
                            max_pixels=img.width * img.height * 1.2)
    sx, sy = img.width / iw, img.height / ih  # resized-input coords -> this image's coords
    boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in parse_bboxes(text)]
    return boxes, text


def main(args):
    from qwen_vl import QwenVL
    set_seed(args.seed)
    img = load_image(args.image)
    W, H = img.size
    m = QwenVL(args.model, attn=args.attn)
    t0 = time.time()

    cands, raws = [], []
    if args.mode == "full":
        boxes, text = ground(m, img, args.max_new_tokens)
        cands = [clip_box(b, W, H) for b in boxes]
        raws.append(dict(tile=[0, 0, W, H], n=len(boxes), raw=text))
    else:
        tiles = make_tiles(W, H, args.tile, args.overlap)
        for t in tiles:
            sub = crop_upscale(img, t, args.scale)
            boxes, text = ground(m, sub, args.max_new_tokens)
            core = tile_core(t, W, H, args.overlap)
            kept = 0
            for b in boxes:
                g = clip_box(box_to_global(b, t, args.scale), W, H)
                if center_in(g, core):
                    cands.append(g)
                    kept += 1
            raws.append(dict(tile=list(t), n=len(boxes), kept=kept, raw=text))
            print(f"tile {t}: {len(boxes)} boxes, kept {kept}")

    cands = [b for b in cands if valid_box(b, args.min_side, args.max_side)]
    keep = merge_duplicates(cands, None, args.iou, args.center_frac)
    boxes = [cands[i] for i in keep]

    p_yes = None
    if args.verify and boxes:
        p_yes = m.yes_prob([crop_box(img, b) for b in boxes], VERIFY_Q, args.batch)
        final = [b for b, p in zip(boxes, p_yes) if p >= args.verify_thr]
    else:
        final = boxes

    tag = f"m2_qwen_{args.mode}" + ("_verify" if args.verify else "")
    draw_boxes(img, final, f"{args.out_dir}/{tag}.png",
               title=f"{tag}: {len(final)} baseballs")
    if p_yes is not None:
        contact_sheet(img, boxes, [f"{p:.2f}" for p in p_yes], f"{args.out_dir}/{tag}_crops.png")
    save_json(dict(config=vars(args), count=len(final), n_candidates=len(cands),
                   n_after_merge=len(boxes), seconds=round(time.time() - t0, 1),
                   boxes=final, all_boxes=boxes, p_yes=p_yes, source="qwen_ground",
                   tiles=raws), f"{args.out_dir}/{tag}.json")
    print(f"[{tag}] candidates {len(cands)} -> merged {len(boxes)} -> final {len(final)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--attn", default=None)
    ap.add_argument("--mode", choices=["full", "tile"], default="tile")
    ap.add_argument("--tile", type=int, default=256, help="tile size in original pixels")
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--scale", type=float, default=3.0, help="upscale factor per tile (zoom)")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--min_side", type=float, default=3)
    ap.add_argument("--max_side", type=float, default=60, help="drop boxes around whole piles")
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--verify_thr", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
