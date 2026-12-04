"""(Optional) Pointing-based counting with Molmo.

Molmo was trained on PixMo-Points, which includes counting by pointing, so it
answers "point to all X" with one point per object. We run it on upscaled tiles
and turn each point into a small fixed-size box so it can be merged and
ensembled like the other methods.

Note: Molmo uses trust_remote_code. Some newer transformers versions break it.
If it fails, make a separate env with an older transformers (see README).
"""
import argparse
import time

import torch

from common import (box_to_global, center_in, clip_box, draw_boxes, load_image, make_tiles,
                    merge_duplicates, parse_molmo_points, save_json, set_seed, tile_core,
                    crop_upscale)

PROMPT = "Point to every baseball (white ball with red stitching)."


def main(args):
    from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig
    set_seed(args.seed)
    img = load_image(args.image)
    W, H = img.size
    kw = dict(trust_remote_code=True, torch_dtype="auto", device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model, **kw)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw).eval()
    gcfg = GenerationConfig(max_new_tokens=args.max_new_tokens, stop_strings="<|endoftext|>")

    t0 = time.time()
    cands, raws = [], []
    tiles = make_tiles(W, H, args.tile, args.overlap) if args.mode == "tile" else [(0, 0, W, H)]
    scale = args.scale if args.mode == "tile" else 1.0
    r = args.radius
    for t in tiles:
        sub = crop_upscale(img, t, scale)
        inputs = processor.process(images=[sub], text=PROMPT)
        inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate_from_batch(inputs, gcfg, tokenizer=processor.tokenizer)
        text = processor.tokenizer.decode(out[0, inputs["input_ids"].size(1):],
                                          skip_special_tokens=True)
        pts = parse_molmo_points(text, sub.width, sub.height)
        core = tile_core(t, W, H, args.overlap) if args.mode == "tile" else (0, 0, W, H)
        k = 0
        for x, y in pts:
            g = clip_box(box_to_global([x, y, x, y], t, scale), W, H)
            g = [g[0] - r, g[1] - r, g[2] + r, g[3] + r]  # point -> small box
            if center_in(g, core):
                cands.append(g)
                k += 1
        raws.append(dict(tile=list(t), n=len(pts), kept=k, raw=text))
        print(f"tile {t}: {len(pts)} points, kept {k}")

    keep = merge_duplicates(cands, None, 0.3, 0.8)
    boxes = [cands[i] for i in keep]
    tag = f"m5_molmo_{args.mode}"
    draw_boxes(img, boxes, f"{args.out_dir}/{tag}.png", title=f"{tag}: {len(boxes)} baseballs")
    save_json(dict(config=vars(args), count=len(boxes), n_candidates=len(cands),
                   seconds=round(time.time() - t0, 1), boxes=boxes, source="molmo_points",
                   tiles=raws), f"{args.out_dir}/{tag}.json")
    print(f"[{tag}] points {len(cands)} -> merged {len(boxes)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--model", default="allenai/Molmo-7B-D-0924")
    ap.add_argument("--mode", choices=["full", "tile"], default="tile")
    ap.add_argument("--tile", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--radius", type=float, default=6, help="half size of box made from a point")
    ap.add_argument("--max_new_tokens", type=int, default=4096)
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=0)
    main(ap.parse_args())
