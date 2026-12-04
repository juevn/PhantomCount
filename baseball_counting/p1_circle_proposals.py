"""Class-agnostic ball proposals with a classical circle detector (no learning).

Idea: every ball in the illustration is a dark-outlined disc. Detectors trained on
photos miss the dense piles, but a Hough transform does not care about domain:
it only needs the outline. We deliberately over-generate ("anything round"),
and leave "is it a baseball?" to the later verification stages.

Steps: upscale the image (zoom) -> Hough circles at several sensitivities ->
map back -> merge duplicates. Each proposal also gets two cheap colour cues
(whiteness of the disc, amount of red 'stitch' pixels) that are saved for analysis.
"""
import argparse
import time

import cv2
import numpy as np

from common import draw_boxes, load_image, merge_duplicates, save_json


def hough(gray, scale, rmin, rmax, param2, min_dist_frac):
    c = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT_ALT, dp=1.5,
                         minDist=max(2.0, rmin * scale * min_dist_frac),
                         param1=120, param2=param2,
                         minRadius=int(rmin * scale), maxRadius=int(rmax * scale))
    return np.zeros((0, 3)) if c is None else c[0] / scale


def colour_cues(rgb, hsv, x, y, r):
    """(whiteness, red fraction) inside the disc, in original-image pixels."""
    H, W = rgb.shape[:2]
    x0, x1 = int(max(0, x - r)), int(min(W, x + r + 1))
    y0, y1 = int(max(0, y - r)), int(min(H, y + r + 1))
    yy, xx = np.mgrid[y0:y1, x0:x1]
    m = (xx - x) ** 2 + (yy - y) ** 2 <= (0.85 * r) ** 2
    if m.sum() == 0:
        return 0.0, 0.0
    h, s, v = [hsv[y0:y1, x0:x1, i][m].astype(float) for i in range(3)]
    white = float(((s < 70) & (v > 150)).mean())
    red = float((((h < 12) | (h > 168)) & (s > 80) & (v > 90)).mean())
    return white, red


def main(args):
    img = load_image(args.image)
    rgb = np.asarray(img)
    t0 = time.time()
    S = args.scale
    big = cv2.resize(rgb, None, fx=S, fy=S, interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(big, cv2.COLOR_RGB2GRAY)
    gray = cv2.bilateralFilter(gray, 7, 40, 7)

    circles, scores = [], []
    # strict -> loose: circles found at a stricter setting get a higher score
    for p2 in args.param2:
        c = hough(gray, S, args.rmin, args.rmax, p2, args.min_dist_frac)
        circles += c.tolist()
        scores += [p2] * len(c)
        print(f"param2={p2}: {len(c)} circles")
    boxes = [[x - r, y - r, x + r, y + r] for x, y, r in circles]
    keep = merge_duplicates(boxes, scores, args.iou, args.center_frac)
    boxes = [boxes[i] for i in keep]
    scores = [scores[i] for i in keep]

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    cues = [colour_cues(rgb, hsv, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, (b[2] - b[0]) / 2)
            for b in boxes]
    tag = "p1_circles"
    draw_boxes(img, boxes, f"{args.out_dir}/{tag}.png", scale=3, numbers=False,
               title=f"{tag}: {len(boxes)} class-agnostic circle proposals")
    save_json(dict(config=vars(args), count=len(boxes), seconds=round(time.time() - t0, 1),
                   boxes=boxes, scores=scores, white=[c[0] for c in cues],
                   red=[c[1] for c in cues], source="hough_circles"),
              f"{args.out_dir}/{tag}.json")
    # light-coloured subset (a baseball is a light disc): used as an extra candidate source
    w = [i for i, c in enumerate(cues) if c[0] >= args.min_white]
    save_json(dict(config=vars(args), count=len(w), boxes=[boxes[i] for i in w],
                   scores=[scores[i] for i in w], source="hough_circles_light"),
              f"{args.out_dir}/{tag}_light.json")
    print(f"[{tag}] {len(boxes)} proposals ({len(w)} light-coloured) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="baseball_image.jpeg")
    ap.add_argument("--scale", type=float, default=4.0)
    ap.add_argument("--rmin", type=float, default=4.0, help="min radius, original px")
    ap.add_argument("--rmax", type=float, default=13.0, help="max radius, original px")
    ap.add_argument("--param2", type=float, nargs="+", default=[0.85, 0.7, 0.55, 0.4])
    ap.add_argument("--min_dist_frac", type=float, default=1.2)
    ap.add_argument("--iou", type=float, default=0.4)
    ap.add_argument("--center_frac", type=float, default=0.5)
    ap.add_argument("--min_white", type=float, default=0.35)
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args())
