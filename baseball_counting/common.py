"""Shared helpers: image I/O, tiling, box merging, parsing, drawing."""
import json
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------- basics
def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_image(path):
    return Image.open(path).convert("RGB")


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------- tiling
def make_tiles(W, H, tile, overlap):
    """Overlapping tiles (x0, y0, x1, y1) that cover the whole image.

    The last row/column is aligned to the image border so nothing is missed.
    """
    assert tile > overlap >= 0
    stride = tile - overlap

    def starts(L):
        if L <= tile:
            return [0]
        s = list(range(0, L - tile + 1, stride))
        if s[-1] + tile < L:
            s.append(L - tile)
        return s

    return [(x, y, min(x + tile, W), min(y + tile, H))
            for y in starts(H) for x in starts(W)]


def tile_core(t, W, H, overlap):
    """Region of a tile that 'owns' detections (inner sides shrunk by overlap/2).

    A detection is kept only if its center falls in the owning tile's core,
    which removes most duplicates coming from the overlap.
    """
    x0, y0, x1, y1 = t
    h = overlap / 2
    return (x0 + (h if x0 > 0 else 0), y0 + (h if y0 > 0 else 0),
            x1 - (h if x1 < W else 0), y1 - (h if y1 < H else 0))


def center_in(box, region):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx < region[2] and region[1] <= cy < region[3]


def crop_upscale(img, t, scale):
    """Crop tile t and upscale it (the 'zoom-in' step)."""
    c = img.crop(t)
    if scale != 1:
        c = c.resize((round(c.width * scale), round(c.height * scale)), Image.LANCZOS)
    return c


def box_to_global(box, t, scale):
    """Map a box from upscaled-tile coords back to original image coords."""
    x0, y0 = t[0], t[1]
    return [box[0] / scale + x0, box[1] / scale + y0,
            box[2] / scale + x0, box[3] / scale + y0]


def clip_box(b, W, H):
    return [max(0.0, min(b[0], W)), max(0.0, min(b[1], H)),
            max(0.0, min(b[2], W)), max(0.0, min(b[3], H))]


def valid_box(b, min_side=2.0, max_side=None):
    w, h = b[2] - b[0], b[3] - b[1]
    if w < min_side or h < min_side:
        return False
    if max_side is not None and max(w, h) > max_side:
        return False
    return True


# ---------------------------------------------------------------- merging
def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def merge_duplicates(boxes, scores=None, iou_thr=0.4, center_frac=0.5):
    """Greedy NMS that also merges boxes whose centers are very close.

    Two boxes are duplicates if IoU >= iou_thr OR the distance between their
    centers is < center_frac * (smaller box side). Small balls often give
    slightly shifted boxes with low IoU, so the center rule matters.
    Returns indices of kept boxes (highest score first).
    """
    if len(boxes) == 0:
        return []
    B = np.asarray(boxes, dtype=float)
    S = np.ones(len(B)) if scores is None else np.asarray(scores, dtype=float)
    order = np.argsort(-S)
    ctr = np.stack([(B[:, 0] + B[:, 2]) / 2, (B[:, 1] + B[:, 3]) / 2], 1)
    side = np.minimum(B[:, 2] - B[:, 0], B[:, 3] - B[:, 1])
    keep, removed = [], np.zeros(len(B), bool)
    for i in order:
        if removed[i]:
            continue
        keep.append(int(i))
        rest = np.where(~removed)[0]
        iou = iou_matrix(B[i:i + 1], B[rest])[0]
        dist = np.linalg.norm(ctr[rest] - ctr[i], axis=1)
        dup = (iou >= iou_thr) | (dist < center_frac * np.minimum(side[rest], side[i]))
        removed[rest[dup]] = True
    return keep


# ---------------------------------------------------------------- parsing
_BBOX_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')
_ANY4_RE = re.compile(
    r'\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]')


def parse_bboxes(text):
    """Parse Qwen2.5-VL grounding output -> list of [x1, y1, x2, y2]."""
    m = _BBOX_RE.findall(text) or _ANY4_RE.findall(text)
    out = []
    for g in m:
        x1, y1, x2, y2 = map(float, g)
        if x2 > x1 and y2 > y1:
            out.append([x1, y1, x2, y2])
    return out


def parse_count(text):
    """Take the number after 'Answer:' if present, else the last integer."""
    m = re.search(r"[Aa]nswer\s*[:：]\s*\**\s*(\d+)", text)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", text)
    return int(nums[-1]) if nums else None


_POINT_RE = re.compile(r'x\d*\s*=\s*"([\d.]+)"\s+y\d*\s*=\s*"([\d.]+)"')


def parse_molmo_points(text, W, H):
    """Molmo outputs points in percent (0-100) of image width/height."""
    return [(float(x) / 100 * W, float(y) / 100 * H) for x, y in _POINT_RE.findall(text)]


# ---------------------------------------------------------------- drawing
def _font(size):
    for name in ("DejaVuSans-Bold.ttf", "Arial Bold.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_boxes(img, boxes, out_path, colors=None, scale=2, numbers=True, title=None):
    """Annotated image: every kept box with its index. Upscaled for readability."""
    im = img.resize((img.width * scale, img.height * scale), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    f = _font(max(10, 5 * scale))
    for i, b in enumerate(boxes):
        c = colors[i] if colors else (255, 0, 0)
        bb = [v * scale for v in b]
        d.rectangle(bb, outline=c, width=max(1, scale))
        if numbers:
            d.text((bb[0], bb[1] - 6 * scale), str(i + 1), fill=c, font=f,
                   stroke_width=1, stroke_fill=(255, 255, 255))
    if title:
        tf = _font(14 * scale)
        d.rectangle([0, 0, im.width, 20 * scale], fill=(0, 0, 0))
        d.text((6, 2), title, fill=(255, 255, 255), font=tf)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)


def crop_box(img, b, pad=0.3, size=224):
    """Square crop around a box with context padding (input to the verifier)."""
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    s = max(b[2] - b[0], b[3] - b[1]) * (1 + 2 * pad)
    s = max(s, 8)
    c = img.crop((cx - s / 2, cy - s / 2, cx + s / 2, cy + s / 2))
    return c.resize((size, size), Image.LANCZOS)


def contact_sheet(img, boxes, labels, out_path, cell=72, cols=20):
    """Grid of crops for quick visual inspection of detections."""
    if not boxes:
        return
    rows = (len(boxes) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 14)), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    f = _font(10)
    for i, (b, lab) in enumerate(zip(boxes, labels)):
        r, c = divmod(i, cols)
        sheet.paste(crop_box(img, b, pad=0.3, size=cell), (c * cell, r * (cell + 14)))
        d.text((c * cell + 2, r * (cell + 14) + cell), f"{i + 1}:{lab}", fill=(0, 0, 0), font=f)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
