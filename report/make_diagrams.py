"""Fig. 2 (overview) and Fig. 3 (pipeline): diagrams built from real crops and the numbers of the run.

Design rules shared with the data figures of make_figures.py:
  - pale sky-blue panels with a thin border, text in ink / grey only; no other colour is decoration
  - Fig. 2: S / W / O = blue / orange / grey, as in Fig. calib(c)
  - Fig. 3: stitching seen / accepted from context / unresolved = magenta / cyan / amber,
            as in the annotated image and Fig. image(b)
Coordinates are inches (the axes span the whole figure), so circles stay round.
Run after make_figures.py (reads numbers.tex and fig/final_annotated.png).
"""
import json
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image, ImageDraw

BC = "../baseball_counting/"
O = BC + "outputs/"
sys.path.insert(0, BC)

INK, INK2, INK3, RULE, CHIP = "#191919", "#666666", "#9a9a9a", "#d4d4d4", "#f2f2f2"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"                 # S / W / O
MAG, CYAN, AMBER, AMBER_L, REJ = "#ff1fb4", "#1193b5", "#e0a800", "#f3e3a6", "#d2d6da"
SKY, SKY_BD = "#eaf4fd", "#a9cff5"                                   # panel fill and its border

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
                     "pdf.fonttype": 42, "ps.fonttype": 42})

# ------------------------------------------------------------------ numbers of the run
NUM = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open("numbers.tex").read()))
img = Image.open(BC + "baseball_image.jpeg").convert("RGB")
C3 = json.load(open(O + "h5_clean3.json"))
B3 = np.array(C3["objects"]["boxes"], float)
K = str(C3["config"].get("strata", 4))
ST = C3["stratified"][K]
N_FINAL = int(round(ST["N"]))
R_LO, R_HI = (int(round(v)) for v in ST["unresolved_interval"])
B_LO, B_HI = (int(round(v)) for v in C3["bounds"])
N_RULE = json.load(open(O + "f1_fusion.json"))["count"]              # uncalibrated agreement rule


# ------------------------------------------------------------------ drawing helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    return fig, ax


def finish(fig, ax, w, h, name, pad=(0, 0, 0, 0)):
    """pad: room (left, right, bottom, top) around the w x h drawing; the whole is scaled back to width w."""
    le, ri, bo, to = pad
    fig.set_size_inches(w, (h + bo + to) * w / (w + le + ri))
    ax.set_xlim(-le, w + ri)
    ax.set_ylim(-bo, h + to)
    ax.set_aspect("auto")
    fig.savefig(f"fig/{name}.pdf", dpi=600)          # dpi: pictures land exactly under the vector marks
    fig.savefig(f"fig/{name}.png", dpi=400)
    plt.close(fig)


def T(ax, x, y, s, fs=5.4, c=INK, w="normal", ha="left", va="center", **kw):
    return ax.text(x, y, s, fontsize=fs, color=c, fontweight=w, ha=ha, va=va, zorder=6, **kw)


def arrow(ax, x0, y0, x1, y1, c=INK3, lw=0.8):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>,head_length=2.8,head_width=1.6",
                                 color=c, linewidth=lw, shrinkA=0, shrinkB=0, zorder=5))


def card(ax, x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor=SKY, edgecolor=SKY_BD, linewidth=0.6, zorder=0.5))


def badge(ax, x, y, n, r=0.062):
    ax.add_patch(Circle((x, y), r, facecolor=INK, edgecolor="none", zorder=5))
    T(ax, x, y - 0.003, str(n), fs=5.2, c="white", w="bold", ha="center")


def put(ax, im, x, y, w, h, frame=True):
    """Draw a PIL image with its lower-left corner at (x, y), in inches."""
    ax.imshow(np.asarray(im), extent=[x, x + w, y, y + h], aspect="auto", interpolation="lanczos", zorder=3)
    if frame:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=INK2, linewidth=0.45, zorder=4))


def disc(im):
    """RGBA copy of a square image, transparent outside the inscribed circle."""
    a = np.array(im.convert("RGBA"))
    n = a.shape[0]
    yy, xx = np.ogrid[:n, :n]
    a[(xx - n / 2 + 0.5) ** 2 + (yy - n / 2 + 0.5) ** 2 > (n / 2 - 1) ** 2, 3] = 0
    return Image.fromarray(a)


def crop_ball(im, box, zoom=0.55, px=240, mask_r=None):
    """Square crop centred on a box; with mask_r, everything outside mask_r ball radii is grey (the sensor's view)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = max(box[2] - box[0], box[3] - box[1])
    s = side * zoom
    c = im.crop((cx - s, cy - s, cx + s, cy + s)).resize((px, px), Image.LANCZOS)
    if mask_r is not None:
        a = np.array(c)
        yy, xx = np.ogrid[:px, :px]
        a[np.hypot(xx - px / 2, yy - px / 2) > (side / 2 * mask_r) / (2 * s) * px] = 128
        c = Image.fromarray(a)
    return c


def phantom_icons():
    """One real baseball of the illustration, the same ball with its stitching erased, and one other ball."""
    from common import load_json
    from ph1_make_phantoms import pick_sources
    from ph8_dose_response import edit
    pool = load_json(O + "pool.json")
    bp = np.asarray(pool["boxes"], float)
    ib, io, _ = pick_sources(pool, load_json(O + "scores/q25_mc.json"), load_json(O + "scores/siglip.json"),
                             np.asarray(img), 12, 15)
    bs, bo = bp[int(ib[4])], bp[int(io[2])]
    return (disc(crop_ball(edit(img, bs, "dose0", 1.0)[0], bs)), disc(crop_ball(edit(img, bs, "dose1", 1.0)[0], bs)),
            disc(crop_ball(img, bo)))


# ==================================================================== Fig. 2: overview (one column)
W, H = 3.35, 2.72
fig, ax = canvas(W, H)
y1, y2 = 1.90, 0.90                       # where the three panels meet
for lo, hi in ((y1 + 0.03, H + 0.01), (y2 + 0.03, y1 - 0.03), (-0.01, y2 - 0.03)):
    card(ax, -0.045, lo, W + 0.06, hi - lo)

# --- 1: the uncalibrated count
badge(ax, 0.095, H - 0.12, 1)
T(ax, 0.20, H - 0.12, "Count without ground truth", fs=6.3, w="bold")
iw = 0.98
ih = iw * img.height / img.width
ym = y1 + 0.07 + ih / 2
put(ax, img.resize((640, 360), Image.LANCZOS), 0.05, ym - ih / 2, iw, ih)
arrow(ax, 1.09, ym, 1.27, ym)
ax.add_patch(FancyBboxPatch((1.33, ym - 0.17), 0.98, 0.34, boxstyle="round,pad=0,rounding_size=0.04",
                            facecolor="white", edgecolor=SKY_BD, linewidth=0.5, zorder=2))
T(ax, 1.82, ym + 0.055, "zoom and verify", fs=5.6, ha="center")
T(ax, 1.82, ym - 0.065, "10 models", fs=4.9, c=INK2, ha="center")
arrow(ax, 2.37, ym, 2.55, ym)
T(ax, 2.94, ym + 0.04, str(N_RULE), fs=11, w="bold", ha="center")
T(ax, 2.94, ym - 0.135, "error unknown", fs=4.9, c=INK2, ha="center")

# --- 2: calibration inside the image
badge(ax, 0.095, y1 - 0.13, 2)
T(ax, 0.20, y1 - 0.13, "Calibrate inside the image", fs=6.3, w="bold")
T(ax, W - 0.05, y1 - 0.13, f"{NUM['nPhantom']} known balls in {NUM['nSpiked']} copies", fs=4.9, c=INK2, ha="right")
yb = y1 - 0.52
d = 0.36
kinds = (("baseball", "S", BLUE), ("blank", "W: stitching erased", ORANGE), ("other ball", "O", GREY))
for k, (ic, (name, sub, col)) in enumerate(zip(phantom_icons(), kinds)):
    xc = 0.31 + 0.52 * k
    put(ax, ic, xc - d / 2, yb - d / 2, d, d, frame=False)
    ax.add_patch(Circle((xc, yb), d / 2, facecolor="none", edgecolor=col, linewidth=1.3, zorder=4))
    T(ax, xc, yb - 0.275, name, fs=5.2, ha="center")
    T(ax, xc, yb - 0.375, sub, fs=4.9, c=INK2, ha="center")
arrow(ax, 1.72, yb, 1.90, yb)
T(ax, 1.81, yb + 0.075, "re-run", fs=4.9, c=INK2, ha="center")
x0, xw = 2.20, 0.74                      # bars: share of each kind that the uncalibrated rule counts
T(ax, 2.03, yb + 0.25, "counted as a baseball", fs=4.9, c=INK2)
for k, (lab, key, col) in enumerate((("S", "rS", BLUE), ("W", "rW", ORANGE), ("O", "rO", GREY))):
    y = yb + 0.115 - 0.15 * k
    v = float(NUM[key]) / 100
    T(ax, 2.03, y, lab, fs=5.2)
    ax.add_patch(Rectangle((x0, y - 0.042), xw, 0.084, facecolor="white", edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((x0, y - 0.042), max(xw * v, 0.012), 0.084, facecolor=col, edgecolor="none", zorder=3))
    T(ax, x0 + xw + 0.05, y, f"{NUM[key]}%", fs=5.2)

# --- 3: the calibrated count on a number line
badge(ax, 0.095, y2 - 0.13, 3)
T(ax, 0.20, y2 - 0.13, "Count with a range", fs=6.3, w="bold")
xa, xb, va, vb = 0.34, W - 0.34, 100.0, 325.0


def X(v):
    return xa + (v - va) / (vb - va) * (xb - xa)


yl = 0.36
ax.plot([X(B_LO), X(B_HI)], [yl, yl], color=INK3, linewidth=0.8, zorder=3, solid_capstyle="butt")
for v in (B_LO, B_HI):
    ax.plot([X(v), X(v)], [yl - 0.045, yl + 0.045], color=INK3, linewidth=0.8, zorder=3)
ax.add_patch(Rectangle((X(R_LO), yl - 0.04), X(R_HI) - X(R_LO), 0.08, facecolor=BLUE, edgecolor="none", zorder=4))
ax.add_patch(Circle((X(ST["N"]), yl), 0.052, facecolor="white", edgecolor=INK, linewidth=1.1, zorder=5))
T(ax, X(ST["N"]) + 0.02, yl + 0.20, str(N_FINAL), fs=10, w="bold", ha="right")
T(ax, X(ST["N"]) + 0.05, yl + 0.185, "baseballs", fs=5.4)
T(ax, X(B_LO) - 0.04, yl, str(B_LO), fs=4.9, c=INK2, ha="right")
T(ax, X(B_HI) + 0.04, yl, str(B_HI), fs=4.9, c=INK2)
T(ax, X(R_LO), yl - 0.115, str(R_LO), fs=4.9, ha="center")
T(ax, X(R_HI), yl - 0.115, str(R_HI), fs=4.9, ha="center")
T(ax, (X(R_LO) + X(R_HI)) / 2, yl - 0.115, "range", fs=4.9, c=INK2, ha="center")
T(ax, (X(B_LO) + X(R_LO)) / 2, yl + 0.075, "bounds", fs=4.9, c=INK2, ha="center")
T(ax, W / 2, 0.075, f"{NUM['cVAllN']} untouched JPEG scenes: {NUM['cVAllRel']}% error; bounds hold in "
                    f"{NUM['cAllCov']} of {NUM['cAllScenes']} scenes", fs=4.9, c=INK2, ha="center")
finish(fig, ax, W, H, "overview", pad=(0.055, 0.025, 0.02, 0.02))

# ==================================================================== Fig. 3: pipeline (full width)
W, H = 6.95, 2.20
fig, ax = canvas(W, H)
GAP, PAD = 0.20, 0.07                    # between two panels; inside a panel
cw = [1.08, 1.88, 1.78, 1.01]
cx = [0.015 + PAD]
for w_ in cw[:-1]:
    cx.append(cx[-1] + w_ + 2 * PAD + GAP)
heads = (("Locate", "Molmo2 + Rex-Omni"), ("Look at the object only", "Qwen3-VL-8B, background masked"),
         ("Use the neighbours", "context mixture per size quartile"), ("Count", "a number and its range"))
YT, YA, YB = H - 0.54, 0.64, 1.13        # top of the content, bottom of the picture zone, arrow height
L1, L2, L3 = 0.47, 0.32, 0.17            # the three text lines under the pictures
for k, (x, w_, (h1, h2)) in enumerate(zip(cx, cw, heads)):
    card(ax, x - PAD, 0.02, w_ + 2 * PAD, H - 0.04)
    badge(ax, x + 0.065, H - 0.19, k + 1)
    T(ax, x + 0.165, H - 0.19, h1, fs=6.3, w="bold")
    T(ax, x + 0.165, H - 0.33, h2, fs=4.9, c=INK2)
    if k:
        arrow(ax, x - PAD - GAP + 0.03, YB, x - PAD - 0.03, YB)

# --- 1: a zoomed tile with the located objects
x, w_ = cx[0], cw[0]
tb, px = (115, 365, 225, 475), 660
sc = px / (tb[2] - tb[0])
tile = img.crop(tb).resize((px, px), Image.LANCZOS).convert("RGBA")
ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
dr = ImageDraw.Draw(ov)
for b in B3:
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    if tb[0] + 6 < bx < tb[2] - 6 and tb[1] + 6 < by < tb[3] - 6:
        r = max(b[2] - b[0], b[3] - b[1]) / 2 * sc
        u, v = (bx - tb[0]) * sc, (by - tb[1]) * sc
        dr.ellipse([u - r - 2, v - r - 2, u + r + 2, v + r + 2], outline=(25, 25, 25, 150), width=9)
        dr.ellipse([u - r, v - r, u + r, v + r], outline=(255, 255, 255, 255), width=5)
s1 = YT - YA
put(ax, Image.alpha_composite(tile, ov).convert("RGB"), x + (w_ - s1) / 2, YA, s1, s1)
T(ax, x + w_ / 2, L1, "4 zoom levels (4\u201310\u00d7)", ha="center")
T(ax, x + w_ / 2, L2, r"keep hits with $n_{\mathrm{pt}}+n_{\mathrm{det}}\geq 2$", fs=4.9, c=INK2, ha="center")

# --- 2: what the sensor is shown
x, w_ = cx[1], cw[1]
bex = B3[4]
s2 = 0.67
ya = YT - s2 - 0.08
xl, xr = x + 0.04, x + w_ - 0.04 - s2
put(ax, crop_ball(img, bex, zoom=0.95), xl, ya, s2, s2)
put(ax, crop_ball(img, bex, zoom=0.95, mask_r=0.9), xr, ya, s2, s2)
arrow(ax, xl + s2 + 0.05, ya + s2 / 2, xr - 0.05, ya + s2 / 2)
T(ax, (xl + s2 + xr) / 2, ya + s2 / 2 + 0.085, "grey mask", fs=4.9, c=INK2, ha="center")
T(ax, (xl + s2 + xr) / 2, ya + s2 / 2 - 0.085, r"$r=0.9$", fs=4.9, c=INK2, ha="center")
T(ax, xl + s2 / 2, ya - 0.085, "crop: surroundings leak", fs=4.9, c=INK2, ha="center")
T(ax, xr + s2 / 2, ya - 0.085, "what the sensor sees", fs=4.9, ha="center")
T(ax, x + w_ / 2, L1, r"$P(\mathrm{S})=\tilde p^{\,\mathrm{mc}}_{\mathrm{bb}}\cdot\tilde p^{\,\mathrm{st}}_{\mathrm{stitch}}$"
                      "   after a lightness gate", ha="center")
T(ax, x + w_ / 2, L2, "two questions: a baseball?  stitching visible?", fs=4.9, c=INK2, ha="center")
T(ax, x + w_ / 2, L3, f"false stitching: white marbles \u2264{NUM['seFacWmMax']}%, coloured "
                      f"{min(int(NUM[k_]) for k_ in ('seFacOthA', 'seFacOthB', 'seFacOthC'))}\u2013"
                      f"{max(int(NUM[k_]) for k_ in ('seFacOthA', 'seFacOthB', 'seFacOthC'))}%", fs=4.9, c=INK2, ha="center")

# --- 3: local context (schematic) and the count by size quartile (the numbers of the run)
x, w_ = cx[2], cw[2]
xc, yc, rc = x + 0.43, YA + 0.56, 0.40
ax.add_patch(Circle((xc, yc), rc, facecolor="none", edgecolor=INK3, linewidth=0.6, linestyle=(0, (3, 2)), zorder=2))
for a_, rr, col in ((80, 0.24, MAG), (140, 0.27, MAG), (20, 0.26, MAG), (215, 0.25, MAG), (275, 0.23, REJ), (330, 0.27, REJ)):
    ax.add_patch(Circle((xc + rr * np.cos(np.radians(a_)), yc + rr * np.sin(np.radians(a_))), 0.058,
                        facecolor=col, edgecolor="none", zorder=4))
ax.add_patch(Circle((xc, yc), 0.075, facecolor="white", edgecolor=CYAN, linewidth=1.3, zorder=5))
T(ax, xc, yc - 0.004, "?", fs=5.6, w="bold", ha="center")
T(ax, xc, YA + 0.075, "a plain ball in context", fs=4.9, c=INK2, ha="center")

bx0, pitch, bw = x + 0.96, 0.215, 0.155
by0 = YA + 0.26
bs = (YT - by0) / max(r_["n"] for r_ in ST["strata"])
ax.plot([bx0 - 0.04, bx0 + 3 * pitch + bw + 0.04], [by0, by0], color=INK3, linewidth=0.5, zorder=2)
for k, r_ in enumerate(ST["strata"]):
    if r_["lam"] is None:                 # too few stitched balls in this quartile: only a range
        segs = [(r_["N_S"], MAG), (ST["share_resolved"] * r_["N_W"], AMBER), ((1 - ST["share_resolved"]) * r_["N_W"], AMBER_L)]
    else:
        segs = [(r_["N_S"], MAG), (r_["lam"] * r_["N_W"], CYAN), ((1 - r_["lam"]) * r_["N_W"], REJ)]
    yy = by0
    for v, col in segs:
        hh = v * bs
        if hh > 0.018:                    # 0.012 in of surface between stacked segments
            ax.add_patch(Rectangle((bx0 + k * pitch, yy + 0.006), bw, hh - 0.012, facecolor=col, edgecolor="none", zorder=3))
        yy += hh
    lo, hi = r_["size"]
    lab = f"<{hi:.0f}" if k == 0 else (f"{lo:.0f}+" if k == len(ST["strata"]) - 1 else f"{lo:.0f}\u2013{hi:.0f}")
    T(ax, bx0 + k * pitch + bw / 2, by0 - 0.075, lab, fs=4.5, c=INK2, ha="center")
T(ax, bx0 + (3 * pitch + bw) / 2, YA + 0.075, "objects by size (px)", fs=4.9, c=INK2, ha="center")
for k, (col, lab) in enumerate(((MAG, "stitching seen"), (CYAN, "accepted from context"),
                                 (REJ, "not counted"), (AMBER, "too small: a range"))):
    xx, yy = x + 0.06 + 0.72 * (k % 2), (L1, L2)[k // 2]
    ax.add_patch(Rectangle((xx, yy - 0.033), 0.066, 0.066, facecolor=col, edgecolor="none", zorder=3))
    T(ax, xx + 0.095, yy, lab, fs=4.9)
T(ax, x + w_ / 2, L3, r"$F_W=\lambda F_b+(1-\lambda)F_n$,  one $\lambda$ per size quartile", fs=4.9, c=INK2, ha="center")

# --- 4: the annotated image and the answer
x, w_ = cx[3], cw[3]
ann = Image.open("fig/final_annotated.png").convert("RGB").crop((280, 1280, 1120, 1900)).resize((560, 413), Image.LANCZOS)
ah = w_ * 413 / 560
put(ax, ann, x, YT - ah, w_, ah)
T(ax, x + w_ / 2, YT - ah - 0.085, "every counted ball is marked", fs=4.9, c=INK2, ha="center")
T(ax, x + w_ / 2 - 0.08, L1 + 0.03, str(N_FINAL), fs=11, w="bold", ha="right")
T(ax, x + w_ / 2 - 0.04, L1 + 0.012, "baseballs", fs=5.4)
T(ax, x + w_ / 2, L2 - 0.02, f"range {R_LO}\u2013{R_HI}", ha="center")
T(ax, x + w_ / 2, L3 - 0.02, f"bounds [{B_LO}, {B_HI}]", fs=4.9, c=INK2, ha="center")
finish(fig, ax, W, H, "pipeline")
print("saved fig/overview.{pdf,png} and fig/pipeline.{pdf,png}")
