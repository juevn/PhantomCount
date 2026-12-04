"""Figures and numbers for the report (reads ../baseball_counting/outputs)."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

BC = "../baseball_counting/"
O = BC + "outputs/"
PH = O + "phantom/"
sys.path.insert(0, BC)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#8a8a8a"
plt.rcParams.update({"font.size": 6.5, "font.family": "DejaVu Sans"})


def J(p):
    return json.load(open(p))


img = Image.open(BC + "baseball_image.jpeg").convert("RGB")
H3 = J(O + "h3_instrument.json")
EV = J(PH + "phantom_eval.json")
ROWS = J(PH + "phantom_rows.json")

# ------------------------------------------------------------------ final set: the N most probable
# first calibration (fused appearance): kept for the numbers of the text
ob = H3["objects"]
q = np.array(ob["q"])
P = np.array(ob["post_SWO"])
B = np.array(ob["boxes"])
N = int(round(H3["N"]))
top = np.argsort(-q)[:N]
# second calibration (v2: 10-model + stitching-only sensor) & third/final calibration (v3: clean 3-model + factorized mc x st)
OBJ = J(O + "h3_object.json") if os.path.exists(O + "h3_object.json") else None
C3 = J(O + "h5_clean3.json") if os.path.exists(O + "h5_clean3.json") else None
C8 = J(O + "h5_clean8.json") if os.path.exists(O + "h5_clean8.json") else None
C3S = J(O + "h5_clean3_standalone.json") if os.path.exists(O + "h5_clean3_standalone.json") else None
K0 = str(OBJ["config"].get("strata", 4)) if OBJ else "4"       # size strata of the reported estimate
if OBJ:
    ob2 = OBJ["objects"]
    q2, P2, B2 = np.array(ob2["q_stratified"]), np.array(ob2["post_SWO"]), np.array(ob2["boxes"])
    unres = np.array(ob2["unresolved"])
    N2 = int(round(OBJ["stratified"][K0]["N"]))
    cat2 = np.where(P2[:, 0] >= 0.5, 0, np.where(unres, 2, 1))        # 0 stitching seen, 1 context, 2 unresolved
    fx0 = np.array(ob2["fixed"], bool)
    order2 = np.argsort(-q2, kind="stable")
    n_res2 = int(round(OBJ["stratified"][K0]["N_resolved"]))
    top2 = np.array([i for i in order2 if not fx0[i] and not unres[i]][:n_res2] + [i for i in order2 if unres[i] and not fx0[i]])
    w2 = np.where(unres, q2, 1.0)
if C3:
    ob3 = C3["objects"]
    q3, P3, B3 = np.array(ob3["q"]), np.array(ob3["P"]), np.array(ob3["boxes"])
    unres3 = np.array(ob3["unresolved"], bool)
    N3 = int(round(C3["stratified"][K0]["N"]))
    cat3 = np.where(P3[:, 0] >= 0.5, 0, np.where(unres3, 2, 1))       # 0 stitching seen, 1 context, 2 unresolved
    order3 = np.argsort(-q3, kind="stable")
    n_res3 = int(round(C3["stratified"][K0]["N_resolved"]))
    top3 = np.array([i for i in order3 if not unres3[i]][:n_res3] + [i for i in order3 if unres3[i]])
    w3 = np.where(unres3, q3, 1.0)


RING_S, RING_W = "#ff1fb4", "#00d5ff"      # magenta / cyan: the two hues the illustration does not use


def ring(d, b, S, col, lw, fill=None):
    cx, cy = (b[0] + b[2]) / 2 * S, (b[1] + b[3]) / 2 * S
    r = max(b[2] - b[0], b[3] - b[1]) / 2 * S + lw
    d.ellipse([cx - r - lw, cy - r - lw, cx + r + lw, cy + r + lw], outline="black", width=lw * 4)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=lw * 2, fill=fill)


S = 4
full = img.resize((img.width * S, img.height * S), Image.LANCZOS)
d = ImageDraw.Draw(full)
RING_U = "#ffe600"                          # yellow: too small to resolve
if C3:
    for i in top3:
        ring(d, B3[i], S, (RING_S, RING_W, RING_U)[cat3[i]], 3)
    st3 = C3["stratified"][K0]
    J_out = dict(count=N3, method="clean 3-model pipeline (Molmo2 + Rex-Omni + Qwen3-VL-8B factorized mc x st, size-stratified)",
                 rule=f"size-stratified context estimate: N = N_resolved + sum of the posteriors of the unresolved balls; "
                      f"drawn are the {n_res3} most probable objects of resolvable size (each counts 1) and all "
                      f"{int(unres3.sum())} objects under the resolution limit (each counts its posterior)",
                 composition=dict(N=st3["N"], N_resolved=st3["N_resolved"], unresolved_plain=st3["W_unresolved"],
                                  baseball_share_of_resolved=st3["share_resolved"]),
                 n_drawn=int(len(top3)), boxes=B3[top3].round(2).tolist(), prob=q3[top3].round(4).tolist(),
                 weight=w3[top3].round(4).tolist(),
                 category=[("stitching seen", "accepted from context", "unresolved (under the resolution limit)")[c] for c in cat3[top3]],
                 unresolved_range=st3["unresolved_interval"])
elif OBJ:
    for i in top2:
        ring(d, B2[i], S, (RING_S, RING_W, RING_U)[cat2[i]], 3)
    st0 = OBJ["stratified"][K0]
    J_out = dict(count=N2, rule=f"size-stratified context estimate: N = N_resolved + sum of the posteriors of the unresolved balls; "
                                f"drawn are the {n_res2} most probable objects of resolvable size (each counts 1) and all "
                                f"{int((unres & ~fx0).sum())} objects under the resolution limit (each counts its posterior)",
                 composition=dict(N=st0["N"], N_resolved=st0["N_resolved"], unresolved_plain=st0["W_unresolved"],
                                  baseball_share_of_resolved=st0["share_resolved"]),
                 n_drawn=int(len(top2)), boxes=B2[top2].round(2).tolist(), prob=q2[top2].round(4).tolist(),
                 weight=w2[top2].round(4).tolist(),
                 category=[("stitching seen", "accepted from context", "unresolved (under the resolution limit)")[c] for c in cat2[top2]],
                 unresolved_range=st0["unresolved_interval"])
else:
    for i in top:
        ring(d, B[i], S, RING_S if P[i, 0] >= 0.5 else RING_W, 2)
    J_out = dict(count=N, rule="the N = round(sum of posteriors) most probable objects",
                 boxes=B[top].round(2).tolist(), prob=q[top].round(4).tolist(),
                 stitching_seen=(P[top, 0] >= 0.5).tolist())
full.save("fig/final_annotated.png")
full.save(O + "final_count.png")                                   # 4096 x 2304, the deliverable
full.resize((3072, 1728), Image.LANCZOS).save("fig/final_annotated_small.jpg", quality=92)
json.dump(J_out, open(O + "final_count.json", "w"))

# ------------------------------------------------------------------ a spiked image, zoomed
sp_id = 6
spk = Image.open(PH + f"spike{sp_id}.png").convert("RGB")
Sp = J(PH + f"spike{sp_id}.json")["phantoms"]
Fs = np.array(J(PH + f"run{sp_id}/f1_fusion.json")["boxes"], float)
fc = (Fs[:, :2] + Fs[:, 2:]) / 2
KCOL = {"baseball": BLUE, "blank": ORANGE, "decoy": "#b84dd6"}
# window with the most phantoms of mixed kinds
best, Z = -1, None
for y0 in range(0, 576 - 200, 20):
    for x0 in range(0, 1024 - 200, 20):
        ks = [p["kind"] for p in Sp if x0 + 8 < p["x"] < x0 + 192 and y0 + 8 < p["y"] < y0 + 192]
        sc = len(ks) + 3 * len(set(ks))
        if sc > best:
            best, Z = sc, (x0, y0, x0 + 200, y0 + 200)
S2 = 6
zoom = spk.crop(Z).resize((200 * S2, 200 * S2), Image.LANCZOS)
d = ImageDraw.Draw(zoom)
for p in Sp:
    if not (Z[0] < p["x"] < Z[2] and Z[1] < p["y"] < Z[3]):
        continue
    hit = bool((np.linalg.norm(fc - [p["x"], p["y"]], axis=1) <= 0.5 * p["size"]).any())
    cx, cy, r = (p["x"] - Z[0]) * S2, (p["y"] - Z[1]) * S2, p["size"] / 2 * S2 + 6
    d.ellipse([cx - r - 3, cy - r - 3, cx + r + 3, cy + r + 3], outline="white", width=9)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=KCOL[p["kind"]], width=6)
    tx, ty = cx + 0.72 * r, cy - 0.72 * r           # counted / not counted tag
    d.ellipse([tx - 13, ty - 13, tx + 13, ty + 13], fill=KCOL[p["kind"]] if hit else "white",
              outline=KCOL[p["kind"]], width=5)

# ------------------------------------------------------------------ one source ball, three versions
strip = None
try:
    from common import load_json
    from ph1_make_phantoms import pick_sources
    from ph8_dose_response import edit
    Pp = load_json(O + "pool.json")
    Bp = np.asarray(Pp["boxes"], float)
    ib, io, _ = pick_sources(Pp, load_json(O + "scores/q25_mc.json"), load_json(O + "scores/siglip.json"),
                             np.asarray(img), 12, 15)
    src = int(ib[4])
    b = Bp[src]
    cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) * 0.62
    tiles = [edit(img, b, v, 1.0)[0].crop((cx - s, cy - s, cx + s, cy + s)).resize((400, 400), Image.LANCZOS)
             for v in ("dose0", "dose1", "placebo")]
    bo = Bp[int(io[2])]
    cx, cy, s = (bo[0] + bo[2]) / 2, (bo[1] + bo[3]) / 2, max(bo[2] - bo[0], bo[3] - bo[1]) * 0.62
    tiles.append(img.crop((cx - s, cy - s, cx + s, cy + s)).resize((400, 400), Image.LANCZOS))
    strip = tiles
except Exception as e:                                 # the strip is optional
    print("strip skipped:", e)

fig = plt.figure(figsize=(6.9, 1.9), dpi=400)
w = np.array([16 / 9, 1, 0.5])
gap = 0.012 * w.sum()
tot = w.sum() + 2 * gap
x = 0
ax = fig.add_axes([x / tot, 0.09, w[0] / tot, 0.91]); ax.imshow(full); ax.axis("off")
ax.text(0.5, -0.02, f"(a) final result: {N3 if C3 else (N2 if OBJ else N)} baseballs", transform=ax.transAxes, ha="center", va="top", color=INK)
x += w[0] + gap
ax = fig.add_axes([x / tot, 0.09, w[1] / tot, 0.91]); ax.imshow(zoom); ax.axis("off")
ax.text(0.5, -0.02, "(b) spiked image: baseball / blank / other", transform=ax.transAxes, ha="center",
        va="top", color=INK)
x += w[1] + gap
if strip:
    labs = ["S baseball", "W blank", "placebo", "O other"]
    hh = 0.91 / 4
    for k, (t, lab) in enumerate(zip(strip, labs)):
        ax = fig.add_axes([x / tot, 0.09 + (3 - k) * hh + 0.004, hh * 1.9 / 6.9 * 6.9 / 1.9 * (1.9 / 6.9), hh - 0.008])
        ax.imshow(t); ax.axis("off")
        ax.text(1.08, 0.5, lab, transform=ax.transAxes, ha="left", va="center", color=INK, fontsize=6)
    fig.text((x + w[2] / 2) / tot, 0.07, "(c) phantom kinds", ha="center", va="top", color=INK)
fig.savefig("fig/teaser.png", dpi=400)
plt.close(fig)

# ------------------------------------------------------------------ calibration figure
kind = np.array([r["kind"] for r in ROWS])
vis = np.array([r.get("visible", 1.0) for r in ROWS])
groups = [("baseball, fully visible", (kind == "baseball") & (vis >= 0.9)),
          ("baseball, partly hidden", (kind == "baseball") & (vis < 0.9)),
          ("blank (no stitching)", kind == "blank"),
          ("other ball", kind == "decoy")]
cols = [("point", "point"), ("detect", "detect"), ("verify", "verify"), ("dense", "dense"), ("counted", "counted")]
M = np.array([[np.mean([bool(r.get(c, False)) for r, m in zip(ROWS, g) if m]) for c, _ in cols] for _, g in groups])
dose = J(PH + "dose_response.json") if os.path.exists(PH + "dose_response.json") else None

fig = plt.figure(figsize=(3.3, 2.75), dpi=400)
ax = fig.add_axes([0.40, 0.585, 0.59, 0.32])
ax.imshow(M, cmap="Blues", vmin=0, vmax=1.15, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                color="white" if M[i, j] > 0.62 else INK)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(["point", "detect", "verify", "dense", "agreement\nrule"], color=INK, fontsize=5.8)
ax.xaxis.tick_top()
ax.set_yticks(range(len(groups)))
ax.set_yticklabels([f"{g[0]} ({int(g[1].sum())})" for g in groups], color=INK, fontsize=5.8)
ax.tick_params(length=0)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(groups)), minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
fig.text(0.005, 0.985, "(a)", color=INK, fontsize=7, va="top")

ax = fig.add_axes([0.14, 0.125, 0.33, 0.33])
if dose:
    sm = dose["summary"]
    xs = [0, 1 / 3, 2 / 3, 1]
    ys = [sm[v]["accept"] for v in ("dose0", "dose0.33", "dose0.67", "dose1")]
    ax.plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=4, markeredgecolor="white", zorder=3)
    ax.scatter([0], [sm["placebo"]["accept"]], s=34, marker="D", color=ORANGE, edgecolor="white", zorder=4)
    ax.annotate("placebo", (0, sm["placebo"]["accept"]), xytext=(0.12, sm["placebo"]["accept"] - 0.17),
                color=INK2, fontsize=5.8, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
ax.set_xlim(-0.08, 1.08); ax.set_ylim(0, 1.05)
ax.set_xticks([0, 1 / 3, 2 / 3, 1]); ax.set_xticklabels(["0", "1/3", "2/3", "all"])
ax.set_xlabel("share of stitching removed", color=INK2, labelpad=1)
ax.set_ylabel("verifier accepts", color=INK2, labelpad=1)
ax.grid(axis="y", color=GRID, linewidth=0.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b3b3b3")
ax.tick_params(colors=INK2, length=2, width=0.5)
fig.text(0.005, 0.50, "(b)", color=INK, fontsize=7, va="top")

ax = fig.add_axes([0.665, 0.125, 0.325, 0.33])
Fb, Fn, FW = (np.array(H3[k])[1:] for k in ("F_baseball", "F_other", "F_W"))
nb = len(Fb)
xx = np.arange(nb)
bw = 0.26
for k, (F_, col, lab) in enumerate(((Fn, GREY, "O (other)"), (FW, ORANGE, "W (white)"), (Fb, BLUE, "S (stitched)"))):
    ax.bar(xx + (k - 1) * (bw + 0.02), F_, bw, color=col, label=lab, zorder=3)
ax.set_xticks(xx)
ax.set_xticklabels(["<¼", "¼–½", "½–¾", ">¾"] if nb == 4 else [f"{k}/{nb}" for k in range(nb)], fontsize=5)
ax.set_xlabel("S share of neighbours", color=INK2, labelpad=1)
ax.set_ylabel("share of objects", color=INK2, labelpad=1)
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.55, 1.04), labelcolor=INK2, handlelength=1, borderpad=0, labelspacing=0.2)
ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
for sp in ("left", "bottom"):
    ax.spines[sp].set_color("#b3b3b3")
ax.tick_params(colors=INK2, length=2, width=0.5)
fig.text(0.525, 0.50, "(c)", color=INK, fontsize=7, va="top")
fig.savefig("fig/calib.pdf")
fig.savefig("fig/calib.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ qualitative examples
def crop_at(im, cx, cy, side, px=72):
    s_ = max(side * 2.4, 14)
    cx, cy = min(max(cx, s_ / 2), im.width - s_ / 2), min(max(cy, s_ / 2), im.height - s_ / 2)
    return im.crop((cx - s_ / 2, cy - s_ / 2, cx + s_ / 2, cy + s_ / 2)).resize((px, px), Image.LANCZOS)


def evenly(idx, k=10):
    """k examples spread evenly over a ranked list: no cherry-picking."""
    idx = list(idx)
    return [idx[int(round(t))] for t in np.linspace(0, len(idx) - 1, min(k, len(idx)))] if idx else []


if C3:       # examples from the final clean 3-model + factorized calibration
    ctr = (B3[:, :2] + B3[:, 2:]) / 2
    side = (B3[:, 2:] - B3[:, :2]).max(1)
    order = np.argsort(-q3, kind="stable")
    rows_q = [
        ("stitching seen (factorized object-only sensor)", [i for i in order if cat3[i] == 0]),
        ("plain ball, accepted from its context", [i for i in order if cat3[i] == 1 and q3[i] >= 0.5]),
        ("plain ball, rejected by its context", [i for i in order if cat3[i] == 1 and q3[i] < 0.5]),
        ("plain ball under the resolution limit (unresolved)", [i for i in np.argsort(side) if cat3[i] == 2]),
    ]
elif OBJ:      # examples from the second calibration
    fx = np.array(ob2["fixed"])
    ctr = (B2[:, :2] + B2[:, 2:]) / 2
    side = (B2[:, 2:] - B2[:, :2]).max(1)
    order = np.argsort(-q2, kind="stable")
    rows_q = [
        ("stitching seen (surroundings hidden)", [i for i in order if cat2[i] == 0 and not fx[i]]),
        ("plain ball, accepted from its context", [i for i in order if cat2[i] == 1 and q2[i] >= 0.5 and not fx[i]]),
        ("plain ball, rejected by its context", [i for i in order if cat2[i] == 1 and q2[i] < 0.5 and not fx[i]]),
        ("plain ball under the resolution limit (unresolved)", [i for i in np.argsort(side) if cat2[i] == 2 and not fx[i]]),
    ]
else:
    fx = np.array(ob["fixed"])
    ctr = (B[:, :2] + B[:, 2:]) / 2
    side = (B[:, 2:] - B[:, :2]).max(1)
    order = np.argsort(-q)
    rows_q = [
        ("counted, stitching seen", [i for i in order if q[i] >= 0.5 and P[i, 0] >= 0.5]),
        ("counted from context (white, no stitching seen)", [i for i in order if q[i] >= 0.5 and P[i, 0] < 0.5]),
        ("white ball, rejected by context", [i for i in order if q[i] < 0.5 and not fx[i]]),
        ("other ball (vetoed by the counter)", [i for i in np.argsort(-np.array(ob["votes"])) if fx[i]]),
    ]
tiles_q = [(lab, [crop_at(img, ctr[i, 0], ctr[i, 1], side[i]) for i in evenly(ix)]) for lab, ix in rows_q]
# known errors on phantoms (agreement rule): missed baseballs, counted non-baseballs
miss, false_w = [], []
for sp in range(1, H3["n_images"] + 1):
    im_s = Image.open(PH + f"spike{sp}.png").convert("RGB")
    fb_ = np.array(J(PH + f"run{sp}/f1_fusion.json")["boxes"], float).reshape(-1, 4)
    fc_ = (fb_[:, :2] + fb_[:, 2:]) / 2
    for p in J(PH + f"spike{sp}.json")["phantoms"]:
        hit_ = bool(len(fc_) and (np.linalg.norm(fc_ - [p["x"], p["y"]], axis=1) <= 0.5 * p["size"]).any())
        if p["kind"] == "baseball" and not hit_ and p.get("visible", 1.0) >= 0.5:
            miss.append((p["size"], im_s, p))
        if hit_ and (p["kind"] == "decoy" or (p["kind"] == "blank" and p.get("truth_baseball") is False)):
            false_w.append((p["size"], im_s, p))
for lab, lst in (("pasted baseball, missed (known truth)", miss), ("pasted non-baseball, counted (known truth)", false_w)):
    lst = sorted(lst, key=lambda t: t[0])
    tiles_q.append((f"{lab}: {len(lst)} cases", [crop_at(t[1], t[2]["x"], t[2]["y"], t[2]["size"]) for t in evenly(lst)]))
px, pad, lab_h = 72, 3, 24
from PIL import ImageFont
font_q = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"), 17)      # ships with matplotlib
Wq = 10 * (px + pad) + pad
sheet = Image.new("RGB", (Wq, len(tiles_q) * (px + lab_h + pad) + pad), "white")
dq = ImageDraw.Draw(sheet)
for r_, (lab, ts) in enumerate(tiles_q):
    y_ = pad + r_ * (px + lab_h + pad)
    dq.text((pad, y_ + 2), lab, fill=(25, 25, 25), font=font_q)
    for c_, t in enumerate(ts):
        sheet.paste(t, (pad + c_ * (px + pad), y_ + lab_h))
sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.LANCZOS)
sheet.save("fig/qual.png")
N_MISS, N_FALSE = len(miss), len(false_w)
N_FALSE_W = sum(t[2]["kind"] == "blank" for t in false_w)                       # white marbles in marble piles
N_MISS_HARD = sum(t[2]["size"] <= 12 or t[2].get("visible", 1.0) < 0.8 for t in miss)

# ------------------------------------------------------------------ numbers for the text
rec = EV["recovery"]
psy = EV["verifier_psychometrics"]
G = J(O + "g1_gsam.json") if os.path.exists(O + "g1_gsam.json") else None
NE = J(PH + "null_eval.json") if os.path.exists(PH + "null_eval.json") else None
sw = [v["N"] for v in H3["sweep"].values()]
num = dict(
    nFinal=N, nPhantom=f"{len(ROWS):,}".replace(",", "{,}"), nSpiked=H3["n_images"],
    bLo=round(H3["bounds"][0]), bHi=round(H3["bounds"][1]), ciLo=round(H3["ci95"][0]), ciHi=round(H3["ci95"][1]),
    nS=round(H3["N_S"]), nW=round(H3["N_W"]), nO=round(H3["n_objects"] - H3["N_S"] - H3["N_W"]),
    lam=f"{H3['lam']:.2f}", tv=f"{H3['separation_tv']:.2f}",
    pOver=("<0.001" if H3["overid_p"] < 0.001 else f"{H3['overid_p']:.3f}"),
    swLo=round(min(sw)), swHi=round(max(sw)),
    rS=round(100 * rec["baseball"]["all"]["rate"]), rW=round(100 * rec["blank"]["all"]["rate"]),
    rO=round(100 * rec["decoy"]["all"]["rate"]),
    rOcc=round(100 * EV["baseball_by_visibility"]["0.5-0.7"]["rate"]),
    aucS=f"{psy['8-12']['auc']:.2f}",
    aucL=f"{min(psy['12-16']['auc'], psy['16-20']['auc']):.2f}",
    nMllm=(round(H3["mllm_context"]["mllm"]["N"]) if "mllm_context" in H3 else "--"),
    nRep=(NE["summary"]["replicates"] if NE else "--"),
    nCons=(NE["summary"]["consensus_count"]["0.5"] if NE else "--"))
fxn = int(np.sum(ob["fixed"]))
mc = H3.get("mllm_context", {}).get("mllm", {})
pl, plm = H3.get("piles", {}), H3.get("piles_mllm_context", {})
pct = lambda v: round(100 * v)
num.update(
    nObj=H3["n_objects"], nFix=fxn, nStitch=int((P[top, 0] >= 0.5).sum()), nCtx=int((P[top, 0] < 0.5).sum()),
    lamLo=f"{H3['lam_ci95'][0]:.2f}", lamHi=f"{H3['lam_ci95'][1]:.2f}",
    nComp=round(H3["N_complete"]), compLo=round(H3["N_complete_ci95"][0]), compHi=round(H3["N_complete_ci95"][1]),
    cS=pct(H3["completeness_overall"]["baseball"]), cW=pct(H3["completeness_overall"]["blank"]),
    cSmall=pct(H3["completeness_table"]["baseball 7-10px free"][1]),
    mllmP=f"{mc.get('overid_p', 0):.2f}", mllmAgree=pct(mc.get("agree_with_geometric", 0)),
    looN=round(H3["differential"]["clean_N_over_models"][0]), looSd=round(H3["differential"]["clean_N_over_models"][1]),
    pWb=pct(pl["W_in_baseball_pile"]["called_baseball"]), pWm=pct(pl["W_in_marble_pile"]["called_baseball"]),
    pmWb=pct(plm["W_in_baseball_pile"]["called_baseball"]), pmWm=pct(plm["W_in_marble_pile"]["called_baseball"]),
    lbMae=H3["differential"]["free_lower_vs_baseballs"]["mae"], lbBias=H3["differential"]["free_lower_vs_baseballs"]["bias"],
    nMissPh=N_MISS, nFalsePh=N_FALSE, nFalseW=N_FALSE_W, nMissHard=N_MISS_HARD)
if os.path.exists(O + "h2_partial_id.json"):      # self-consistent variant (feeds W posteriors back)
    H2 = J(O + "h2_partial_id.json")
    num.update(scfN=round(H2["clean"]["context"]["expected"]),
               scfWb=pct(H2["piles"]["W_in_baseball_pile"]["called_baseball"]))
SC = J(PH + "scene_calibration.json") if os.path.exists(PH + "scene_calibration.json") else None
if SC:
    M = SC["methods"]
    cal = SC.get("calibration", {}).get("b1 * N_S + b2 * lambda N_W")
    num.update(nScenes=SC["n_scenes"], scLo=round(min(SC["truth"])), scHi=round(max(SC["truth"])),
               scCover=SC["bounds_cover_truth"][0], scRel=pct(M["context instrument"]["mean_rel_err"]),
               scMae=M["context instrument"]["mae"], scBias=f"{M['context instrument']['bias']:+.1f}",
               scRule=pct(M["agreement rule"]["mean_rel_err"]), scCompRel=pct(M["context + completeness"]["mean_rel_err"]),
               nCal=(round(cal["count_on_image"]) if cal else "--"), calLo=(round(cal["interval95"][0]) if cal else "--"),
               calHi=(round(cal["interval95"][1]) if cal else "--"), calRel=(pct(cal["loo_rel_rmse"]) if cal else "--"))
    dirs = {k: v for k, v in M.items() if k.startswith("direct")}
    rng = lambda e: (lambda u: str(u[0]) if u[0] == u[-1] else f"{u[0]}--{u[-1]}")(sorted({int(x) for x in e if x == x}))
    tsum = sum(SC["truth"])
    scs = [s_ for s_ in H3["scenes"] if s_["truth"] > 0 and not s_.get("held_out") and s_.get("group") != "cross"]
    num.update(scAudit=pct(M["divide-and-count audit"]["mean_rel_err"]),
               scDirLo=pct(min(v["mean_rel_err"] for v in dirs.values())),
               scDirHi=pct(max(v["mean_rel_err"] for v in dirs.values())),
               scQa=rng(M["direct, Qwen2.5-VL-7B"]["estimates"]), scQb=rng(M["direct, Qwen3-VL-8B"]["estimates"]),
               scQc=rng(M["direct, Molmo2-8B"]["estimates"]), scQd=rng(M["direct, Qwen3.8-27B"]["estimates"]),
               scMiss=pct(1 - sum(s_["q_sum_true"] for s_ in scs) / tsum),
               scFalse=pct(sum(s_["q_sum_false"] + s_["q_sum_unmatched"] for s_ in scs) / tsum),
               scOver=sum(e > t for e, t in zip(M["context instrument"]["estimates"], SC["truth"])),
               lamR=f"{np.corrcoef([s_['lam'] for s_ in scs], [s_['lam_truth'] for s_ in scs])[0, 1]:.2f}")
    names = [("Direct question, Qwen2.5-VL-7B", "direct, Qwen2.5-VL-7B"), ("Direct question, Qwen3-VL-8B", "direct, Qwen3-VL-8B"),
             ("Direct question, Molmo2-8B", "direct, Molmo2-8B"), ("Direct question, Qwen3.8-27B", "direct, Qwen3.8-27B"),
             ("Divide-and-count audit", "divide-and-count audit"), ("Agreement rule", "agreement rule"),
             ("MLLM context sensor, first calibration", "MLLM context sensor"), ("Context + completeness, first calibration", "context + completeness"),
             ("\\textbf{Context instrument, first calibration}", "context instrument")]
    HM = (SC.get("held_out") or {}).get("methods", {})     # same methods on the unseen-source scenes
    with open("scene_table.tex", "w") as f:
        f.write("\\newcommand{\\sceneRows}{%\n")
        for lab, key in names:
            if key in M:
                v = M[key]
                hov = (str(pct(HM[key]["mean_rel_err"])) + chr(92) + "%") if key in HM else "--"
                bold = (lambda t: f"\\textbf{{{t}}}") if key == "context instrument" else (lambda t: t)
                f.write(f"{lab} & {bold(f'{v[chr(98)+chr(105)+chr(97)+chr(115)]:+.0f}')} & {bold(f'{v[chr(109)+chr(97)+chr(101)]:.0f}')} & "
                        f"{bold(str(pct(v['mean_rel_err'])) + chr(92) + '%')} & {bold(hov)} \\\\\n")
        hc = SC["held_out"]["bounds_cover_truth"] if SC.get("held_out") else None
        f.write(f"Bounds (Prop.~1) contain the truth & \\multicolumn{{3}}{{c}}{{{SC['bounds_cover_truth'][0]} of {SC['bounds_cover_truth'][1]} scenes}} & "
                f"{(str(hc[0]) + ' of ' + str(hc[1])) if hc else '--'} \\\\\n")
        f.write("}\n")
    if SC.get("held_out"):       # scenes built from source balls that no phantom was made from
        HO = SC["held_out"]
        hm = HO["methods"]
        num.update(hoN=HO["n_scenes"], hoLo=round(min(HO["truth"])), hoHi=round(max(HO["truth"])),
                   hoRel=pct(hm["context instrument"]["mean_rel_err"]), hoMae=hm["context instrument"]["mae"],
                   hoBias=f"{hm['context instrument']['bias']:+.1f}", hoCover=HO["bounds_cover_truth"][0],
                   hoRule=pct(hm["agreement rule"]["mean_rel_err"]), hoAudit=pct(hm["divide-and-count audit"]["mean_rel_err"]),
                   hoComp=pct(hm["context + completeness"]["mean_rel_err"]),
                   hoDirLo=pct(min(v["mean_rel_err"] for k, v in hm.items() if k.startswith("direct"))),
                   hoDirHi=pct(max(v["mean_rel_err"] for k, v in hm.items() if k.startswith("direct"))),
                   hoCal=(pct(cal["held_out"]["mean_rel_err"]) if cal and "held_out" in cal else "--"))
        he, ht = hm["context instrument"]["estimates"], HO["truth"]
        num.update(hoOver=sum(e > t for e, t in zip(he, ht)), hoLower=pct(hm["lower bound (N_S)"]["mean_rel_err"]),
                   hoMllm=pct(hm["MLLM context sensor"]["mean_rel_err"]) if "MLLM context sensor" in hm else "--",
                   hoErrLo=pct(min(e / t - 1 for e, t in zip(he, ht))), hoErrHi=pct(max(e / t - 1 for e, t in zip(he, ht))),
                   hoR=f"{hm['context instrument']['r']:.2f}",
                   allCover=SC["bounds_cover_truth"][0] + HO["bounds_cover_truth"][0], allScenes=SC["n_scenes"] + HO["n_scenes"],
                   nFinalLoHo=round(H3["N"] * min(t / e for e, t in zip(he, ht))))
    if SC.get("cross"):          # 2 x 2 control: seen / unseen baseball sources x seen / unseen other-ball sources
        for c in SC["cross"]["cells"]:
            k = "x" + ("U" if c["unseen_baseballs"] else "S") + ("U" if c["unseen_others"] else "S")
            num.update({k + "Err": f"{100 * c['mean_rel_err']:+.0f}", k + "Ps": f"{c['white_marble_pS']:.2f}",
                        k + "Post": f"{c['white_marble_post']:.2f}", k + "Q": f"{c['white_marble_q']:.2f}"})
        num.update(xN=len(SC["cross"]["scenes"]))
    if SC.get("empty_scene"):
        num.update(emptyRule=SC["empty_scene"][0]["agreement_rule"], emptyCtx=round(SC["empty_scene"][0]["context"]))
# ------------------------------------------------------------------ the failure and the fix (Prop. 3)
SE = J(PH + "sensor_eval.json") if os.path.exists(PH + "sensor_eval.json") else None
SCO = J(PH + "scene_calibration_object.json") if os.path.exists(PH + "scene_calibration_object.json") else None
FAM = [("seen", "set A"), ("unseen", "set B"), ("cross", "2\u00d72\ncontrol"), ("dev_small", "small\n(dev)"),
       ("dev_blind", "blind\n(dev)"), ("dev_matched", "matched\n(dev)"), ("test", "set C\n(test)"), ("test_small", "set C,\nsmall"),
       ("test_blind", "set C,\nblind"), ("test_matched", "set C,\nmatched")]


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#b3b3b3")
    ax.tick_params(colors=INK2, length=2, width=0.5)


if SE and SC and SC.get("inflation") and SCO and SCO.get("inflation"):
    fig = plt.figure(figsize=(6.9, 1.95), dpi=400)
    # (a) white marbles & coloured other balls falsely reported as stitched
    ax = fig.add_axes([0.075, 0.25, 0.235, 0.62])
    s_fac = "factorized_r09" if "factorized_r09" in SE else "mask_st_r09"
    conds = [c for c in ("seen sources", "unseen baseballs", "unseen other balls", "both unseen") if c in SE["plain_mc"]["scenes"]]
    for k, (key, col, lab) in enumerate((("plain_mc", ORANGE, "crop verifier"), (s_fac, BLUE, "factorized obj.-only"))):
        v = [100 * SE[key]["scenes"][c]["white, marble pile"]["seen"] for c in conds]
        xs = np.arange(len(conds)) + (k - 0.5) * 0.36
        ax.bar(xs, v, 0.32, color=col, zorder=3, label=lab)
        for x_, v_ in zip(xs, v):
            ax.text(x_, v_ + 1, f"{v_:.0f}", ha="center", va="bottom", fontsize=5.5, color=INK2)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([{"seen sources": "set A", "unseen baseballs": "B base-\nballs", "unseen other balls": "B other\nballs",
                         "both unseen": "both B"}.get(c, c) for c in conds], fontsize=5.5)
    ax.set_ylabel("white marbles reported\nas stitched (%)", color=INK2, labelpad=1)
    ax.set_ylim(0, 42)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=5.3, loc="upper left", labelcolor=INK2, handlelength=1, borderpad=0)
    style(ax)
    fig.text(0.005, 0.95, "(a)", color=INK, fontsize=7, va="top")
    # (b) Prop. 3: predicted against observed inflation, scene by scene
    ax = fig.add_axes([0.38, 0.25, 0.215, 0.62])
    c3_inf = None
    if C3:
        c3_s = [s_ for s_ in C3["scenes"] if s_["truth"] > 0 and not s_.get("jpeg_of") and s_.get("eps_S") is not None]
        c3_inf = dict(predicted=[1.0 / max(1.0 - s_["eps_S"], 0.1) for s_ in c3_s],
                      observed=[s_["stratified"][K0]["N"] / s_["truth"] for s_ in c3_s])
    for inf, col, lab in ((SC["inflation"], ORANGE, "fused (1st)"), (c3_inf or SCO["inflation"], BLUE, "3-model factorized")):
        ax.scatter(inf["predicted"], inf["observed"], s=8, color=col, zorder=3, linewidths=0.35, edgecolors="white", label=lab)
    lim = [0.80, max(max(SC["inflation"]["observed"]), max(SC["inflation"]["predicted"])) + 0.05]
    ax.plot(lim, lim, color="#b3b3b3", linewidth=0.6, zorder=1)
    ax.set_xlim(lim), ax.set_ylim(lim)
    ax.set_xlabel("predicted, 1 / (1 - impurity of S)", color=INK2, labelpad=1)
    ax.set_ylabel("estimate / baseballs present", color=INK2, labelpad=1)
    ax.text(0.04, 0.97, f"r = {SC['inflation']['r']:.2f} ({len(SC['inflation']['eps'])} scenes)", transform=ax.transAxes, ha="left",
            va="top", fontsize=5.3, color=ORANGE)
    ax.grid(color=GRID, linewidth=0.5, zorder=0)
    ax.legend(frameon=False, fontsize=5.2, loc="lower right", bbox_to_anchor=(1.0, 0.0), labelcolor=INK2, handlelength=1, borderpad=0,
              handletextpad=0.2)
    style(ax)
    fig.text(0.32, 0.95, "(b)", color=INK, fontsize=7, va="top")
    # (c) signed error of the count on every scene, by family (including virgin JPEG test)
    ax = fig.add_axes([0.665, 0.25, 0.33, 0.62])
    def errs(H, strat=False, allow_virgin=False):
        out = {}
        for s_ in H["scenes"]:
            g = s_.get("group") or ("unseen" if s_.get("held_out") else "seen")
            if g == "seen_A":
                g = "seen"
            elif g == "unseen_B":
                g = "unseen"
            is_v = g.startswith("virgin")
            if s_["truth"] > 0 and (allow_virgin or not is_v) and (is_v or not s_.get("jpeg_of")):
                n_ = s_["stratified"][K0]["N"] if strat and s_.get("stratified") else s_["N"]
                out.setdefault(g, []).append(100 * (n_ / s_["truth"] - 1))
        return out
    FAM_EXT = FAM + [("virgin_c_jpeg", "virgin C\nJPEG"), ("virgin_d_jpeg", "virgin D\nJPEG")]
    e1 = errs(H3)
    e2 = errs(OBJ, True)
    e3 = errs(C3, True, allow_virgin=True) if C3 else e2
    fams = [(g, lab) for g, lab in FAM_EXT if g in e3]
    for k, (g, lab) in enumerate(fams):
        series = ((e1.get(g, []), ORANGE, -0.22), (e2.get(g, []), "#999999", 0.0), (e3[g], BLUE, 0.22)) if C3 else ((e1.get(g, []), ORANGE, -0.17), (e2[g], BLUE, 0.17))
        for e, col, dx in series:
            if not e:
                continue
            xs_ = np.full(len(e), k + dx) + np.linspace(-0.06, 0.06, len(e)) if len(e) > 1 else [k + dx]
            ax.scatter(xs_, e, s=5.5, color=col, zorder=3, linewidths=0.25, edgecolors="white")
    ax.axhline(0, color="#8a8a8a", linewidth=0.6, zorder=1)
    SHORT = {"seen": "A", "unseen": "B", "cross": "2\u00d72", "dev_small": "sm", "dev_blind": "bl", "dev_matched": "ma",
             "test": "C", "test_small": "sm", "test_blind": "bl", "test_matched": "ma",
             "virgin_c_jpeg": "V-C", "virgin_d_jpeg": "V-D"}
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([SHORT[g] for g, _ in fams], fontsize=4.8)
    kt = [k for k, (g, _) in enumerate(fams) if g.startswith("test")]
    kv = [k for k, (g, _) in enumerate(fams) if g.startswith("virgin")]
    if kt:
        ax.axvspan(min(kt) - 0.5, max(kt) + 0.5, color="#f2f2f2", zorder=0, linewidth=0)
        ax.text((min(kt) + max(kt)) / 2, ax.get_ylim()[1], "set C", ha="center", va="top", fontsize=4.8, color=INK2)
    if kv:
        ax.axvspan(min(kv) - 0.5, max(kv) + 0.5, color="#e3f0fc", zorder=0, linewidth=0)
        ax.text((min(kv) + max(kv)) / 2, ax.get_ylim()[1], "virgin\nJPEG", ha="center", va="top", fontsize=4.6, color=BLUE)
    kd = [k for k, (g, _) in enumerate(fams) if g.startswith("dev")]
    if kd:
        ax.text((min(kd) + max(kd)) / 2, ax.get_ylim()[1], "dev", ha="center", va="top", fontsize=4.8, color=INK2)
    ax.set_xlim(-0.6, len(fams) - 0.4)
    ax.text(0.02, 0.03, "1st calib.", transform=ax.transAxes, fontsize=4.8, color=ORANGE, va="bottom")
    ax.text(0.02, 0.10, "2nd (st only)", transform=ax.transAxes, fontsize=4.8, color="#777777", va="bottom")
    ax.text(0.02, 0.17, "3-model final", transform=ax.transAxes, fontsize=4.8, color=BLUE, va="bottom")
    ax.set_ylabel("error of the count (%)", color=INK2, labelpad=1)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    style(ax)
    fig.text(0.615, 0.95, "(c)", color=INK, fontsize=7, va="top")
    fig.savefig("fig/fix.pdf")
    fig.savefig("fig/fix.png", dpi=300)
    plt.close(fig)

# ------------------------------------------------------------------ second calibration: object-only sensor
GP = {"test": "T", "test_small": "Ts", "test_blind": "Tb", "test_matched": "Tm", "dev_small": "Ds", "dev_blind": "Db", "dev_matched": "Dm"}
if SE:
    wm = lambda k, c: pct(SE[k]["scenes"][c]["white, marble pile"]["seen"])
    stc = lambda k, c: pct(SE[k]["scenes"][c]["stitched"]["seen"])
    num.update(seCropSeen=wm("plain_mc", "seen sources"), seCropBoth=wm("plain_mc", "both unseen"),
               seObjSeen=wm("mask_st_r09", "seen sources"), seObjBoth=wm("mask_st_r09", "both unseen"),
               seCropRec=stc("plain_mc", "both unseen"), seObjRec=stc("mask_st_r09", "both unseen"),
               seCropAucS=f"{SE['plain_mc']['auc']['7-10px']:.2f}", seObjAucS=f"{SE['mask_st_r09']['auc']['7-10px']:.2f}",
               seCropAuc=f"{SE['plain_mc']['auc_all']:.2f}", seObjAuc=f"{SE['mask_st_r09']['auc_all']:.2f}")
    with open("sensor_table.tex", "w") as f:
        f.write("\\newcommand{\\sensorRows}{%\n")
        for k, lab in (("plain_mc", "Crop $\\times$1.2, identity question (pipeline verifier)"),
                       ("plain_st", "Crop $\\times$1.3, stitching question"),
                       ("mask_mc", "Surroundings hidden ($r{=}1.05$), identity question"),
                       ("mask_st", "Surroundings hidden ($r{=}1.05$), stitching question"),
                       ("mask_st448", "\\quad same, 448\\,px input"),
                       ("mask_st_r09", "Masked ($r{=}0.9$), stitching prompt only"),
                       ("factorized_r09", "\\textbf{Masked ($r{=}0.9$), factorized identity $\\times$ stitching (ours)}"),
                       ("q38_st_r09", "\\quad stitching only, Qwen3.8-27B (check, not used)")):
            if k in SE:
                e = SE[k]
                bold = (lambda t: f"\\textbf{{{t}}}") if k == "factorized_r09" else (lambda t: t)
                ob_ = lambda c: pct(e["scenes"][c]["other ball"]["seen"]) if c in e["scenes"] and "other ball" in e["scenes"][c] else "--"
                cells = [f"{e['auc']['7-10px']:.2f}", f"{e['auc_all']:.2f}", stc(k, "both unseen"), wm(k, "seen sources"),
                         wm(k, "unseen baseballs"), wm(k, "unseen other balls"), wm(k, "both unseen"),
                         wm(k, "third set") if "third set" in e["scenes"] else "--",
                         ob_("seen sources"), ob_("unseen other balls"), ob_("third set")]      # coloured balls: set A, B, C
                f.write(lab + " & " + " & ".join([bold(str(c)) for c in cells]) + " \\\\\n")
        f.write("}\n")
    # Compact 6-column x 6-row sensor ablation for the main paper
    with open("sensor_compact_table.tex", "w") as f:
        f.write("\\newcommand{\\sensorCompactRows}{%\n")
        for k, lab in (("plain_mc", "Crop $\\times$1.2, identity (unmasked)"),
                       ("mask_mc", "Masked ($r{=}1.05$), identity"),
                       ("mask_st", "Masked ($r{=}1.05$), stitching"),
                       ("mask_st_r09", "Masked ($r{=}0.9$), stitching only"),
                       ("factorized_r09", "\\rowcolor{oursbg}\\textbf{Masked ($r{=}0.9$), factorized (ours)}"),
                       ("q38_st_r09", "Masked ($r{=}0.9$), 27B (check)")):
            if k in SE:
                e = SE[k]
                bold = (lambda t: f"\\textbf{{{t}}}") if k == "factorized_r09" else (lambda t: t)
                ob_ = lambda c: pct(e["scenes"][c]["other ball"]["seen"]) if c in e["scenes"] and "other ball" in e["scenes"][c] else "--"
                cells = [f"{e['auc']['7-10px']:.2f}", stc(k, "both unseen"),
                         wm(k, "both unseen"), wm(k, "third set"),
                         ob_("unseen other balls"), ob_("third set")]
                f.write(lab + " & " + " & ".join(bold(str(c)) for c in cells) + " \\\\\n")
        f.write("}\n")
if SC and SC.get("inflation"):
    inf = SC["inflation"]
    ep = lambda I, g: pct(np.mean([e for e, gg in zip(I["eps"], I["group"]) if gg in g]))
    # the scenes that existed when Prop. 3 was derived (sources A, B and the 2x2 control), and all scenes
    FIRST = ("seen", "unseen", "cross")
    def infl(I, g):
        k = np.array([gg in g for gg in I["group"]]) if g else np.ones(len(I["group"]), bool)
        pr, ob = np.array(I["predicted"])[k], np.array(I["observed"])[k]
        ad = np.array(I["additive"])[k] if "additive" in I else pr
        return dict(n=int(k.sum()), r=float(np.corrcoef(pr, ob)[0, 1]), before=float(np.abs(ob - 1).mean()),
                    after=float(np.abs(ob / pr - 1).mean()), eps=float(np.mean(np.array(I["eps"])[k])), mx=float(np.max(np.array(I["eps"])[k])),
                    ratio=float(np.mean(ob / pr)), after_add=float(np.abs(ob / ad - 1).mean()))
    i1, ia = infl(inf, FIRST), infl(inf, None)
    num.update(infR=f"{i1['r']:.2f}", infBefore=pct(i1["before"]), infAfter=pct(i1["after"]), infN=i1["n"],
               infRAll=f"{ia['r']:.2f}", infBeforeAll=pct(ia["before"]), infAfterAll=pct(ia["after"]), infNAll=ia["n"],
               infOver=pct(i1["ratio"] - 1), infAfterAdd=pct(i1["after_add"]),
               epsSeen=ep(inf, ("seen",)), epsUnseen=ep(inf, ("unseen",)), epsMax=pct(i1["mx"]))
    if SCO and SCO.get("inflation"):
        io, it = infl(SCO["inflation"], FIRST), infl(SCO["inflation"], ("test", "test_small", "test_blind", "test_matched"))
        num.update(epsObj=f"{100 * io['eps']:.1f}", epsObjMax=pct(io["mx"]))
        if it["n"]:
            num.update(epsObjTest=f"{100 * it['eps']:.1f}", epsObjTestMax=pct(it["mx"]))
    for g, pre in GP.items():
        if g in SC.get("groups", {}):
            m_ = SC["groups"][g]["methods"]
            num.update({f"v{pre}Rel": pct(m_["context instrument"]["mean_rel_err"]), f"v{pre}Bias": f"{m_['context instrument']['bias']:+.0f}",
                        f"v{pre}Rule": pct(m_["agreement rule"]["mean_rel_err"])})
if OBJ:
    st = OBJ["stratified"][K0]
    ks = [v["N"] for v in OBJ["stratified"].values()]
    num.update(oS=round(OBJ["N_S"]), oW=round(OBJ["N_W"]), oLo=round(OBJ["bounds"][0]), oHi=round(OBJ["bounds"][1]),
               oPool=round(OBJ["N"]), oPoolLo=round(OBJ["ci95"][0]), oPoolHi=round(OBJ["ci95"][1]), oLam=f"{OBJ['lam']:.2f}",
               oN=round(st["N"]), oCiLo=round(st["ci95"][0]), oCiHi=round(st["ci95"][1]),
               oULo=round(st["unresolved_interval"][0]), oUHi=round(st["unresolved_interval"][1]),
               oRes=round(st["N_resolved"]), oResN=round(st["n_resolved"]), oUn=round(st["W_unresolved"]),
               oShare=pct(st["share_resolved"]), oEdge=round(st["strata"][0]["size"][1]),
               oKLo=round(min(ks)), oKHi=round(max(ks)), oComp=round(OBJ["N_complete"]),
               oCompLo=round(OBJ["N_complete_ci95"][0]), oCompHi=round(OBJ["N_complete_ci95"][1]),
               oMllm=round(OBJ["mllm_context"]["mllm"]["N"]) if OBJ.get("mllm_context") else "--",
               oPWb=pct(OBJ["piles"]["W_in_baseball_pile"]["called_baseball"]), oPWm=pct(OBJ["piles"]["W_in_marble_pile"]["called_baseball"]))
if SCO:
    M2 = SCO["methods"]
    num.update(oScRel=pct(M2["context instrument"]["mean_rel_err"]), oScBias=f"{M2['context instrument']['bias']:+.1f}",
               oScStrat=pct(M2["context, size-stratified"]["mean_rel_err"]), oScComp=pct(M2["context + completeness"]["mean_rel_err"]),
               oScMllm=pct(M2["MLLM context sensor"]["mean_rel_err"]) if "MLLM context sensor" in M2 else "--",
               oScCover=SCO["bounds_cover_truth"][0])
    if SCO.get("held_out"):
        hm2 = SCO["held_out"]["methods"]
        num.update(oHoRel=pct(hm2["context instrument"]["mean_rel_err"]), oHoStrat=pct(hm2["context, size-stratified"]["mean_rel_err"]),
                   oHoBias=f"{hm2['context instrument']['bias']:+.1f}", oHoCover=SCO["held_out"]["bounds_cover_truth"][0],
                   oHoMllm=pct(hm2["MLLM context sensor"]["mean_rel_err"]) if "MLLM context sensor" in hm2 else "--")
    if SCO.get("cross"):
        num.update(oXMax=pct(max(abs(c["mean_rel_err"]) for c in SCO["cross"]["cells"])))
    cov, tot = SCO["bounds_cover_truth"][0], SCO["bounds_cover_truth"][1]
    for g, pre in GP.items():
        if g in SCO.get("groups", {}):
            G_ = SCO["groups"][g]
            m_ = G_["methods"]
            num.update({f"o{pre}N": G_["n_scenes"], f"o{pre}Rel": pct(m_["context instrument"]["mean_rel_err"]),
                        f"o{pre}Bias": f"{m_['context instrument']['bias']:+.0f}",
                        f"o{pre}Strat": pct(m_["context, size-stratified"]["mean_rel_err"]),
                        f"o{pre}StratBias": f"{m_['context, size-stratified']['bias']:+.0f}",
                        f"o{pre}Cover": G_["bounds_cover_truth"][0], f"o{pre}Lo": round(min(G_["truth"])), f"o{pre}Hi": round(max(G_["truth"])),
                        f"o{pre}Audit": pct(m_["divide-and-count audit"]["mean_rel_err"]),
                        f"o{pre}SCover": G_.get("stratified_interval_covers_truth", ["--"])[0],
                        f"o{pre}SWidth": round(G_.get("stratified_interval_width", 0))})
            cov, tot = cov + G_["bounds_cover_truth"][0], tot + G_["n_scenes"]
    for extra in ("held_out",):
        if SCO.get(extra):
            cov, tot = cov + SCO[extra]["bounds_cover_truth"][0], tot + SCO[extra]["n_scenes"]
    if SCO.get("cross"):
        xs = [c for c in SCO["cross"]["scenes"] if not (c["unseen_baseballs"] and c["unseen_others"])]
        cov, tot = cov + sum(c["bounds"][0] <= c["truth"] <= c["bounds"][1] for c in xs), tot + len(xs)
    num.update(oAllCover=cov, oAllScenes=tot)

# ------------------------------------------------------------------ the image: what is resolved, what is not
if OBJ:
    AMBER = "#e0a800"
    fig = plt.figure(figsize=(3.3, 1.55), dpi=400)
    # (a) tag and probe: share of balls with stitched neighbours that show stitching, by size
    ax = fig.add_axes([0.13, 0.27, 0.34, 0.60])
    keys = ["0-11", "11-14", "14-17", "17-99"]
    labs = ["<11", "11-14", "14-17", "17+"]
    tp_ = OBJ["tag_and_probe"]
    ax.plot(range(4), [100 * tp_[k_]["tagged"][1] for k_ in keys], "-o", color=BLUE, markersize=3, linewidth=1.2, zorder=3)
    ag_ = {}
    for s_ in OBJ.get("scenes", []):
        if not (s_.get("group") or "").startswith("test"):
            for k_, (n_, v_) in s_.get("stitched_seen_by_size", {}).items():
                if n_:
                    ag_.setdefault(k_, []).append((n_, v_))
    if ag_:
        ax.plot(range(4), [100 * sum(n_ * v_ for n_, v_ in ag_[k_]) / sum(n_ for n_, _ in ag_[k_]) for k_ in keys], "-o",
                color=GREY, markersize=3, linewidth=1.2, zorder=2)
        ax.text(-0.2, 112, "scenes: balls that carry stitching", fontsize=5, color=GREY, va="top")
    jp_ = (SE or {}).get("mask_st_r09", {}).get("jpeg")
    if jp_ and all(k_ in jp_ for k_ in keys):
        ax.plot(range(4), [100 * jp_[k_][2] for k_ in keys], "--o", color=GREY, markersize=2.5, linewidth=1.0, zorder=2)
        ax.text(1.75, 57, "the same after\none JPEG pass", fontsize=5, color=GREY, va="top")
    ax.text(1.55, 24, "image: balls with\nstitched neighbours", fontsize=5, color=BLUE, va="top")
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=5.5)
    ax.set_ylim(0, 115); ax.set_xlim(-0.3, 3.3); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("ball size (px)", color=INK2, labelpad=1)
    ax.set_ylabel("stitching seen (%)", color=INK2, labelpad=1)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    style(ax)
    fig.text(0.01, 0.97, "(a)", color=INK, fontsize=7, va="top")
    # (b) the count by size quartile (final 3-model factorized estimator if available)
    ax = fig.add_axes([0.62, 0.27, 0.37, 0.42])
    st_ = (C3 or OBJ)["stratified"][K0]
    for k_, r_ in enumerate(st_["strata"]):
        if r_["lam"] is None:
            segs = [(r_["N_S"], RING_S), (st_["share_resolved"] * r_["N_W"], AMBER), ((1 - st_["share_resolved"]) * r_["N_W"], "#f3e3a6")]
        else:
            segs = [(r_["N_S"], RING_S), (r_["lam"] * r_["N_W"], "#19b5d8"), ((1 - r_["lam"]) * r_["N_W"], "#d9d9d9")]
        y0 = 0
        for v_, c_ in segs:
            ax.bar(k_, v_, 0.62, bottom=y0, color=c_, edgecolor="white", linewidth=0.6, zorder=3)
            y0 += v_
    ax.set_xticks(range(len(st_["strata"])))
    ax.set_xticklabels([f"{r_['size'][0]:.0f}-{r_['size'][1]:.0f}" if k_ else f"<{r_['size'][1]:.0f}" for k_, r_ in enumerate(st_["strata"])], fontsize=5.5)
    ax.set_xlabel("size quartile (px)", color=INK2, labelpad=1)
    ax.set_ylabel("objects", color=INK2, labelpad=1)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    style(ax)
    for y_, (lab_, c_) in zip((0.985, 0.915, 0.845, 0.775), (("stitching seen", RING_S), ("accepted from context", "#0a9bbd"), ("rejected", "#8a8a8a"), ("unresolved: counted / not", "#b8860b"))):
        fig.text(0.635, y_, lab_, fontsize=5, color=c_, va="top")
    fig.text(0.51, 0.97, "(b)", color=INK, fontsize=7, va="top")
    fig.savefig("fig/image.pdf")
    fig.savefig("fig/image.png", dpi=300)
    plt.close(fig)

# one table for every scene family: first, second, and clean 3-model factorized calibration (including virgin JPEG test)
if SC and SCO:
    def fam(S_, g):
        return S_ if g == "seen" else S_.get("held_out") if g == "unseen" else S_.get("groups", {}).get(g)
    cols = [g for g, _ in FAM if fam(SCO, g) and fam(SC, g)]
    C3_MAP = {"seen": "seen_A", "unseen": "unseen_B", "cross": "cross", "dev_small": "dev_small",
              "dev_blind": "dev_blind", "dev_matched": "dev_matched", "test": "test",
              "test_small": "test_small", "test_blind": "test_blind", "test_matched": "test_matched",
              "test_all": "test_c_all", "virgin_c_jpeg": "virgin_c_jpeg", "virgin_d_jpeg": "virgin_d_jpeg",
              "virgin_all": "virgin_all"}
    def c3_direct_err(g):
        vs = [s_ for s_ in C3["scenes"] if (s_.get("group") == g if g != "virgin_all" else (s_.get("group") or "").startswith("virgin"))]
        if not vs or not vs[0].get("direct"):
            return None
        prompts = list(vs[0]["direct"].keys())
        return min(float(np.mean([abs(s_["direct"][p][0] - s_["truth"]) / s_["truth"] for s_ in vs])) for p in prompts)
    def cell(S_, g, key, bold=False):
        if g.startswith("virgin"):
            if not C3:
                return "--"
            fs = C3["family_summary"][C3_MAP[g]]
            if key == "direct":
                v = c3_direct_err(g)
                t = f"{pct(v)}" if v is not None else "--"
            elif key == "divide-and-count audit":
                t = f"{pct(fs['audit_rel_err'])}" if fs.get("audit_rel_err") is not None else "--"
            elif key == "c3_pooled":
                t = f"{pct(fs['pooled_rel_err'])}"
            elif key == "c3_strat":
                t = f"{pct(fs['strat_rel_err'])}"
            else:
                t = "--"
            return f"\\textbf{{{t}}}" if bold and t != "--" else t
        if key in ("c3_pooled", "c3_strat"):
            if not C3:
                return "--"
            fs = C3["family_summary"][C3_MAP[g]]
            t = f"{pct(fs['pooled_rel_err'] if key == 'c3_pooled' else fs['strat_rel_err'])}"
            return f"\\textbf{{{t}}}" if bold else t
        F_ = fam(S_, g)
        if key == "direct":
            v = [m_["mean_rel_err"] for k_, m_ in F_["methods"].items() if k_.startswith("direct")]
            t = f"{pct(min(v))}" if v else "--"
        elif key == "countgd":
            v = [m_["mean_rel_err"] for k_, m_ in F_["methods"].items() if k_.startswith("CountGD")]
            t = f"{pct(min(v))}" if v else "--"
        else:
            t = f"{pct(F_['methods'][key]['mean_rel_err'])}" if key in F_["methods"] else "--"
        return f"\\textbf{{{t}}}" if bold else t
    rows_ = [("Direct question, best MLLM", SC, "direct", False),
             ("CountGD++, best of four settings", SC, "countgd", False),
             ("Uncalibrated 10-model ensemble", SC, "agreement rule", False),
             ("Divide-and-count audit (Qwen3-VL tiles)", SC, "divide-and-count audit", False),
             ("Unmasked fused cues (10-model, calibrated)", SC, "context instrument", False),
             ("Single-prompt masked sensor (10-model, strata)", SCO, "context, size-stratified", False),
             ("3-model + factorized sensor, pooled over sizes", C3, "c3_pooled", False),
             ("\\rowcolor{oursbg}\\textbf{3-model + factorized sensor, size strata (ours)}", C3, "c3_strat", True)]
    TFc = [g for g in cols if g.startswith("test")]
    nTc = sum(fam(SCO, g)["n_scenes"] for g in TFc)
    vcols = ["virgin_c_jpeg", "virgin_d_jpeg", "virgin_all"] if C3 and "virgin_all" in C3.get("family_summary", {}) else []
    def allcell(S_, key, bold=False):
        if key in ("c3_pooled", "c3_strat"):
            fs = C3["family_summary"]["test_c_all"]
            t = f"{pct(fs['pooled_rel_err'] if key == 'c3_pooled' else fs['strat_rel_err'])}"
            return f"\\textbf{{{t}}}" if bold else t
        w = lambda k_: sum(fam(S_, g)["n_scenes"] * fam(S_, g)["methods"][k_]["mean_rel_err"] for g in TFc) / nTc
        if key in ("direct", "countgd"):
            ks = [k_ for k_ in fam(S_, TFc[0])["methods"] if k_.startswith("direct" if key == "direct" else "CountGD")
                  and all(k_ in fam(S_, g)["methods"] for g in TFc)]
            t = pct(min(w(k_) for k_ in ks))
        else:
            t = pct(w(key))
        return f"\\textbf{{{t}}}" if bold else str(t)
    VHEAD = {"virgin_c_jpeg": "\\shortstack{V-C\\\\JPEG}", "virgin_d_jpeg": "\\shortstack{V-D\\\\JPEG}",
             "virgin_all": "\\shortstack{Virgin\\\\all}"}
    with open("fix_table.tex", "w") as f:
        f.write("\\newcommand{\\fixCols}{" + "".join("c" for _ in cols) + ("c" if TFc else "") + "".join("c" for _ in vcols) + "}\n")
        f.write("\\newcommand{\\fixN}{" + " & ".join([str(fam(SCO, g)["n_scenes"]) for g in cols]
                                                     + ([str(nTc)] if TFc else [])
                                                     + [str(C3["family_summary"][C3_MAP[g]]["n"]) for g in vcols]) + "}\n")
        f.write("\\newcommand{\\fixHead}{" + " & ".join(["\\shortstack{" + dict(FAM)[g].replace("\n", "\\\\").replace("\u00d7", "$\\times$") + "}" for g in cols]
                                                        + (["\\shortstack{set C,\\\\all}"] if TFc else [])
                                                        + [VHEAD[g] for g in vcols]) + "}\n")
        f.write("\\newcommand{\\fixRows}{%\n")
        for lab, S_, key, bold in rows_:
            vals = [cell(S_, g, key, bold) for g in cols] + ([allcell(S_, key, bold)] if TFc else []) + [cell(S_, g, key, bold) for g in vcols]
            f.write(lab + " & " + " & ".join(vals) + " \\\\\n")
        cov_vals = ([f"{C3['family_summary'][C3_MAP[g]]['bounds_cover'][0]}/{C3['family_summary'][C3_MAP[g]]['bounds_cover'][1]}" for g in cols]
                    + ([f"{C3['family_summary']['test_c_all']['bounds_cover'][0]}/{C3['family_summary']['test_c_all']['bounds_cover'][1]}"] if TFc else [])
                    + [f"{C3['family_summary'][C3_MAP[g]]['bounds_cover'][0]}/{C3['family_summary'][C3_MAP[g]]['bounds_cover'][1]}" for g in vcols]) if C3 else (
                   [f"{fam(SCO, g)['bounds_cover_truth'][0]}/{fam(SCO, g)['bounds_cover_truth'][1]}" for g in cols]
                    + ([f"{sum(fam(SCO, g)['bounds_cover_truth'][0] for g in TFc)}/{nTc}"] if TFc else []))
        f.write("Bounds (Prop.~1) contain truth & " + " & ".join(cov_vals) + " \\\\\n")
        f.write("}\n")
    num.update(fixNcol=len(cols) + (1 if TFc else 0) + len(vcols))
    # clean 6-column summary table for the main paper (full 14-column breakdown moves to Supplementary)
    if C3:
        DEVc = [g for g in cols if not g.startswith("test")]
        nDc = sum(fam(SCO, g)["n_scenes"] for g in DEVc)
        def grp_val(S_, grp_cols, n_tot, key):
            if key in ("c3_pooled", "c3_strat"):
                fk = "dev_all" if grp_cols is DEVc else "test_c_all"
                fs = C3["family_summary"][fk]
                return fs["pooled_rel_err"] if key == "c3_pooled" else fs["strat_rel_err"]
            w = lambda k_: sum(fam(S_, g)["n_scenes"] * fam(S_, g)["methods"][k_]["mean_rel_err"] for g in grp_cols) / n_tot
            if key in ("direct", "countgd"):
                ks = [k_ for k_ in fam(S_, grp_cols[0])["methods"] if k_.startswith("direct" if key == "direct" else "CountGD")
                      and all(k_ in fam(S_, g)["methods"] for g in grp_cols)]
                return min(w(k_) for k_ in ks)
            return w(key)
        def one_val(S_, g, key):
            if g.startswith("virgin"):
                fs = C3["family_summary"][C3_MAP[g]]
                if key == "direct":
                    return c3_direct_err(g)
                if key == "divide-and-count audit":
                    return fs.get("audit_rel_err")
                if key == "c3_pooled":
                    return fs["pooled_rel_err"]
                if key == "c3_strat":
                    return fs["strat_rel_err"]
                return None
            if key in ("c3_pooled", "c3_strat"):
                fs = C3["family_summary"][C3_MAP[g]]
                return fs["pooled_rel_err"] if key == "c3_pooled" else fs["strat_rel_err"]
            F_ = fam(S_, g)
            if key == "direct":
                return min(m_["mean_rel_err"] for k_, m_ in F_["methods"].items() if k_.startswith("direct"))
            if key == "countgd":
                return min(m_["mean_rel_err"] for k_, m_ in F_["methods"].items() if k_.startswith("CountGD"))
            return F_["methods"][key]["mean_rel_err"] if key in F_["methods"] else None
        fmt1 = lambda v, b: "--" if v is None else (f"\\textbf{{{100*v:.1f}}}" if b else f"{100*v:.1f}")
        with open("fix_summary_table.tex", "w") as f:
            f.write("\\newcommand{\\fixSummaryRows}{%\n")
            for lab, S_, key, bold in rows_:
                vs = [grp_val(S_, DEVc, nDc, key), one_val(S_, "unseen", key), grp_val(S_, TFc, nTc, key),
                      one_val(S_, "virgin_all", key)]
                f.write(lab + " & " + " & ".join(fmt1(v, bold) for v in vs) + " \\\\\n")
            f.write("\\midrule\n")
            cov_s = [f"{C3['family_summary'][k]['bounds_cover'][0]}/{C3['family_summary'][k]['bounds_cover'][1]}"
                     for k in ("dev_all", "unseen_B", "test_c_all", "virgin_all")]
            f.write("Bounds (Prop.~1) contain truth & " + " & ".join(cov_s) + " \\\\\n")
            f.write("}\n")

if SE:
    if "third set" in SE["mask_st_r09"]["scenes"]:
        num.update(seObjC=wm("mask_st_r09", "third set"), seCropC=wm("plain_mc", "third set"),
                   seObjRecC=stc("mask_st_r09", "third set"))
    num.update(seQOnlyBoth=wm("plain_st", "both unseen"), seMOnlyBoth=wm("mask_mc", "both unseen"),
               seObjMax=max(wm("mask_st_r09", c) for c in SE["mask_st_r09"]["scenes"]))
if OBJ:
    sd = OBJ["size_dependence"]
    sb = sd["stitched_share_by_size"]
    small = [v for k_, v in sb.items() if float(k_.split("-")[1]) <= OBJ["stratified"][K0]["strata"][0]["size"][1] + 0.5]
    num.update(sdA=pct(sb["17-99"][1]), sdB=pct(sb["11-14"][1]), sdCn=sum(v[0] for v in small),
               sdC=round(sum(v[0] * v[1] for v in small)), sdTv=f"{sd['tv_small_vs_large']:.2f}",
               sdP=(f"{sd['permutation_p']:.3f}" if sd["permutation_p"] >= 0.001 else "<0.001"),
               oCompFac=pct(OBJ["completeness_factor"] - 1),
               oAnnS=int((cat2[top2] == 0).sum()), oAnnC=int((cat2[top2] == 1).sum()), oAnnU=int((cat2[top2] == 2).sum()),
               oAnnN=int(len(top2)), oAnnRes=n_res2, oAnnUS=int(((cat2[top2] == 0) & unres[top2]).sum()),
               oAnnUc=int(round(float(w2[top2][cat2[top2] == 2].sum()))), oSeen=int(((P2[:, 0] >= 0.5) & ~fx0).sum()))
    # what the reported number rests on: strata, intervals, kernel sweep, over-identification
    stK = OBJ["stratified"]
    num.update(oUCiLo=round(stK[K0]["unresolved_interval_ci95"][0]), oUCiHi=round(stK[K0]["unresolved_interval_ci95"][1]),
               oNear=round(stK[K0]["N_nearest"]), oLowS=f"{stK[K0]['strata'][0]['N_S']:.1f}",
               oSwLo=round(min(v["N"] for v in OBJ["sweep"].values())), oSwHi=round(max(v["N"] for v in OBJ["sweep"].values())),
               oPOver=f"{OBJ['overid_p']:.3f}", oOverK=sum(v["p_overid"] < 0.001 for v in OBJ["sweep"].values()),
               oOverN=len(OBJ["sweep"]))
    # the same checks for the final (stratified) estimate: kernel sweep, test inside strata, spike recovery, coverage
    ps_ = [r_["p_overid"] for r_ in stK[K0]["strata"] if r_.get("p_overid") is not None]
    d1, d2 = H3["differential"], OBJ["differential"]
    if "N_strat" in next(iter(OBJ["sweep"].values())):
        num.update(oSsLo=round(min(v["N_strat"] for v in OBJ["sweep"].values())), oSsHi=round(max(v["N_strat"] for v in OBJ["sweep"].values())))
    if ps_:
        num.update(oPStratLo=f"{min(ps_):.2f}", oPStratHi=f"{max(ps_):.2f}")
    num.update(ctxFreeBias=f"{d1['free_context_vs_baseballs']['bias']:+.0f}", ctxFreeMae=round(d1["free_context_vs_baseballs"]["mae"]),
               oLbMae=round(d2["free_lower_vs_baseballs"]["mae"]), oLbBias=f"{d2['free_lower_vs_baseballs']['bias']:+.0f}",
               oCtxFreeBias=f"{d2['free_context_vs_baseballs']['bias']:+.0f}", oCtxFreeMae=round(d2["free_context_vs_baseballs"]["mae"]))
    if d2.get("free_stratified_vs_baseballs"):
        num.update(oStFreeBias=f"{d2['free_stratified_vs_baseballs']['bias']:+.0f}", oStFreeMae=round(d2["free_stratified_vs_baseballs"]["mae"]),
                   oStPileBias=f"{d2['piles_stratified_vs_truth']['bias']:+.0f}", oStPileMae=round(d2["piles_stratified_vs_truth"]["mae"]),
                   oCtxPileMae=round(d2["piles_context_vs_truth"]["mae"]))
    un_s = [s_ for s_ in OBJ.get("scenes", []) if s_["truth"] > 0 and s_.get("stratified") and s_["stratified"][K0]["W_unresolved"] > 0]
    if un_s:
        e_ = [s_["stratified"][K0]["N"] / s_["truth"] - 1 for s_ in un_s]
        num.update(unN=len(un_s), unCover=sum(s_["stratified"][K0]["lo"] <= s_["truth"] <= s_["stratified"][K0]["hi"] for s_ in un_s),
                   unErr=pct(np.mean(np.abs(e_))), unMin=f"{100 * min(e_):+.0f}", unMax=f"{100 * max(e_):+.0f}")
    for K_ in ("2", "3", "4", "5"):
        nm = {"2": "B", "3": "C", "4": "D", "5": "E"}[K_]
        num.update({f"kN{nm}": round(stK[K_]["N"]), f"kUn{nm}": round(stK[K_]["W_unresolved"]),
                    f"kLam{nm}": "--" if stK[K_]["strata"][0]["lam"] is None else f"{stK[K_]['strata'][0]['lam']:.2f}"})
    if OBJ.get("scenes"):
        def kerr(sel, key):
            v = [abs((s_["N"] if key == "pooled" else s_["stratified"][key]["N"]) - s_["truth"]) / s_["truth"] for s_ in OBJ["scenes"]
                 if s_["truth"] > 0 and not s_.get("jpeg_of") and sel(s_.get("group") or "") and s_.get("stratified")]
            return pct(np.mean(v)) if v else "--"
        for key, nm in (("pooled", "P"), ("2", "B"), ("3", "C"), ("4", "D"), ("5", "E")):
            num.update({f"kDev{nm}": kerr(lambda g: not g.startswith("test"), key), f"kTest{nm}": kerr(lambda g: g.startswith("test"), key)})
    ds_ = [s_ for s_ in OBJ.get("scenes", []) if s_.get("group") == "dev_small" and s_.get("stratified")]
    du_ = [s_ for s_ in ds_ if s_["stratified"][K0]["W_unresolved"] > 0]
    if ds_:          # small development scenes: what the imputation of an unresolved stratum does when the truth is known
        num.update(dsN=len(ds_), dsUnN=len(du_),
                   dsUnErr="--" if not du_ else f"{100 * np.mean([s_['stratified'][K0]['N'] / s_['truth'] - 1 for s_ in du_]):+.0f}",
                   dsUnPool="--" if not du_ else f"{100 * np.mean([s_['N'] / s_['truth'] - 1 for s_ in du_]):+.0f}")
    if OBJ.get("larger_sensor") and OBJ["larger_sensor"].get("same_strata"):
        ss_ = OBJ["larger_sensor"]["same_strata"]
        num.update(lsNSame=round(ss_["N"]), lsSameLo=round(ss_["interval"][0]), lsSameHi=round(ss_["interval"][1]),
                   lsLowS=f"{OBJ['larger_sensor']['lowest_stratum']['N_S']:.1f}", lsLowLam=f"{OBJ['larger_sensor']['lowest_stratum']['lam']:.2f}")
    if os.path.exists(O + "scores/ctx_q3vl.json"):       # the MLLM context sensor goes blind with size as well
        Cx = J(O + "scores/ctx_q3vl.json")
        look = {tuple(np.round(b_, 1)): s_ for b_, s_ in zip(Cx["boxes"], Cx["score"])}
        cs = np.array([look.get(tuple(np.round(b_, 1)), np.nan) for b_ in np.round(B2, 2)])
        sd2 = (B2[:, 2:] - B2[:, :2]).max(1)
        fx2 = np.array(ob2["fixed"])
        st_ = (P2[:, 0] >= 0.5) & ~fx2
        num.update(mcBig=pct(np.nanmean(cs[st_ & (sd2 >= 14)] >= 0.5)), mcSmall=pct(np.nanmean(cs[st_ & (sd2 < 14)] >= 0.5)),
                   mcSmallN=int((st_ & (sd2 < 14)).sum()), mcUn=pct(np.nanmean(cs[unres & ~st_ & ~fx2] >= 0.5)),
                   mcO=pct(np.nanmean(cs[fx2] >= 0.5)))
    tp_ = OBJ["tag_and_probe"]
    num.update(tpA=pct(tp_["17-99"]["tagged"][1]), tpB=pct(tp_["14-17"]["tagged"][1]), tpC=pct(tp_["11-14"]["tagged"][1]),
               tpD=pct(tp_["0-11"]["tagged"][1]), tpDn=tp_["0-11"]["tagged"][0],
               tpDk=int(round(tp_["0-11"]["tagged"][0] * tp_["0-11"]["tagged"][1])))
    num.update(saTMiss=f"{np.mean([s_['truth'] - s_['n_baseball_objects'] for s_ in OBJ['scenes'] if (s_.get('group') or '').startswith('test')]):.0f}")
    agg = {}
    for s_ in OBJ.get("scenes", []):
        if not (s_.get("group") or "").startswith("test"):       # development scenes only
            for k_, (n_, v_) in s_.get("stitched_seen_by_size", {}).items():
                if n_:
                    agg.setdefault(k_, []).append((n_, v_))
    if agg:
        rec = {k_: sum(n_ * v_ for n_, v_ in v) / sum(n_ for n_, _ in v) for k_, v in agg.items()}
        num.update(srA=pct(rec["17-99"]), srB=pct(rec["14-17"]), srC=pct(rec["11-14"]), srD=pct(rec["0-11"]))
    # natural balls on which all three crops of the pipeline's verifier are sure, but the object-only sensor sees no stitching
    vmin = np.min([np.array(J(O + f"scores/q3vl_mc_c{c}.json")["score"])[np.array(ob2["pool_index"])] for c in ("1.2", "1.6", "2.4")], 0)
    num.update(nSensMiss=int(((vmin >= 0.9) & (P2[:, 0] < 0.5) & ~np.array(ob2["fixed"])).sum()),
               nSensBoth=int(((vmin >= 0.9) & ~np.array(ob2["fixed"])).sum()))
    nsr = len(OBJ["scenes"]) if OBJ.get("scenes") else 0
    num.update(nSceneRuns=nsr, nRuns=16 + nsr + 4, nGpuH=int(round((16 + nsr + 4) * 1.7, -1)))
    # how often the over-identification test rejects on scenes (first calibration), good estimates included
    sc1 = [s_ for s_ in H3.get("scenes", []) if s_["truth"] > 0 and not s_.get("jpeg_of")]
    good = [s_ for s_ in sc1 if not s_.get("group") and not s_.get("held_out") and abs(s_["N"] - s_["truth"]) / s_["truth"] < 0.1]
    num.update(ovRej=sum(s_["overid_p"] < 0.05 for s_ in sc1), ovN=len(sc1),
               ovGoodRej=sum(s_["overid_p"] < 0.05 for s_ in good), ovGood=len(good))
if SCO:
    tg = [SCO["groups"][g] for g in ("test", "test_small", "test_blind", "test_matched") if g in SCO.get("groups", {})]
    if SCO.get("strata_selection"):
        ss = SCO["strata_selection"]["mean_rel_err"]
        num.update(selN=SCO["strata_selection"]["n_scenes"], selP=pct(ss["pooled"]), selB=pct(ss["2"]), selC=pct(ss["3"]),
                   selD=pct(ss["4"]), selE=pct(ss["5"]))
    dg = [g_ for k_, g_ in SCO.get("groups", {}).items() if k_.startswith("dev_")]
    if dg:
        num.update(nDevScenes=sum(g_["n_scenes"] for g_ in dg))
    if tg:
        num.update(oTestScenes=sum(g_["n_scenes"] for g_ in tg), oTestCover=sum(g_["bounds_cover_truth"][0] for g_ in tg))
for nm, key in (("cgWhole", "whole"), ("cgTiled", "tiled"), ("cgNeg", "tiled_neg"), ("cgNegB", "tiled192_neg")):
    if os.path.exists(O + f"b1_countgd_{key}.json"):
        num[nm] = J(O + f"b1_countgd_{key}.json")["count"]
if SC:
    cgm = [m_["mean_rel_err"] for k_, m_ in SC["methods"].items() if k_.startswith("CountGD")]
    if cgm:
        num.update(cgScRel=pct(min(cgm)))
# ---- robustness checks that do not enter the estimate ----------------------------------------------
if OBJ and OBJ.get("larger_sensor"):
    ls = OBJ["larger_sensor"]
    num.update(lsSeen=ls["seen"], lsBoth=ls["seen_by_both"], lsAgree=pct(ls["agree"]), lsN=round(ls["N"]), lsPool=round(ls["pooled_N"]),
               lsUnSeen=ls["seen_among_unresolved"][0], lsUnN=ls["seen_among_unresolved"][1])
if SE:      # false stitching on balls of other colours (never used to choose the sensor: the veto removes most of them)
    ob2_ = lambda k, c: pct(SE[k]["scenes"][c]["other ball"]["seen"])
    if "third set" in SE["mask_st_r09"]["scenes"]:
        num.update(seObjOthA=ob2_("mask_st_r09", "seen sources"), seObjOthB=ob2_("mask_st_r09", "unseen other balls"),
                   seObjOthC=ob2_("mask_st_r09", "third set"), seCropOthC=ob2_("plain_mc", "third set"),
                   seCropOthB=ob2_("plain_mc", "unseen other balls"))
        if "q38_st_r09" in SE:
            num.update(lsOthC=ob2_("q38_st_r09", "third set"), lsOthB=ob2_("q38_st_r09", "unseen other balls"))
if SE and "q38_st_r09" in SE:
    num.update(lsAucS=f"{SE['q38_st_r09']['auc']['7-10px']:.2f}", lsRec=stc("q38_st_r09", "both unseen"),
               lsFalse=max(wm("q38_st_r09", c) for c in SE["q38_st_r09"]["scenes"]))
for key, pre in (("mask_st_r09", "jp"), ("q38_st_r09", "jl")):      # stitching seen before / after one JPEG pass, by size
    jp_ = (SE or {}).get(key, {}).get("jpeg")
    if jp_:
        for k_, nm in (("17-99", "A"), ("14-17", "B"), ("11-14", "C"), ("0-11", "D")):
            if k_ in jp_:
                num.update({f"{pre}Png{nm}": pct(jp_[k_][1]), f"{pre}{nm}": pct(jp_[k_][2])})
        num.update({f"{pre}Plain": pct(jp_["plain"][2])})
if os.path.exists(O + "h4_red_witness.json"):
    WT = J(O + "h4_red_witness.json")
    wa, wc = WT["scenes"]["sets A, B"], WT["scenes"].get("third set")
    fa = lambda e: pct(max(e["png"]["all"][c][1] for c in ("plain, baseball pile", "plain, marble pile")))
    wi = WT["image"]["all"]
    num.update(wtAuc=f"{WT['phantoms']['auc']:.2f}", wtHit=pct(wa["png"]["all"]["stitched"][1]), wtHitJ=pct(wa["jpeg"]["all"]["stitched"][1]),
               wtFa=fa(wa), wtS=pct(wi["stitching seen"][1]), wtAcc=pct(wi["plain, accepted from context"][1]),
               wtRej=pct(wi["plain, rejected by context"][1]), wtUn=pct(wi["plain, unresolved"][1]),
               wtP=f"{WT['image']['accepted_vs_rejected_fisher_p']:.2f}")
    if wc:
        num.update(wtFaC=fa(wc))
if SCO and SCO.get("jpeg_pairs"):
    jq = SCO["jpeg_pairs"]
    m_ = jq["mean_rel_err"]
    num.update(jqN=jq["n"], jqStratO=pct(m_["stratified"]["original"]), jqStratJ=pct(m_["stratified"]["jpeg"]),
               jqPoolO=pct(m_["pooled"]["original"]), jqPoolJ=pct(m_["pooled"]["jpeg"]),
               jqRuleO=pct(m_["agreement_rule"]["original"]), jqRuleJ=pct(m_["agreement_rule"]["jpeg"]),
               jqSeen=pct(jq["stitched_seen_ratio"]), jqCover=jq["interval_covers"][0])
    un_ = [p_ for p_ in jq["pairs"] if p_["unresolved_W"][1] > 0]            # copies in which a stratum became unresolved
    num.update(jqUnJ=len(un_), jqUnO=sum(p_["unresolved_W"][0] > 0 for p_ in jq["pairs"]),
               jqUnCover=sum(p_["interval_jpeg"][0] <= p_["truth"] <= p_["interval_jpeg"][1] for p_ in un_))
# ---- the third-set test as a whole (scene-weighted over its four families) --------------------------
if SC and SCO:
    TF = [g for g in ("test", "test_small", "test_blind", "test_matched") if g in SCO.get("groups", {}) and g in SC.get("groups", {})]
    if TF:
        nT = sum(SCO["groups"][g]["n_scenes"] for g in TF)
        def tall(S_, key):                       # one method over all test scenes
            return sum(S_["groups"][g]["n_scenes"] * S_["groups"][g]["methods"][key]["mean_rel_err"] for g in TF) / nT
        def tbest(S_, prefix):                   # the best single setting over all test scenes, chosen with the truth
            keys = [k_ for k_ in S_["groups"][TF[0]]["methods"] if k_.startswith(prefix) and all(k_ in S_["groups"][g]["methods"] for g in TF)]
            return min(tall(S_, k_) for k_ in keys)
        bias = sum(SCO["groups"][g]["n_scenes"] * SCO["groups"][g]["methods"]["context, size-stratified"]["bias"] for g in TF) / nT
        num.update(tAllN=nT, tAllStrat=pct(tall(SCO, "context, size-stratified")), tAllPool=pct(tall(SCO, "context instrument")),
                   tAllFirst=pct(tall(SC, "context instrument")), tAllRule=pct(tall(SC, "agreement rule")),
                   tAllAudit=pct(tall(SC, "divide-and-count audit")), tAllDirect=pct(tbest(SC, "direct")),
                   tAllCgd=pct(tbest(SC, "CountGD")), tAllBias=f"{bias:+.0f}")
        if OBJ:
            num.update(tAllBalls=int(round(OBJ["stratified"][K0]["N"] * tall(SCO, "context, size-stratified"), -1)))
# ---- post-hoc audit of the test: which source balls carry the error (ph15_source_audit.py) ---------
if os.path.exists(PH + "source_audit.json"):
    SA = J(PH + "source_audit.json")
    ts, dv = SA["third_set"], SA["development"]
    src = {r["source"]: r for r in SA["sources"]}
    dC = [r for r in SA["sources"] if r["source"] in SA["disputed"] and r["set"] == "C"]
    num.update(saT=pct(ts["as evaluated"]["stratified"]), saTOut=pct(ts["left out"]["stratified"]), saTRel=pct(ts["relabelled"]["stratified"]),
               saTBias=f"{ts['as evaluated']['bias']:+.0f}", saTBiasOut=f"{ts['left out']['bias']:+.0f}",
               saD=pct(dv["as evaluated"]["stratified"]), saDOut=pct(dv["left out"]["stratified"]), saDRel=pct(dv["relabelled"]["stratified"]),
               saDN=dv["n_scenes"], saVetoT=pct(ts["decoys_not_vetoed"][0] / ts["decoys_not_vetoed"][1]),
               saVetoD=pct(dv["decoys_not_vetoed"][0] / dv["decoys_not_vetoed"][1]),
               saFalse=round(ts["false_S_mass"] / ts["n_scenes"], 1), saFalseD=round(dv["false_S_mass"] / dv["n_scenes"], 1),
               saOnDisp=pct(ts["false_S_mass_on_disputed"] / ts["false_S_mass"]),
               saNDisp=len(SA["disputed"]), saNDispC=len(dC), saNSrc=len(SA["sources"]),
               saTVeto=pct(ts["oracle veto"]["stratified"]), saDVeto=pct(dv["oracle veto"]["stratified"]),
               saTPure=pct(ts["oracle pure S"]["stratified"]), saDPure=pct(dv["oracle pure S"]["stratified"]),
               saTBiasVeto=f"{ts['oracle veto']['bias']:+.0f}", saTBiasPure=f"{ts['oracle pure S']['bias']:+.0f}",
               saTBiasRel=f"{ts['relabelled']['bias']:+.0f}")
    if "larger sensor" in ts and "larger sensor" in dv:
        num.update(saTBig=pct(ts["larger sensor"]["stratified"]), saDBig=pct(dv["larger sensor"]["stratified"]),
                   saTBigVeto=pct(ts["larger sensor, oracle veto"]["stratified"]))

    for r in SA["sources"]:
        if r["source"] in SA["disputed"]:
            nm = {200: "A", 281: "B", 379: "C", 549: "D"}.get(r["source"])
            if nm:
                num.update({f"saSrc{nm}": r["source"], f"saOwn{nm}": f"{r['sensor_on_original']:.2f}",
                            f"saBig{nm}": "--" if r["larger_sensor_on_original"] is None else f"{r['larger_sensor_on_original']:.2f}",
                            f"saSeen{nm}": r["stitching_seen"], f"saFound{nm}": r["found"], f"saFree{nm}": r["not_vetoed"]})
    if SA.get("image"):
        im_ = SA["image"]
        num.update(saImgSeen=im_["stitching_seen"], saImgBoth=im_["both_raters_baseball"], saImgNot=im_["both_raters_not_baseball"],
                   saImgN=round(im_["N_if_those_are_plain"]), saImgLo=round(im_["range_if_plain"][0]), saImgHi=round(im_["range_if_plain"][1]))
    # figure: the twelve other-ball sources of the third set, as they appear in the illustration
    pool_ = np.asarray(J(O + "pool.json")["boxes"], float)
    rows_c = sorted([r for r in SA["sources"] if r["set"] == "C"], key=lambda r: -(r["stitching_seen"] / max(r["found"], 1)))
    if rows_c:
        n_ = len(rows_c)
        fig = plt.figure(figsize=(6.9, 1.6), dpi=400)
        L_ = 0.165
        w_ = (0.997 - L_) / n_
        for k, r in enumerate(rows_c):
            b = pool_[r["source"]]
            cx, cy, h = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
            disp = r["source"] in SA["disputed"]
            for row, (zoom, y0, hh) in enumerate(((0.75, 0.635, 0.35), (2.4, 0.265, 0.35))):
                ax = fig.add_axes([L_ + k * w_ + 0.004, y0, w_ - 0.008, hh])
                ax.imshow(img.crop((cx - zoom * h, cy - zoom * h, cx + zoom * h, cy + zoom * h)).resize((160, 160), Image.LANCZOS))
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(RING_S if disp else "#b3b3b3")
                    sp.set_linewidth(1.4 if disp else 0.4)
                if row == 1:        # where the tight crop sits in the wider one
                    c0 = 80 * (1 - 0.75 / zoom)
                    ax.add_patch(plt.Rectangle((c0, c0), 160 - 2 * c0, 160 - 2 * c0, fill=False, edgecolor="white", linewidth=0.5))
            fig.text(L_ + (k + 0.5) * w_, 0.235, f"{r['sensor_on_original']:.2f}\n{pct(r['not_vetoed'] / max(r['found'], 1))}%\n"
                     f"{pct(r['stitching_seen'] / max(r['found'], 1))}%", ha="center", va="top", fontsize=5.5, color=INK, linespacing=1.25)
        fig.text(L_ - 0.008, 0.235, "sensor on the source\ncopies passing the veto\ncopies with stitching seen", ha="right", va="top",
                 fontsize=5.5, color=INK2, linespacing=1.25)
        fig.text(L_ - 0.008, 0.81, "source ball", ha="right", va="center", fontsize=5.5, color=INK2)
        fig.text(L_ - 0.008, 0.44, "where it lies", ha="right", va="center", fontsize=5.5, color=INK2)
        fig.savefig("fig/sources.pdf")
        fig.savefig("fig/sources.png", dpi=300)
        plt.close(fig)
# ---- clean 3-model + factorized object-only calibration (h5_clean3/8/standalone) --------------------
if SE and "factorized_r09" in SE:
    fe = SE["factorized_r09"]
    ob_f = lambda c: pct(fe["scenes"][c]["other ball"]["seen"])
    wm_f = lambda c: pct(fe["scenes"][c]["white, marble pile"]["seen"])
    num.update(seFacAucS=f"{fe['auc']['7-10px']:.2f}", seFacAuc=f"{fe['auc_all']:.2f}",
               seFacRec=pct(fe["scenes"]["both unseen"]["stitched"]["seen"]),
               seFacRecC=pct(fe["scenes"]["third set"]["stitched"]["seen"]),
               seFacWmMax=max(wm_f(c) for c in fe["scenes"]),
               seFacWmC=wm_f("third set"),
               seFacOthA=ob_f("seen sources"), seFacOthB=ob_f("unseen other balls"), seFacOthC=ob_f("third set"),
               seFacDecMean=f"{fe['mean']['decoy']:.3f}", seFacBlkMean=f"{fe['mean']['blank']:.3f}")
if C3:
    st3 = C3["stratified"][K0]
    fs3 = C3["family_summary"]
    ks3 = [v["N"] for v in C3["stratified"].values()]
    ps3_ = [r_["p_overid"] for r_ in st3["strata"] if r_.get("p_overid") is not None]
    num.update(
        cNObj=C3["n_objects"], cNFix=C3["n_fixed_O"], cNS=round(C3["N_S"]), cNW=round(C3["N_W"]),
        cLo=round(C3["bounds"][0]), cHi=round(C3["bounds"][1]),
        cPool=round(C3["N"]), cPoolLo=round(C3["ci95"][0]), cPoolHi=round(C3["ci95"][1]), cLam=f"{C3['lam']:.2f}",
        cN=round(st3["N"]), cCiLo=round(st3["ci95"][0]), cCiHi=round(st3["ci95"][1]),
        cULo=round(st3["unresolved_interval"][0]), cUHi=round(st3["unresolved_interval"][1]),
        cUCiLo=round(st3["unresolved_interval_ci95"][0]), cUCiHi=round(st3["unresolved_interval_ci95"][1]),
        cRes=round(st3["N_resolved"]), cResN=round(st3["n_resolved"]), cUn=round(st3["W_unresolved"]),
        cShare=pct(st3["share_resolved"]), cEdge=f"{st3['strata'][0]['size'][1]:.1f}", cLowS=f"{st3['strata'][0]['N_S']:.1f}",
        cNear=round(st3["N_nearest"]), cKLo=round(min(ks3)), cKHi=round(max(ks3)),
        cSwLo=round(min(v["N_strat"] for v in C3["sweep"].values())),
        cSwHi=round(max(v["N_strat"] for v in C3["sweep"].values())),
        cPStratLo=f"{min(ps3_):.2f}", cPStratHi=f"{max(ps3_):.2f}",
        cPWb=pct(C3["piles"]["plain_bb"]["mean_q"]), cPWm=pct(C3["piles"]["white_marble"]["mean_q"]),
        cAnnS=int((cat3[top3] == 0).sum()), cAnnC=int((cat3[top3] == 1).sum()), cAnnU=int((cat3[top3] == 2).sum()),
        cAnnN=int(len(top3)), cAnnRes=n_res3, cAnnUS=int(((cat3[top3] == 0) & unres3[top3]).sum()),
        cSeen=int((P3[:, 0] >= 0.5).sum()),
        cDevRel=f"{100 * fs3['dev_all']['strat_rel_err']:.1f}", cDevBias=f"{fs3['dev_all']['strat_bias']:+.1f}",
        cDevEps=f"{100 * fs3['dev_all']['mean_eps_S']:.1f}", cDevDec=f"{100 * fs3['dev_all']['mean_decoy_pass']:.1f}",
        cJpgRel=f"{100 * fs3['jpeg']['strat_rel_err']:.1f}",
        cSetCRel=f"{100 * fs3['test_c_all']['strat_rel_err']:.1f}", cSetCBias=f"{fs3['test_c_all']['strat_bias']:+.1f}",
        cSetCEps=f"{100 * fs3['test_c_all']['mean_eps_S']:.1f}",
        cSetCPool=f"{100 * fs3['test_c_all']['pooled_rel_err']:.1f}",
        cVCRel=f"{100 * fs3['virgin_c_jpeg']['strat_rel_err']:.1f}", cVCBias=f"{fs3['virgin_c_jpeg']['strat_bias']:+.1f}",
        cVDRel=f"{100 * fs3['virgin_d_jpeg']['strat_rel_err']:.1f}", cVDBias=f"{fs3['virgin_d_jpeg']['strat_bias']:+.1f}",
        cVAllN=fs3["virgin_all"]["n"], cVAllRel=f"{100 * fs3['virgin_all']['strat_rel_err']:.1f}",
        cVAllBias=f"{fs3['virgin_all']['strat_bias']:+.1f}", cVAllPool=f"{100 * fs3['virgin_all']['pooled_rel_err']:.1f}",
        cVAllAudit=f"{100 * fs3['virgin_all']['audit_rel_err']:.1f}",
        cVAllEps=f"{100 * fs3['virgin_all']['mean_eps_S']:.1f}",
        cVAllDir=f"{100 * c3_direct_err('virgin_all'):.1f}",
        cEmpty=round(fs3["empty"]["N"]),
    )
    # exact coverage counts across all 55 non-empty scenes and 8 virgin scenes
    all55 = [s_ for s_ in C3["scenes"] if s_["truth"] > 0]
    un55 = [s_ for s_ in all55 if s_["stratified"][K0]["W_unresolved"] > 0]
    v8 = [s_ for s_ in all55 if (s_.get("group") or "").startswith("virgin")]
    unv = [s_ for s_ in v8 if s_["stratified"][K0]["W_unresolved"] > 0]
    num.update(
        cAllScenes=len(all55), cAllCov=sum(s_["bounds"][0] <= s_["truth"] <= s_["bounds"][1] for s_ in all55),
        cUnN=len(un55), cUnCov=sum(s_["stratified"][K0]["lo"] <= s_["truth"] <= s_["stratified"][K0]["hi"] for s_ in un55),
        cVCov=sum(s_["bounds"][0] <= s_["truth"] <= s_["bounds"][1] for s_ in v8),
        cVUnN=len(unv), cVUnCov=sum(s_["stratified"][K0]["lo"] <= s_["truth"] <= s_["stratified"][K0]["hi"] for s_ in unv),
        cVLo=min(s_["truth"] for s_ in v8), cVHi=max(s_["truth"] for s_ in v8),
    )
    for K_, nm in (("2", "B"), ("3", "C"), ("4", "D"), ("5", "E")):
        num.update({f"ckN{nm}": round(C3["stratified"][K_]["N"]), f"ckUn{nm}": round(C3["stratified"][K_]["W_unresolved"])})
    for key, nm in (("pooled", "P"), ("2", "B"), ("3", "C"), ("4", "D"), ("5", "E")):
        def _ke(sel):
            vs_ = [abs((s_["N"] if key == "pooled" else s_["stratified"][key]["N"]) - s_["truth"]) / s_["truth"]
                   for s_ in all55 if sel(s_)]
            return f"{100 * np.mean(vs_):.1f}" if vs_ else "--"
        num.update({
            f"ckDev{nm}": _ke(lambda s_: not s_.get("jpeg_of") and not (s_.get("group") or "").startswith(("test", "virgin"))),
            f"ckTest{nm}": _ke(lambda s_: (s_.get("group") or "").startswith("test")),
            f"ckVirg{nm}": _ke(lambda s_: (s_.get("group") or "").startswith("virgin")),
        })
if C8:
    st8 = C8["stratified"][K0]
    num.update(cEightN=round(st8["N"]), cEightULo=round(st8["unresolved_interval"][0]), cEightUHi=round(st8["unresolved_interval"][1]),
               cEightDev=f"{100 * C8['family_summary']['dev_all']['strat_rel_err']:.1f}",
               cEightC=f"{100 * C8['family_summary']['test_c_all']['strat_rel_err']:.1f}")
if C3S:
    st3s = C3S["stratified"][K0]
    num.update(cStandN=round(st3s["N"]), cStandULo=round(st3s["unresolved_interval"][0]), cStandUHi=round(st3s["unresolved_interval"][1]),
               cStandKThree=round(C3S["stratified"]["3"]["N"]), cStandKFive=round(C3S["stratified"]["5"]["N"]))
with open("numbers.tex", "w") as f:
    for k, v in num.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(num)
