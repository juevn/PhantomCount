"""Evaluate the transplant test (see ph1c_make_transplants.py): paired sensor responses of a
natural object in place vs. its pixel-identical copy on free background."""
import argparse
import glob

import numpy as np

from common import load_json, save_json
from g1_gsam import SENSORS, objects


def lookup(Bo, R, x, y, s):
    c, side = (Bo[:, :2] + Bo[:, 2:]) / 2, (Bo[:, 2:] - Bo[:, :2]).max(1)
    d = np.linalg.norm(c - [x, y], axis=1)
    m = np.where((d <= 0.5 * s) & (side <= 2.2 * s) & (side >= 0.45 * s))[0]
    return R[m[np.argmax(R[m].sum(1))]] if len(m) else np.zeros(R.shape[1], bool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/phantom")
    ap.add_argument("--clean", default="outputs")
    ap.add_argument("--image", default="baseball_image.jpeg")
    a = ap.parse_args()
    Bc, Rc = objects(a.clean, a.image)
    names = list(SENSORS)
    orig, new, grp = [], [], []
    iv = names.index("verify, crop x1.6")
    io = names.index("verifier: other ball")
    for sp in sorted(glob.glob(f"{a.dir}/transplant[0-9].json")):
        run = sp.replace("transplant", "trun")[:-5]
        if not glob.glob(run + "/f1_fusion.json"):
            continue
        Bo, R = objects(run, sp[:-5] + ".png")
        for p in load_json(sp)["phantoms"]:
            b = p["source_box"]
            ro = lookup(Bc, Rc, (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, p["size"])
            orig.append(ro), new.append(lookup(Bo, R, p["x"], p["y"], p["size"]))
            grp.append("S-like" if ro[iv] else "O-like" if ro[io] else "W-like")
    orig, new, grp = np.array(orig, float), np.array(new, float), np.array(grp)
    out = dict(n=len(orig), groups={g: int((grp == g).sum()) for g in ("S-like", "W-like", "O-like")},
               sensors={})
    print(f"n = {len(orig)}  groups {out['groups']}")
    print(f"{'sensor':32s}  in place -> moved (all)   S-like        W-like        O-like     flips 1->0 / 0->1")
    for j, n in enumerate(names):
        d = dict(all=[round(float(orig[:, j].mean()), 3), round(float(new[:, j].mean()), 3)],
                 down=int(((orig[:, j] == 1) & (new[:, j] == 0)).sum()),
                 up=int(((orig[:, j] == 0) & (new[:, j] == 1)).sum()))
        for g in ("S-like", "W-like", "O-like"):
            m = grp == g
            d[g] = [round(float(orig[m, j].mean()), 3), round(float(new[m, j].mean()), 3)] if m.any() else None
        out["sensors"][n] = d
        print(f"{n:32s}  {d['all'][0]:.2f} -> {d['all'][1]:.2f}   " +
              "   ".join(f"{d[g][0]:.2f}->{d[g][1]:.2f}" if d[g] else "  -  " for g in ("S-like", "W-like", "O-like"))
              + f"   {d['down']} / {d['up']}")
    save_json(out, f"{a.dir}/transplant_eval.json")
