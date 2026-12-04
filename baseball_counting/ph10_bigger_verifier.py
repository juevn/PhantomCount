"""Does a larger verifier remove the ambiguity? Qwen3.8-27B (through v1_score_api.py) against
the Qwen3-VL-8B verifier on the same phantoms: baseball-vs-blank AUC by size, and plain-side
baseball in a baseball pile (Wb) against white marble in a marble pile (Wm) by crop width.

Scores first (16 spiked images x 3 crop widths, about 3 minutes on a vLLM server):
  for i in $(seq 1 16); do for c in 1.2 1.6 2.4; do python v1_score_api.py \
      --image outputs/phantom/spike$i.png --pool outputs/phantom/spike${i}_boxes.json \
      --ctx $c --tag phantom_q38_c${c}_spike$i --out_dir outputs/phantom; done; done
"""
import glob
import json

import numpy as np

D = "outputs/phantom"


def auc(p, n):
    p, n = np.asarray(p), np.asarray(n)
    return round(float(((p[:, None] > n[None]).sum() + 0.5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n))), 3)


rows = []
for sp in sorted(s for s in glob.glob(f"{D}/spike*.json") if "_boxes" not in s):
    i = sp.split("spike")[-1][:-5]
    S = json.load(open(sp))["phantoms"]
    sc = {f"Qwen3.8-27B x{c}": json.load(open(f"{D}/scores/phantom_q38_c{c}_spike{i}.json"))["score"]
          for c in ("1.2", "1.6", "2.4")}
    sc["Qwen3-VL-8B x1.6"] = json.load(open(f"{D}/scores/phantom_q3vl_spike{i}.json"))["score"]
    rows += [dict(kind=p["kind"], size=p["size"], pile=p.get("truth_baseball"), **{k: v[j] for k, v in sc.items()})
             for j, p in enumerate(S)]
K, Z = np.array([r["kind"] for r in rows]), np.array([r["size"] for r in rows])
pl = np.array([r["pile"] for r in rows], object)
wb, wm = (K == "blank") & (pl == True), (K == "blank") & (pl == False)      # noqa: E712
out = {}
for m in ("Qwen3-VL-8B x1.6", "Qwen3.8-27B x1.2", "Qwen3.8-27B x1.6", "Qwen3.8-27B x2.4"):
    x = np.array([r[m] for r in rows])
    d = {f"auc_baseball_vs_blank_{lo}-{hi}px": auc(x[(Z >= lo) & (Z < hi) & (K == "baseball")],
                                                   x[(Z >= lo) & (Z < hi) & (K == "blank")])
         for lo, hi in ((7, 12), (12, 16), (16, 21))}
    d.update(auc_baseball_vs_blank=auc(x[K == "baseball"], x[K == "blank"]),
             auc_baseball_vs_other=auc(x[K == "baseball"], x[K == "decoy"]),
             accept={k: round(float((x[K == k] >= 0.5).mean()), 3) for k in ("baseball", "blank", "decoy")},
             auc_Wb_vs_Wm=auc(x[wb], x[wm]))
    out[m] = d
    print(m, d)
json.dump(out, open(f"{D}/q38_vs_q3vl.json", "w"), indent=1)
