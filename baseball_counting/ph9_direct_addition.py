"""Do the direct answers respond to added baseballs? Slope and correlation of each direct
prompt, the divide-and-count audit and the agreement rule against the number of baseballs
added to each spiked image (standard addition applied to the raters themselves)."""
import glob
import json

import numpy as np

D = "outputs/phantom"
rows = {}
for sp in sorted(s for s in glob.glob(f"{D}/spike*.json") if "_boxes" not in s):
    i = sp.split("spike")[-1][:-5]
    S = json.load(open(sp))["phantoms"]
    k = sum(p.get("truth_baseball", p["kind"] == "baseball") for p in S)
    for f in sorted(glob.glob(f"{D}/run{i}/m1_direct_*.json")):
        for r in json.load(open(f))["results"]:
            rows.setdefault(f.split("m1_direct_")[1][:-5] + "/" + r["prompt"], []).append((k, r["count"]))
    try:
        rows.setdefault("audit", []).append((k, json.load(open(f"{D}/run{i}/a1_tile_audit.json"))["sum_mllm"]))
    except FileNotFoundError:
        pass
    try:
        rows.setdefault("agreement rule", []).append((k, json.load(open(f"{D}/run{i}/f1_fusion.json"))["count"]))
    except FileNotFoundError:
        pass
out = {}
for key, v in rows.items():
    k = np.array([x[0] for x in v], float)
    c = np.array([np.nan if x[1] is None else x[1] for x in v], float)
    ok = ~np.isnan(c)
    if ok.sum() < 3:
        continue
    out[key] = dict(n=int(ok.sum()), slope=round(float(np.polyfit(k[ok], c[ok], 1)[0]), 2),
                    r=round(float(np.corrcoef(k[ok], c[ok])[0, 1]), 2) if c[ok].std() > 0 else 0.0,
                    median=float(np.median(c[ok])), min=float(c[ok].min()), max=float(c[ok].max()),
                    n_distinct=len(set(c[ok].tolist())))
    print(key, out[key])
json.dump(out, open(f"{D}/direct_addition.json", "w"), indent=1)
