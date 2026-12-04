"""Collect every result in outputs/ into one report table (outputs/summary.md)."""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np


def load(p):
    return json.load(open(p))


def main(out_dir):
    O = Path(out_dir)
    md = []

    # ---------------------------------------------------------------- 1. direct question
    md += ["## 1. Direct question to an MLLM (baseline)", "",
           "| model | prompt | greedy | 4 samples (T=0.7) | range |", "|---|---|---|---|---|"]
    for p in sorted(O.glob("m1_direct*.json")):
        res = load(p)["results"]
        for model, prompt in sorted({(r["model"], r["prompt"]) for r in res}):
            rs = [r for r in res if r["model"] == model and r["prompt"] == prompt]
            cs = [r["count"] for r in rs]
            ok = [c for c in cs if c is not None]
            rng = f"{min(ok)}-{max(ok)} (sd {statistics.pstdev(ok):.0f})" if ok else "-"
            md.append(f"| {model.rstrip('/').split('/')[-1]} | {prompt} | {cs[0]} | {cs[1:]} | {rng} |")

    final = load(O / "f1_fusion.json") if (O / "f1_fusion.json").exists() else None
    pool = load(O / "pool.json") if (O / "pool.json").exists() else None

    # ---------------------------------------------------------------- 2. generators
    if pool and final:
        fin = set(final["pool_index"])
        src = pool["sources"]
        md += ["", "## 2. Candidate generators (tiled zoom-in unless noted)", "",
               "`own` = its candidates after pooling, `accepted` = of those, how many are in the "
               "final result (precision proxy), `coverage` = share of the final result that this "
               "generator proposed (recall proxy). No ground truth is used.", "",
               "| generator | tile / zoom | raw count | sec | own | accepted | coverage |",
               "|---|---|---|---|---|---|---|"]
        for n in pool["names"]:
            d = load(O / f"{n}.json")
            c = d.get("config", {})
            own = [i for i, s in enumerate(src) if n in s]
            acc = sum(i in fin for i in own)
            tz = f"{c.get('tile', '-')}px x{c.get('scale', '-')}"
            md.append(f"| {n} | {tz} | {d['count']} | {d.get('seconds', '-')} | {len(own)} | "
                      f"{acc} ({acc / max(len(own), 1):.0%}) | {acc / max(len(fin), 1):.0%} |")
        for n in ("x1_rex_full", "x1_molmo2_full"):
            if (O / f"{n}.json").exists():
                d = load(O / f"{n}.json")
                md.append(f"| {n} (no zoom) | whole image x1 | {d['count']} | "
                          f"{d.get('seconds', '-')} | - | - | - |")

    # ---------------------------------------------------------------- 3. verifiers
    if pool and final:
        fin = np.array(final["pool_index"])
        md += ["", "## 3. Verifiers on the same candidate pool "
               f"({pool['count']} candidates)", "",
               "| verifier | score >= 0.5 | of final, score >= 0.5 | of score >= 0.5, in final | sec |",
               "|---|---|---|---|---|"]
        S = {}
        for p in sorted((O / "scores").glob("*.json")):
            d = load(p)
            s = np.asarray(d["score"])
            if len(s) != pool["count"]:
                continue
            S[p.stem] = s
            hi = s >= 0.5
            infin = np.zeros(len(s), bool)
            infin[fin] = True
            md.append(f"| {p.stem} | {int(hi.sum())} | {hi[fin].mean():.0%} | "
                      f"{(hi & infin).sum() / max(hi.sum(), 1):.0%} | {d.get('seconds', '-')} |")
        tta = [k for k in S if k.startswith("q3vl_mc_c")]
        if len(tta) > 1:
            M = np.stack([S[k] >= 0.5 for k in tta], 1)
            md += ["", f"Same verifier, {len(tta)} crop contexts: accepted by any = "
                   f"{int(M.any(1).sum())}, by all = {int(M.all(1).sum())} "
                   "(sensitivity of a single yes/no decision to how the crop is cut)."]

    # ---------------------------------------------------------------- 4. pipelines
    md += ["", "## 4. Counting pipelines", "", "| method | count | note |", "|---|---|---|"]
    rows = [("m2_qwen_full", "Qwen2.5-VL grounding, whole image"),
            ("m2_qwen_tile_verify", "Qwen2.5-VL grounding on tiles + verify"),
            ("m3_gdino_verify", "Grounding DINO on tiles + Qwen2.5-VL verify (first plan)"),
            ("d1_dense", "self-distilled DINOv3 centre-ness heat-map (peaks)"),
            ("s1_selftrain", "verifier consensus + SigLIP2 probe (self-training)"),
            ("f1_fusion", "evidence fusion (final)")]
    for n, desc in rows:
        if (O / f"{n}.json").exists():
            d = load(O / f"{n}.json")
            note = desc
            if "count_by_thr" in d:
                note += f"; by threshold {d['count_by_thr']}"
            if "count_by_min_votes" in d:
                note += (f"; by min. evidence {d['count_by_min_votes']}; without veto "
                         f"{d.get('count_without_veto')}; leave-one-out {d.get('leave_one_out')}")
            md.append(f"| {n} | **{d['count']}** | {note} |")

    # ---------------------------------------------------------------- 5. audit
    if (O / "a1_tile_audit.json").exists():
        d = load(O / "a1_tile_audit.json")
        md += ["", "## 5. Divide-and-count audit (no ground truth)", "",
               f"{d['n_tiles']} tiles of {d['config']['tile']}px, MLLM counts each tile "
               f"({d['config']['model'].split('/')[-1]}). Sum of tile answers = **{d['sum_mllm']}**.",
               "", "| result | detections in tiles | Pearson r (per tile) | mean abs diff |",
               "|---|---|---|---|"]
        for k, v in d["stats"].items():
            md.append(f"| {Path(k).stem} | {v['sum_det_in_tiles']} | {v['pearson']} | "
                      f"{v['mean_abs_diff']} |")


    # ---------------------------------------------------------------- 6. latent class model
    if (O / "f2_latent.json").exists():
        d = load(O / "f2_latent.json")
        md += ["", "## 6. Latent class model (models as noisy raters, EM, no labels)", "",
               f"K = {d['K']} classes by BIC. Definite baseballs: expected **{d['expected_count']}** "
               f"+- {d['count_sd']} (95% CI {d['ci95']}). Ambiguous light balls: "
               f"{d['ambiguous']['n_ambiguous']} candidates; Rogan-Gladen prevalence median "
               f"{d['ambiguous']['prevalence_median']} (range {d['ambiguous']['prevalence_range']}) "
               f"-> estimate **{d['estimate']}**, range {d['estimate_range']}.", "",
               "| rater | sensitivity | false-positive rate | implied prevalence in ambiguous class |",
               "|---|---|---|---|"]
        for k, v in d["rater_rates"].items():
            pv = d["ambiguous"]["prevalence_by_rater"].get(k, {}).get("prevalence", "-")
            md.append(f"| {k} | {v['sensitivity']} | {v['false_pos_rate']} | {pv} |")

    # ---------------------------------------------------------------- 7. capture-recapture
    if (O / "c1_capture.json").exists():
        d = load(O / "c1_capture.json")
        md += ["", "## 7. Capture-recapture: baseballs that no model found", "",
               "| population | observed | Chao N (lower bound) | coverage | size-stratified N | "
               "Lincoln-Petersen median (range) |", "|---|---|---|---|---|---|"]
        for lab in ("definite", "definite+ambiguous"):
            r = d[lab]
            c = r["chao_families"]
            md.append(f"| {lab} | {c['observed']} | {c['N']} | {c['coverage']} | "
                      f"{r['chao_stratified_N']} | {r['lp_median']:.0f} ({r['lp_range']}) |")
        md += ["", "| size stratum (definite) | observed | unseen | coverage | mean captures |",
               "|---|---|---|---|---|"]
        for k, v in d["definite"]["by_size"].items():
            md.append(f"| {k} | {v['observed']} | {v['unseen']} | {v['coverage']} | "
                      f"{v['mean_captures']} |")

    # ---------------------------------------------------------------- 8. metamorphic test
    if (O / "a2_metamorphic.json").exists():
        d = load(O / "a2_metamorphic.json")
        md += ["", "## 8. Metamorphic test (original / h-flip / v-flip)", "",
               "| model | counts | found in 3 / 2 / 1 views | accepted by final: 3 / 2 / 1 views |",
               "|---|---|---|---|"]
        for k, v in d.items():
            if k == "config":
                continue
            md.append(f"| {k} | {v['counts']} | {v['stable']['3']} / {v['stable']['2']} / "
                      f"{v['stable']['1']} | " + " / ".join(
                          str(v['accepted_by_final'].get(x, '-')) for x in ('3', '2', '1')) + " |")

    # ---------------------------------------------------------------- 9. robustness
    R = O / "robust"
    if R.exists():
        md += ["", "## 9. Robustness", ""]
        b = [load(p)["count"] for p in sorted(R.glob("dense_boot*.json"))]
        if b:
            md.append(f"Dense probe, bootstrap of the seed set ({len(b)} runs): {b}, "
                      f"mean {np.mean(b):.0f} +- {np.std(b):.0f}.")
        g = {p.stem: load(p)["count"] for p in sorted(R.glob("fuse_*.json"))}
        if g:
            md += ["", "Fusion count vs. settings (default: min evidence 2, verify 0.5, veto 0.5, "
                   "colour percentile 5):", "", "| setting | count |", "|---|---|"]
            md += [f"| {k} | {v} |" for k, v in g.items()]
        if (O / "t1_matched.json").exists():
            d = load(O / "t1_matched.json")
            md += ["", f"Matched-filter template bank alone: {d['count']} detections "
                   f"(self-calibrated threshold {d['thr']:.2f}, {d['n_seeds']} seeds)."]

    if final:
        t = final["count_by_min_votes"]
        md += ["", "## 10. Agreement rule (before calibration)", "",
               f"{final['count']} candidates (evidence fusion). Confidence tiers: "
               f"certain (>=4 pieces of evidence) {t['4']}, probable (>=3) {t['3']}, "
               f"possible (>=2) {t['2']}. Image: `f1_fusion.png`."]

    # ---------------------------------------------------------------- 11. phantom calibration
    P = O / "phantom"
    h3 = load(O / "h3_instrument.json") if (O / "h3_instrument.json").exists() else None
    if h3:
        md += ["", "## 11. Phantom calibration (run_phantoms.sh)", "",
               f"{h3['n_images']} spiked images, phantoms {h3['n_phantoms']}.", "",
               "| quantity | value |", "|---|---|",
               f"| natural objects: S / W | {h3['N_S']} / {h3['N_W']} |",
               f"| appearance-only bounds (Prop. 1) | {h3['bounds']} |",
               f"| baseball share of W from context, lambda | {h3['lam']} {h3['lam_ci95']} |",
               f"| **count, context instrument (Prop. 2)** | **{h3['N']}** {h3['ci95']} |",
               f"| over kernel widths and binnings | {min(v['N'] for v in h3['sweep'].values())} - "
               f"{max(v['N'] for v in h3['sweep'].values())} |",
               f"| over-identification test of the exclusion restriction | G = {h3['overid_G']}, "
               f"dof {h3['overid_dof']}, p = {h3['overid_p']} |"]
        if "mllm_context" in h3:
            md.append(f"| count with the MLLM context sensor instead | {h3['mllm_context']['mllm']['N']} "
                      f"(over-id p = {h3['mllm_context']['mllm']['overid_p']}) |")
        if "N_complete" in h3:
            md.append(f"| completeness of pasted baseballs / blanks (visible >= 0.5) | "
                      f"{h3['completeness_overall']['baseball']} / {h3['completeness_overall']['blank']} |")
            md.append(f"| count corrected for completeness | {h3['N_complete']} {h3['N_complete_ci95']} |")
        md += ["", "Posterior of phantoms (appearance model fitted without their image):", "",
               "| kind | n | mean P(baseball) | share called baseball |", "|---|---|---|---|"]
        md += [f"| {k} | {v['n']} | {v['mean_q']} | {v['accept']} |" for k, v in h3["phantoms"].items()]
        if h3.get("piles"):
            md += ["", "Synthetic piles (known composition): share called baseball", "",
                   "| object | n | context posterior |", "|---|---|---|"]
            md += [f"| {k.replace('_', ' ')} | {v['n']} | {v['called_baseball']} |"
                   for k, v in h3["piles"].items() if isinstance(v, dict)]
    sc = load(P / "scene_calibration.json") if (P / "scene_calibration.json").exists() else None
    if sc:
        md += ["", f"### Synthetic scenes ({sc['n_scenes']} scenes, truth {min(sc['truth']):.0f}-{max(sc['truth']):.0f})", "",
               "| method | bias | MAE | mean relative error |", "|---|---|---|---|"]
        md += [f"| {k} | {v['bias']:+} | {v['mae']} | {100 * v['mean_rel_err']:.0f}% |" for k, v in sc["methods"].items()]
        md += ["", f"Bounds contain the truth in {sc['bounds_cover_truth'][0]} of {sc['bounds_cover_truth'][1]} scenes."]
        for k, v in sc.get("calibration", {}).items():
            md.append(f"Scene calibration curve `{k}`: leave-one-out MAE {v['loo_mae']} "
                      f"(relative RMSE {100 * v['loo_rel_rmse']:.0f}%); on the image {v['count_on_image']} {v['interval95']}."
                      + (f" Applied to the held-out-source scenes: MAE {v['held_out']['mae']} "
                         f"({100 * v['held_out']['mean_rel_err']:.0f}%)." if "held_out" in v else ""))
        ho = sc.get("held_out")
        if ho:
            md += ["", f"### Scenes built from source balls that no phantom was made from ({ho['n_scenes']} scenes, "
                       f"truth {min(ho['truth']):.0f}-{max(ho['truth']):.0f})", "",
                   "| method | bias | MAE | mean relative error |", "|---|---|---|---|"]
            md += [f"| {k} | {v['bias']:+} | {v['mae']} | {100 * v['mean_rel_err']:.0f}% |" for k, v in ho["methods"].items()]
            md += ["", f"Bounds contain the truth in {ho['bounds_cover_truth'][0]} of {ho['bounds_cover_truth'][1]} scenes."]
        if sc.get("cross"):
            md += ["", "### 2 x 2 source control (same layouts, seen / unseen source balls)", "",
                   "| baseball sources | other-ball sources | scenes | error of the context instrument | "
                   "white marbles in marble piles: P(stitching), context posterior, counted share |", "|---|---|---|---|---|"]
            md += [f"| {'unseen' if c['unseen_baseballs'] else 'seen'} | {'unseen' if c['unseen_others'] else 'seen'} | {c['n']} | "
                   f"{100 * c['mean_rel_err']:+.0f}% | {c['white_marble_pS']}, {c['white_marble_post']}, {c['white_marble_q']} |"
                   for c in sc["cross"]["cells"]]
        for e in sc.get("empty_scene", []):
            md += ["", f"Background-only scene: agreement rule {e['agreement_rule']}, context instrument {e['context']}."]
    for name, title in (("dose_response.json", "Stitching dose-response (verifier acceptance)"),):
        if (P / name).exists():
            d = load(P / name)["summary"]
            md += ["", f"### {title}", "", "| edit | accepted |", "|---|---|"]
            md += [f"| {k} | {v['accept']} |" for k, v in d.items()]
    if (P / "direct_addition.json").exists():
        d = load(P / "direct_addition.json")
        md += ["", "### Standard addition applied to the raters (slope per added baseball)", "",
               "| rater | slope | r | distinct answers |", "|---|---|---|---|"]
        md += [f"| {k} | {v['slope']} | {v['r']} | {v['n_distinct']} |" for k, v in d.items()]
    # ---- second calibration: object-only sensor -------------------------------------------------
    P = O / "phantom"
    if (P / "sensor_eval.json").exists():
        se = load(P / "sensor_eval.json")
        conds = ["seen sources", "unseen baseballs", "unseen other balls", "both unseen", "third set"]
        md += ["", "## 12. Appearance sensors on objects of known identity (ph13)", "",
               "| sensor | AUC 7-10 px | AUC all | " + " | ".join(f"white marbles seen as stitched, {c}" for c in conds) + " |",
               "|---|---|---|" + "---|" * len(conds)]
        for e in se.values():
            md.append(f"| {e['name']} | {e['auc']['7-10px']} | {e['auc_all']} | " + " | ".join(
                f"{100 * e['scenes'][c]['white, marble pile']['seen']:.0f}%" if c in e["scenes"] else "-" for c in conds) + " |")
    if (O / "h3_object.json").exists():
        ho_ = load(O / "h3_object.json")
        md += ["", "## 13. Second calibration: object-only sensor as the appearance class (h3_instrument.py --appearance object)", "",
               f"Stitching seen on {ho_['N_S']} of {ho_['n_objects']} objects; appearance-only bounds {ho_['bounds']}; "
               f"context instrument pooled over sizes {ho_['N']} {ho_['ci95']}.", "",
               "| size strata | count | counted at the nearest stratum's share | range left by unresolved balls |", "|---|---|---|---|"]
        md += [f"| {k} | {v['N']} | {v['N_nearest']} | {v['unresolved_interval']} |" for k, v in ho_["stratified"].items()]
        md += ["", f"Tag and probe (share of balls with stitched neighbours that show stitching, by size): {ho_['tag_and_probe']}",
               f"Context of stitched balls, small vs large: {ho_['size_dependence']}"]
    if (P / "scene_calibration_object.json").exists():
        s1 = load(P / "scene_calibration.json") if (P / "scene_calibration.json").exists() else {}
        s2 = load(P / "scene_calibration_object.json")
        fam = lambda S_, g: S_ if g == "seen" else S_.get("held_out") if g == "unseen" else S_.get("groups", {}).get(g)
        gs = [g for g in ["seen", "unseen"] + sorted(s2.get("groups", {})) if fam(s2, g)]
        md += ["", "### Mean relative error on synthetic scenes, by family", "",
               "| family | scenes | first calibration | second calibration | second, size-stratified | bounds contain truth |", "|---|---|---|---|---|---|"]
        for g in gs:
            f2, f1 = fam(s2, g), fam(s1, g) or {}
            e = lambda F_, k: f"{100 * F_['methods'][k]['mean_rel_err']:.1f}%" if F_ and k in F_.get("methods", {}) else "-"
            md.append(f"| {g} | {f2['n_scenes']} | {e(f1, 'context instrument')} | {e(f2, 'context instrument')} | "
                      f"{e(f2, 'context, size-stratified')} | {f2['bounds_cover_truth'][0]}/{f2['bounds_cover_truth'][1]} |")
        if s1.get("inflation"):
            md += ["", f"Prop. 3 (inflation 1/(1-eps)), first calibration: r = {s1['inflation']['r']} over {len(s1['inflation']['eps'])} scenes."]
    fc = load(O / "final_count.json") if (O / "final_count.json").exists() else None
    if fc:
        cats = fc.get("category")
        detail = (", ".join(f"{cats.count(c)} {c}" for c in dict.fromkeys(cats)) if cats else
                  f"{sum(fc['stitching_seen'])} with stitching seen, {fc['count'] - sum(fc['stitching_seen'])} accepted from context")
        md += ["", "## Final answer", "",
               f"**{fc['count']} baseballs** ({fc['rule']}); {detail}."
               + (f" Range left by the unresolved balls: {fc['unresolved_range']}." if fc.get("unresolved_range") else "")
               + " Annotated image: `final_count.png`, boxes: `final_count.json`."]
    (O / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="outputs")
    main(ap.parse_args().out_dir)
