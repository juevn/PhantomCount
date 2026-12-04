#!/usr/bin/env bash
# Full pipeline: baselines -> candidate generators -> pool -> verifiers -> dense probe -> fusion.
# Usage: CUDA_VISIBLE_DEVICES=0 bash run_all.sh [image]
#   One 48 GB GPU is enough for everything except the optional Qwen3.6-27B runs (2 GPUs).
#   Models are taken from $VL_MODEL_DIR/<name> if present, else downloaded from the HF hub.
#   Rex-Omni needs transformers 4.51: it is installed to a side directory and put on
#   PYTHONPATH only for the Rex-Omni calls (see README).
set -e
IMG=${1:-baseball_image.jpeg}
O=${OUT:-outputs}
S=$O/scores
REX_PY=${REX_PYTHONPATH:-/mnt/sde/jekim/pylibs/tf451}
BIG=${QWEN36_PATH:-}                 # optional: path to Qwen3.6-27B (needs 2 GPUs)
mkdir -p $O $S logs
# every step normally takes under 12 minutes; STEP_TIMEOUT stops a step that hangs (seen once, in Rex-Omni)
run() { echo ">>> $*"; timeout ${STEP_TIMEOUT:-3000} "$@" 2>&1 | grep -vE "it/s\]|s/it\]|processor_kwargs|Warn" | tail -3 || true; }
rex() { PYTHONPATH=$REX_PY run python x1_tile_detect.py --image $IMG --out_dir $O --backend "$@"; }
det() { run python x1_tile_detect.py --image $IMG --out_dir $O --backend "$@"; }

if [ -z "$CORE" ]; then   # CORE=1: counting path only (used for the phantom / spiked images)
# ---- 1) baselines: ask the MLLM directly (greedy + 4 samples, two prompts)
run python m1_direct.py --image $IMG --model Qwen/Qwen2.5-VL-7B-Instruct --out $O/m1_direct.json
run python m1_direct.py --image $IMG --model Qwen/Qwen3-VL-8B-Instruct --out $O/m1_direct_qwen3vl.json
run python m1_direct.py --image $IMG --model allenai/Molmo2-8B --out $O/m1_direct_molmo2.json
[ -n "$BIG" ] && run python m1_direct.py --image $IMG --model $BIG --out $O/m1_direct_qwen36.json

# ---- 2) first plan (kept for comparison): grounding / detector + verifier
run python m2_qwen_ground.py --image $IMG --mode full --out_dir $O
run python m2_qwen_ground.py --image $IMG --mode tile --verify --out_dir $O
run python m3_gdino_verify.py --image $IMG --out_dir $O
fi

# ---- 3) candidate generators on zoomed tiles (default: 160px tiles, x5)
run python p1_circle_proposals.py --image $IMG --out_dir $O                    # classical, CPU
det gdino --model IDEA-Research/grounding-dino-base --tag x1_gdino_base
det gdino --model iSEE-Laboratory/llmdet_large --tag x1_llmdet
det gdino --model openmmlab-community/mm_grounding_dino_large_all --tag x1_mmgdino
det owlv2 --model google/owlv2-large-patch14-ensemble --tag x1_owlv2 --box_thr 0.1
det qwen  --model Qwen/Qwen3-VL-8B-Instruct --tag x1_qwen3vl --tile 256 --overlap 64 --scale 3 --max_new_tokens 1536
# detection MLLM at four zoom levels (multi-scale consistency is used as evidence later)
rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det240 --tile 240 --overlap 64 --scale 4
rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det160
rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det112 --tile 112 --overlap 40 --scale 7
rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det80  --tile 80  --overlap 32 --scale 10
rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_pt160 --task pointing
# pointing MLLM at several zoom levels
det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt240 --tile 240 --overlap 64 --scale 4 --max_new_tokens 2048
det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt160 --max_new_tokens 2048
det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt112 --tile 112 --overlap 40 --scale 7 --max_new_tokens 2048
det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt80  --tile 80  --overlap 32 --scale 10 --max_new_tokens 1024
# no-zoom ablation (whole image, one call)
[ -z "$CORE" ] && det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_full --tile 1100 --overlap 0 --scale 1 --max_side 60
[ -z "$CORE" ] && rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_full --tile 1100 --overlap 0 --scale 1 --max_side 60

# ---- 4) pool #1 -> pick exemplars automatically -> exemplar-grafted visual prompting
GEN="$O/x1_rex_det80.json:3 $O/x1_rex_det112.json:3 $O/x1_rex_det160.json:3 $O/x1_rex_det240.json:3
     $O/x1_qwen3vl.json:2.5 $O/x1_owlv2.json:2 $O/x1_gdino_base.json:2 $O/x1_llmdet.json:2
     $O/x1_mmgdino.json:2 $O/x1_molmo2_pt80.json:1.5 $O/x1_molmo2_pt112.json:1.5
     $O/x1_molmo2_pt160.json:1.5 $O/x1_molmo2_pt240.json:1.5 $O/x1_rex_pt160.json:1.4
     $O/p1_circles_light.json:1"
run python x2_pool.py --image $IMG --tag pool0 --out_dir $O --inputs $GEN
run python v1_score.py --image $IMG --pool $O/pool0.json --scorer mllm_mc \
    --model Qwen/Qwen3-VL-8B-Instruct --tag seed_q3vl --out_dir $O
run python x3_make_seeds.py --image $IMG --pool $O/pool0.json --score $S/seed_q3vl.json --out $O/seeds.json
rm -f $S/seed_q3vl.json
rex rexomni_vp --model IDEA-Research/Rex-Omni --seeds $O/seeds.json --tag x1_rex_exemplar

# ---- 5) final pool + verifiers (same crops for every verifier)
run python x2_pool.py --image $IMG --tag pool --out_dir $O --inputs $GEN $O/x1_rex_exemplar.json:2.2
for c in 1.2 1.6 2.4; do   # main verifier, three crop contexts (test-time augmentation)
  run python v1_score.py --image $IMG --pool $O/pool.json --out_dir $O --scorer mllm_mc --model Qwen/Qwen3-VL-8B-Instruct --ctx $c --tag q3vl_mc_c$c
done
run python v1_score.py --image $IMG --pool $O/pool.json --out_dir $O --scorer mllm_mc  --model Qwen/Qwen2.5-VL-7B-Instruct --tag q25_mc
run python v1_score.py --image $IMG --pool $O/pool.json --out_dir $O --scorer mllm_yes --model Qwen/Qwen2.5-VL-7B-Instruct --tag q25_yes
run python v1_score.py --image $IMG --pool $O/pool.json --out_dir $O --scorer siglip --model google/siglip2-so400m-patch16-512 --tag siglip --batch 64
[ -n "$BIG" ] && run python v1_score.py --image $IMG --pool $O/pool.json --out_dir $O --scorer mllm_mc --model $BIG --tag q36_mc --batch 8
V="$S/q3vl_mc_c1.2.json $S/q3vl_mc_c1.6.json $S/q3vl_mc_c2.4.json"

# ---- 6) self-distilled counters and the final fusion
run python d1_dense_probe.py --image $IMG --pool $O/pool.json --scores $V --tag d1_dense --out_dir $O
run python s1_selftrain.py --image $IMG --pool $O/pool.json --scores $V --emb $S/siglip_emb.npy --tag s1_selftrain --out_dir $O
run python f1_fuse.py --image $IMG --pool $O/pool.json --verify $V --dense $O/d1_dense.json --out_dir $O

[ -n "$CORE" ] && { echo CORE_DONE; exit 0; }

# ---- 7) ideas borrowed from other fields
run python t1_matched_filter.py --image $IMG --pool $O/pool.json --scores $V --out_dir $O       # astronomy: template bank
EV=""; [ -f $S/q36_mc.json ] && EV="--extra_verify Qwen3.6-27B $S/q36_mc.json"
run python f2_latent_class.py --image $IMG --pool $O/pool.json --verify $V --out_dir $O \
    --extra_verify Qwen2.5-VL $S/q25_mc.json --extra_verify SigLIP2 $S/siglip.json $EV \
    --peaks "dense(DINOv3)" $O/d1_dense.json --peaks "matched filter" $O/t1_matched.json   # epidemiology: latent class EM
run python c1_capture_recapture.py --pool $O/pool.json --latent $O/f2_latent.json --out_dir $O   # ecology: capture-recapture
for f in h v; do                                                                                # software testing: metamorphic
  rex rexomni --model IDEA-Research/Rex-Omni --flip $f --tag x1_rex_det160_${f}f
  det molmo2 --model allenai/Molmo2-8B --flip $f --max_new_tokens 2048 --tag x1_molmo2_pt160_${f}f
done
run python a2_metamorphic.py --final $O/f1_fusion.json --out_dir $O \
    --model Rex-Omni $O/x1_rex_det160.json,$O/x1_rex_det160_hf.json,$O/x1_rex_det160_vf.json \
    --model Molmo2 $O/x1_molmo2_pt160.json,$O/x1_molmo2_pt160_hf.json,$O/x1_molmo2_pt160_vf.json

# ---- 8) robustness: seed bootstrap of the dense probe, fusion threshold grid
mkdir -p $O/robust/scores && cp $S/dense_*.npz $O/robust/scores/
for s in 1 2 3 4 5; do run python d1_dense_probe.py --image $IMG --pool $O/pool.json --scores $V --boot --seed $s --tag dense_boot$s --out_dir $O/robust; done
for mv in 2 3 4; do for vt in 0.3 0.5 0.7; do
  python f1_fuse.py --image $IMG --pool $O/pool.json --verify $V --dense $O/d1_dense.json --min_votes $mv --verify_thr $vt --tag fuse_v${mv}_t${vt} --out_dir $O/robust > /dev/null
done; done
for x in 0.3 0.7 2.0; do python f1_fuse.py --image $IMG --pool $O/pool.json --verify $V --dense $O/d1_dense.json --veto_thr $x --tag fuse_veto$x --out_dir $O/robust > /dev/null; done
for x in 0 5 20; do python f1_fuse.py --image $IMG --pool $O/pool.json --verify $V --dense $O/d1_dense.json --colour_pct $x --tag fuse_col$x --out_dir $O/robust > /dev/null; done

# ---- 9) audit without ground truth + report table
run python a1_tile_audit.py --image $IMG --dets $O/f1_fusion.json $O/d1_dense.json $O/x1_molmo2_pt112.json --out_dir $O
python summarize.py --out_dir $O
