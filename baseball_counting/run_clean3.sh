#!/usr/bin/env bash
# Clean 3-model counting pipeline: Molmo2 (pointing) + Rex-Omni (detection) + Qwen3-VL-8B (masked mc x st).
# No extra 6 detectors, no Hough, no exemplar grafting, no DINOv3 dense probe, no unmasked crop verifier.
# Usage: CUDA_VISIBLE_DEVICES=2 OUT=outputs/phantom/srun49 bash run_clean3.sh outputs/phantom/scene49.png
set -e
IMG=${1:-baseball_image.jpeg}
O=${OUT:-outputs_clean3}
REX_PY=${REX_PYTHONPATH:-/mnt/sde/jekim/pylibs/tf451}
PY=${PYTHON:-/home/jekim/miniconda3/envs/vlcount/bin/python}
mkdir -p "$O/scores" logs
run() { echo ">>> $*"; timeout ${STEP_TIMEOUT:-3000} "$@" 2>&1 | grep -vE "it/s\]|s/it\]|processor_kwargs|Warn" | tail -3 || true; }
rex() { PYTHONPATH=$REX_PY run $PY x1_tile_detect.py --image "$IMG" --out_dir "$O" --backend "$@"; }
det() { run $PY x1_tile_detect.py --image "$IMG" --out_dir "$O" --backend "$@"; }

# 1) 2-model multi-scale localization: Rex-Omni (4 zooms) + Molmo2 (4 zooms)
[ -f "$O/x1_rex_det240.json" ]   || rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det240 --tile 240 --overlap 64 --scale 4
[ -f "$O/x1_rex_det160.json" ]   || rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det160
[ -f "$O/x1_rex_det112.json" ]   || rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det112 --tile 112 --overlap 40 --scale 7
[ -f "$O/x1_rex_det80.json" ]    || rex rexomni --model IDEA-Research/Rex-Omni --tag x1_rex_det80  --tile 80  --overlap 32 --scale 10
[ -f "$O/x1_molmo2_pt240.json" ] || det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt240 --tile 240 --overlap 64 --scale 4 --max_new_tokens 2048
[ -f "$O/x1_molmo2_pt160.json" ] || det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt160 --max_new_tokens 2048
[ -f "$O/x1_molmo2_pt112.json" ] || det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt112 --tile 112 --overlap 40 --scale 7 --max_new_tokens 2048
[ -f "$O/x1_molmo2_pt80.json" ]  || det molmo2 --model allenai/Molmo2-8B --tag x1_molmo2_pt80  --tile 80  --overlap 32 --scale 10 --max_new_tokens 1024

# 2) Pool ONLY the 2 localizers
GEN="$O/x1_rex_det80.json:3 $O/x1_rex_det112.json:3 $O/x1_rex_det160.json:3 $O/x1_rex_det240.json:3
     $O/x1_molmo2_pt80.json:1.5 $O/x1_molmo2_pt112.json:1.5 $O/x1_molmo2_pt160.json:1.5 $O/x1_molmo2_pt240.json:1.5"
run $PY x2_pool.py --image "$IMG" --tag pool --out_dir "$O" --inputs $GEN

# 3) Factorized Object-Only 3-Class Sensor (Qwen3-VL-8B, masked disc r=0.9: stitch + mc)
[ -f "$O/scores/obj_st.json" ] || run $PY v3_object_only.py --view masked --question stitch --ctx 1.3 --mask_r 0.9 --batch 64 --jobs "$IMG:$O/pool.json:obj_st:$O"
[ -f "$O/scores/obj_mc.json" ] || run $PY v3_object_only.py --view masked --question mc     --ctx 1.3 --mask_r 0.9 --batch 64 --jobs "$IMG:$O/pool.json:obj_mc:$O"

# 4) Baselines on the same scene (divide-and-count audit + direct MLLM)
if [ -n "$WITH_BASELINES" ]; then
  [ -f "$O/a1_tile_audit.json" ] || run $PY a1_tile_audit.py --image "$IMG" --dets "$O/pool.json" --out_dir "$O"
  [ -f "$O/m1_direct_Qwen3-VL-8B-Instruct.json" ] || run $PY m1_direct.py --image "$IMG" --model Qwen/Qwen3-VL-8B-Instruct --out "$O/m1_direct_Qwen3-VL-8B-Instruct.json"
fi
echo "CLEAN3_DONE $O"
