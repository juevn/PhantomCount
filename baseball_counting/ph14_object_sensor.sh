#!/usr/bin/env bash
# Object-only stitching sensor (v3_object_only.py) on the whole candidate pool of a run.
# Usage: CUDA_VISIBLE_DEVICES=0 bash ph14_object_sensor.sh clean spike1 ... spike16 scene1 ... scene39
#        (about 3 minutes per pool; writes <run>/scores/obj_st.json)
# Optional robustness check with a larger model on an OpenAI-compatible server (no local GPU):
#        Q38_URL=http://<host>:<port>/v1 bash ph14_object_sensor.sh clean scene28 ...   (writes obj_st_q38.json)
D=outputs/phantom
T=obj_st
EXTRA="--batch 48"
if [ -n "$Q38_URL" ]; then T=obj_st_q38; EXTRA="--model ${Q38_MODEL:-qwen3.8-27b} --base_url $Q38_URL --workers ${Q38_WORKERS:-4}"; fi
for j in "$@"; do
  case $j in
    clean)  J="baseball_image.jpeg:outputs/pool.json:$T"; O=outputs ;;
    spike*) i=${j#spike}; J="$D/spike$i.png:$D/run$i/pool.json:$T"; O=$D/run$i ;;
    scene*) i=${j#scene}; J="$D/scene$i.png:$D/srun$i/pool.json:$T"; O=$D/srun$i ;;
    *) echo "unknown job $j"; continue ;;
  esac
  python v3_object_only.py --jobs $J --out_dir $O --view masked --question stitch --ctx 1.3 --mask_r 0.9 $EXTRA
done
