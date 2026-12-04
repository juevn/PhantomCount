#!/usr/bin/env bash
# Appearance sensors compared on objects of known identity (planted boxes of the 16 spiked images
# and of synthetic scenes; third-set scenes 28-35 are the untouched test): the crop verifier's view against object-only views.
# Usage: CUDA_VISIBLE_DEVICES=0 bash ph13_sensor_ablation.sh [variant ...]     (~5 min per variant)
#        python ph13_sensor_eval.py                                            (CPU; table + json)
D=outputs/phantom
mkdir -p $D/e1/scores logs
run() { # name, extra args for v3_object_only.py
  n=$1; shift
  J=""
  for i in $(seq 1 16); do
    [ -f $D/e1/scores/e1_${n}_spike$i.json ] || J="$J $D/spike$i.png:$D/spike${i}_boxes.json:e1_${n}_spike$i"
  done
  for i in ${SCENES:-2 6 15 17 18 19 20 21 22 23 28 29 30 31 32 33 34 35}; do
    [ -f $D/e1/scores/e1_${n}_scene$i.json ] || J="$J $D/scene$i.png:$D/scene${i}_boxes.json:e1_${n}_scene$i"
  done
  [ -z "$J" ] || python v3_object_only.py --jobs $J --out_dir $D/e1 "$@" >> logs/e1_$n.log 2>&1
}
[ $# -eq 0 ] && set -- plain_mc plain_st mask_mc mask_st mask_st448 mask_st_r09
for spec in "$@"; do
  case $spec in
    plain_mc)     run plain_mc --view plain --question mc --ctx 1.2 ;;                       # the pipeline's tight crop
    plain_st)     run plain_st --view plain --question stitch --ctx 1.3 ;;                   # new question, old view
    mask_mc)      run mask_mc --view masked --question mc --ctx 1.3 --mask_r 1.05 ;;         # old question, new view
    mask_st)      run mask_st --view masked --question stitch --ctx 1.3 --mask_r 1.05 ;;
    mask_st448)   run mask_st448 --view masked --question stitch --ctx 1.3 --mask_r 1.05 --size 448 ;;
    mask_st_r09)  run mask_st_r09 --view masked --question stitch --ctx 1.3 --mask_r 0.9 ;;  # the sensor we use
    q38_st_r09)   run q38_st_r09 --view masked --question stitch --ctx 1.3 --mask_r 0.9 \
                      --model qwen3.8-27b --base_url ${Q38_URL:-http://127.0.0.1:18038/v1} ;;   # optional: same sensor, larger model (server)
  esac
done
