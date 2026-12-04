#!/usr/bin/env bash
# Scene-level raters on the spiked images: divide-and-count audit and the direct question.
# Usage: CUDA_VISIBLE_DEVICES=0 bash ph4_scene_raters.sh 1 3 5 ...   (spike ids)
D=outputs/phantom
for i in "$@"; do
  python a1_tile_audit.py --image $D/spike$i.png --dets $D/run$i/f1_fusion.json --out_dir $D/run$i
  for m in Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen2.5-VL-7B-Instruct allenai/Molmo2-8B; do
    python m1_direct.py --image $D/spike$i.png --model $m --samples 1 --out $D/run$i/m1_direct_$(basename $m).json
  done
done
