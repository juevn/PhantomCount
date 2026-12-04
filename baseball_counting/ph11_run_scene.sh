#!/usr/bin/env bash
# Run the counting path, the divide-and-count audit, the direct question and the object-only
# sensor on synthetic scenes.
# Usage: CUDA_VISIBLE_DEVICES=0 bash ph11_run_scene.sh 3 7 11     (scene ids; ~1.5-2 h each)
#        ... ph11_run_scene.sh obj21 ctx21                        (only the object-only sensor /
#                                                                  only the MLLM context sensor on scene 21)
D=outputs/phantom
for i in "$@"; do
  case $i in
    e1)   bash ph13_sensor_ablation.sh >> logs/e1_queue.log 2>&1; continue ;;     # sensor comparison on planted boxes
    e1jpeg) SCENES="24 45 38 46 15 47 2 48" bash ph13_sensor_ablation.sh plain_mc mask_st_r09 >> logs/e1_queue.log 2>&1
          continue ;;                                                             # the same on JPEG copies of scenes (45-48)
    obj*) bash ph14_object_sensor.sh scene${i#obj} >> logs/synth${i#obj}.log 2>&1; continue ;;
    ctx*) j=${i#ctx}    # needs $D/objects/scene$j.json, written by h3_instrument.py
          python v2_context.py --image $D/scene$j.png --pool $D/objects/scene$j.json --tag ctx_q3vl_scene$j --out_dir $D >> logs/synth$j.log 2>&1
          continue ;;
  esac
  CORE=1 OUT=$D/srun$i bash run_all.sh $D/scene$i.png > logs/synth$i.log 2>&1
  python a1_tile_audit.py --image $D/scene$i.png --dets $D/srun$i/f1_fusion.json --out_dir $D/srun$i >> logs/synth$i.log 2>&1
  for m in Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen2.5-VL-7B-Instruct allenai/Molmo2-8B; do
    python m1_direct.py --image $D/scene$i.png --model $m --out $D/srun$i/m1_direct_$(basename $m).json >> logs/synth$i.log 2>&1
  done
  bash ph14_object_sensor.sh scene$i >> logs/synth$i.log 2>&1
  rm -f $D/srun$i/scores/dense_*.npz          # feature cache of the dense probe (0.7 GB), not needed afterwards
  echo SCENE_RUN_DONE >> logs/synth$i.log
done
