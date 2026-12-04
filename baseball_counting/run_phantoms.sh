#!/usr/bin/env bash
# In-situ calibration by injection-recovery ("phantoms"). Run after run_all.sh.
#
#   STAGE=make     write the spiked images            (CPU, seconds)
#   STAGE=run      re-run the counting path on each   (GPU, ~2 h per image; ~17 GB each, so two
#                                                      images fit on one 48 GB GPU at a time)
#   STAGE=score    small GPU jobs on the finished runs (audit, direct question, context sensor,
#                  dose-response; ~1 h in total)
#   STAGE=analyse  every analysis, table and the final count   (CPU only, a few minutes)
#
# Usage: STAGE=make bash run_phantoms.sh
#        STAGE=run CUDA_VISIBLE_DEVICES=0 bash run_phantoms.sh 1 2 3 ...     (ids to run here)
#        STAGE=score CUDA_VISIBLE_DEVICES=0 bash run_phantoms.sh
#        STAGE=analyse bash run_phantoms.sh
#
# To check our numbers without a GPU: unpack the results cache (see README, "재현") and run
# STAGE=analyse only. It reads the stored model outputs (json) and recomputes everything.
#
# The spiked images we used are kept in outputs/phantom/ (spike*.png + spike*.json). Images
# 1-8 were drawn with an earlier revision of ph1_make_phantoms.py (same procedure, different
# order of random draws), so STAGE=make reproduces 9-16 and the transplants exactly and
# gives an equivalent random draw for 1-8. To reproduce our numbers skip STAGE=make.
set -e
D=outputs/phantom
mkdir -p $D logs

if [ "$STAGE" = make ]; then
  # round 1: standard addition (15 / 30 / 45 / 60 baseballs), free background or next to a ball
  for i in 1 2 3 4; do
    python ph1_make_phantoms.py --n_baseball $((15 * i)) --n_decoy 10 --n_blank 15 --seed $i --tag spike$i
  done
  # round 2: blur matched to natural balls of the same size, partly hidden behind natural balls
  for i in 5 6 7 8; do
    python ph1_make_phantoms.py --n_baseball 30 --n_decoy 10 --n_blank 20 --match_blur --occlude --seed $i --tag spike$i
  done
  # round 3: all in piles, small, heavily hidden
  for i in 9 10 11 12; do
    python ph1_make_phantoms.py --n_baseball 30 --n_decoy 10 --n_blank 20 --match_blur --occlude \
      --pile_frac 1.0 --vis_min 0.3 --d_min 0.3 --size_min 7 --size_max 16 --seed $i --tag spike$i
  done
  # round 4: phantom piles with known composition (tests the context estimator)
  for i in 13 14 15 16; do
    python ph1b_make_piles.py --seed $i --tag spike$i
  done
  # transplants: natural objects copied, unchanged, to free background (validity of pasting)
  python ph1c_make_transplants.py --n 60 --skip 0 --seed 1 --tag transplant1
  python ph1c_make_transplants.py --n 60 --skip 60 --seed 2 --tag transplant2
  # fully synthetic scenes with known truth, built from object-free background patches of the image
  python ph1d_make_scene.py --seed 1 --tag scene1
  python ph1d_make_scene.py --seed 2 --tag scene2 --n_baseball_piles 6 --n_marble_piles 10 --hide 0.5 --white 0.6 \
    --n_free_baseball 20 --n_free_decoy 30
  # scenes 3-12: stricter object-free background, varied composition; scene 13: background only
  i=3
  while read bp mp hide white fb fd; do
    python ph1d_make_scene.py --clean --cell 24 --seed $i --tag scene$i --n_baseball_piles $bp --n_marble_piles $mp \
      --hide $hide --white $white --n_free_baseball $fb --n_free_decoy $fd
    i=$((i + 1))
  done <<'EOT'
10 6 0.35 0.4 30 25
6 10 0.5 0.6 20 30
12 3 0.3 0.3 40 15
4 12 0.4 0.7 10 35
8 8 0.6 0.5 25 25
14 5 0.5 0.5 30 20
5 5 0.2 0.2 15 40
9 9 0.45 0.3 35 10
7 11 0.3 0.8 20 20
11 7 0.6 0.6 10 30
EOT
  python ph1d_make_scene.py --clean --cell 24 --seed 13 --tag scene13 --n_baseball_piles 0 --n_marble_piles 0 \
    --n_free_baseball 0 --n_free_decoy 0
  # scenes 14-17: the same recipe, but built from 12 + 12 source balls that no phantom was made from
  i=14
  while read bp mp hide white fb fd; do
    python ph1d_make_scene.py --clean --cell 24 --held_out --seed $i --tag scene$i --n_baseball_piles $bp --n_marble_piles $mp \
      --hide $hide --white $white --n_free_baseball $fb --n_free_decoy $fd
    i=$((i + 1))
  done <<'EOT'
10 6 0.35 0.4 30 25
6 10 0.5 0.6 20 30
12 4 0.4 0.5 35 15
5 11 0.3 0.7 15 30
EOT
  # scenes 18-23: 2 x 2 source control. The layouts of scenes 15 and 17 again, with seen sources only (18, 21),
  # unseen baseballs only (19, 22) and unseen other balls only (20, 23)
  i=18
  for seed in 15 17; do
    [ $seed = 15 ] && p="--n_baseball_piles 6 --n_marble_piles 10 --hide 0.5 --white 0.6 --n_free_baseball 20 --n_free_decoy 30" \
                   || p="--n_baseball_piles 5 --n_marble_piles 11 --hide 0.3 --white 0.7 --n_free_baseball 15 --n_free_decoy 30"
    for part in "" "--held_out --held_out_part baseball" "--held_out --held_out_part decoy"; do
      python ph1d_make_scene.py --clean --cell 24 --seed $seed --tag scene$i --group cross $p $part
      i=$((i + 1))
    done
  done
  # scenes 24-44: made after the first source-held-out test failed (scenes 14-17), to develop and then test
  # the object-only sensor. dev_*: source sets 1 and 2 (used during development); test*: a third source
  # set that no phantom, no earlier scene and no design decision has touched (--held_out_level 2).
  # *_small: balls down to 7.5 px; *_blind: baseballs under 11 px carry no stitching, as small balls are drawn.
  gen() { tag=$1; seed=$2; shift 2; python ph1d_make_scene.py --clean --cell 24 --seed $seed --tag $tag "$@"; }
  pp() { echo "--n_baseball_piles $1 --n_marble_piles $2 --hide $3 --white $4 --n_free_baseball $5 --n_free_decoy $6"; }
  SM="--size_min 7.5 --size_max 18"; C="--held_out --held_out_level 2"
  gen scene24 24 $(pp 10 6 0.5 0.4 30 25) --group dev_small $SM
  gen scene25 25 $(pp 6 10 0.6 0.6 20 30) --group dev_small $SM --held_out
  gen scene26 26 $(pp 8 8 0.5 0.5 25 25) --group dev_small $SM --held_out --held_out_part decoy
  gen scene27 27 $(pp 5 11 0.4 0.7 15 30) --group dev_small $SM --held_out --held_out_part baseball
  gen scene28 28 $(pp 8 8 0.4 0.5 25 25) --group test $C
  gen scene29 29 $(pp 11 5 0.3 0.6 30 20) --group test $C
  gen scene30 30 $(pp 5 10 0.5 0.4 20 30) --group test $C
  gen scene31 31 $(pp 9 7 0.45 0.7 15 25) --group test $C
  gen scene32 32 $(pp 9 7 0.5 0.5 30 25) --group test_small $C $SM
  gen scene33 33 $(pp 6 10 0.6 0.6 20 30) --group test_small $C $SM
  gen scene34 34 $(pp 12 4 0.4 0.4 35 15) --group test_small $C $SM
  gen scene35 35 $(pp 5 11 0.5 0.7 15 30) --group test_small $C $SM
  gen scene36 36 $(pp 10 6 0.3 0.5 30 25) --group test_blind $C $SM --blind_below 11
  gen scene37 37 $(pp 6 10 0.4 0.6 20 30) --group test_blind $C $SM --blind_below 11
  gen scene38 38 $(pp 9 7 0.3 0.5 30 25) --group dev_blind $SM --blind_below 11
  gen scene39 39 $(pp 6 9 0.4 0.6 20 30) --group dev_blind --held_out $SM --blind_below 11
  gen scene44 44 $(pp 6 9 0.4 0.6 20 30) --group dev_blind --held_out $SM --blind_below 11   # replaces 39 (see README)
  # *_matched: the probability that a baseball carries stitching follows the curve measured on the
  # illustration itself by tag and probe (h3_instrument.py: 11 / 37 / 76 / 96 % under 11, 14, 17 px and above)
  VIS="--vis 11:0.11,14:0.37,17:0.76,99:0.96"
  gen scene40 40 $(pp 10 6 0 0.4 30 25) --group dev_matched $SM $VIS
  gen scene41 41 $(pp 6 10 0 0.6 20 30) --group dev_matched --held_out $SM $VIS
  gen scene42 42 $(pp 9 7 0 0.5 30 25) --group test_matched $C $SM $VIS
  gen scene43 43 $(pp 6 10 0 0.6 20 30) --group test_matched $C $SM $VIS
  # scenes 45-48: JPEG copies of scenes 24, 38, 15 and 2 (one pass with the assignment image's own
  # quantisation tables and 4:2:0 chroma): are pasted scenes "too clean"?
  for p in 24:45 38:46 15:47 2:48; do python ph1e_jpeg_scene.py --src ${p%:*} --dst ${p#*:}; done
  # null images: the unmodified image again (run-to-run noise of the pipeline)
  python -c "from PIL import Image; im = Image.open('baseball_image.jpeg').convert('RGB'); [im.save('$D/null%d.png' % i) for i in (1, 2)]"
fi

if [ "$STAGE" = run ]; then
  for i in "$@"; do
    CORE=1 OUT=$D/run$i bash run_all.sh $D/spike$i.png > logs/spike$i.log 2>&1
    python v1_score.py --image $D/spike$i.png --pool $D/spike${i}_boxes.json --out_dir $D \
      --scorer mllm_mc --model Qwen/Qwen3-VL-8B-Instruct --ctx 1.6 --tag phantom_q3vl_spike$i
  done
  # the transplant and null images are run the same way:
  #   CORE=1 OUT=$D/trun1 bash run_all.sh $D/transplant1.png      (and trun2, nrun1, nrun2)
  # and the synthetic scenes (counting path + audit + direct question):
  #   bash ph11_run_scene.sh $(seq 1 48)
fi

if [ "$STAGE" = score ]; then
  ALL=$(ls $D | grep -oE '^run[0-9]+$' | sed 's/run//' | sort -n | tr '\n' ' ')
  bash ph4_scene_raters.sh $ALL                 # divide-and-count audit + direct question on spiked images
  bash ph7_context_sensor.sh $ALL               # MLLM context sensor: clean image, spiked images, scenes
  python ph8_dose_response.py                   # stitching dose-response + placebo
  bash ph13_sensor_ablation.sh                  # crop verifier against object-only views, on planted boxes
  bash ph14_object_sensor.sh clean $(for i in $ALL; do echo spike$i; done) \
    $(ls $D | grep -oE '^srun[0-9]+$' | sed 's/srun/scene/' | sort -V)        # object-only sensor on every pool
  SCENES="24 45 38 46 15 47 2 48" bash ph13_sensor_ablation.sh plain_mc mask_st_r09    # ... and on the JPEG copies
  # optional, needs an OpenAI-compatible server with a larger model (we used Qwen3.8-27B on vLLM):
  #   bash ph13_sensor_ablation.sh q38_st_r09; SCENES="24 45 38 46 15 47 2 48" bash ph13_sensor_ablation.sh q38_st_r09
  #   Q38_URL=http://127.0.0.1:18038/v1 bash ph14_object_sensor.sh clean $(ls $D | grep -oE '^srun[0-9]+$' | sed 's/srun/scene/')
  #       (the object-only sensor with the larger model on the pools of the image and of every scene -> obj_st_q38.json)
  #   see the headers of ph10_bigger_verifier.py and m1_direct.py (--base_url)
fi

if [ "$STAGE" = analyse ]; then
  # small linear algebra: many BLAS threads only slow it down
  export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
  python ph2_eval_phantoms.py                   # recovery by kind / size / visibility, raters
  python ph6_null_eval.py --extra outputs_dev   # null test, interference, replicate consensus
  python ph5_transplant_eval.py                 # transplant test
  python h3_instrument.py                       # bounds, context instrument, completeness -> final count
  python ph12_scene_calibration.py              # synthetic scenes: every estimator against known truth
  # second calibration: the same estimator with the object-only stitching sensor as the appearance class
  [ -f outputs/scores/obj_st.json ] && python h3_instrument.py --appearance object --tag h3_object \
    && python ph12_scene_calibration.py --h3 outputs/h3_object.json --out $D/scene_calibration_object.json
  [ -d $D/e1 ] && python ph13_sensor_eval.py     # appearance sensors on objects of known identity
  [ -f outputs/h3_object.json ] && python h4_red_witness.py     # a model-free colour statistic as a cross-check
  [ -f outputs/h3_object.json ] && python ph15_source_audit.py  # post hoc: which source balls carry the scene errors
  python ph9_direct_addition.py                 # do direct answers respond to added baseballs?
  [ -f $D/scores/phantom_q38_c1.6_spike1.json ] && python ph10_bigger_verifier.py   # 27B verifier vs 8B
  python g1_gsam.py --occluded                  # response matrix, rank condition
  python h2_partial_id.py --boot 20             # self-consistent context model (collapses below the lower bound)
  (cd ../report && python make_figures.py)      # figures, annotated image (outputs/final_count.png), numbers
  python summarize.py                           # outputs/summary.md
fi
