#!/bin/bash
# MLLM context sensor (v2_context.py) on the clean image and on spiked images.
# usage: bash ph7_context_sensor.sh 13 14 15 16
set -u
python h3_instrument.py --boot 5 --tag h3_objects > /dev/null       # writes outputs/phantom/objects/*.json
python v2_context.py --pool outputs/phantom/objects/clean.json --tag ctx_q3vl --out_dir outputs
for i in "$@"; do
  python v2_context.py --image outputs/phantom/spike$i.png --pool outputs/phantom/objects/spike$i.json \
    --tag ctx_q3vl_spike$i --out_dir outputs/phantom
done
for f in outputs/phantom/objects/scene*.json; do          # synthetic scenes
  s=$(basename $f .json)
  python v2_context.py --image outputs/phantom/$s.png --pool $f --tag ctx_q3vl_$s --out_dir outputs/phantom
done
