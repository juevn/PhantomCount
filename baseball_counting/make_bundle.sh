#!/usr/bin/env bash
# Pack the submission: (1) code, (2) results cache = every stored model output (json) plus the
# spiked / synthetic images, so that `STAGE=analyse bash run_phantoms.sh` works without a GPU.
# Usage: bash make_bundle.sh        (writes ../baseball_counting_code.zip and ../baseball_counting_results.tar.gz)
set -e
cd "$(dirname "$0")"
rm -f ../baseball_counting_code.zip ../baseball_counting_results.tar.gz
( cd .. && zip -q -r baseball_counting_code.zip \
    baseball_counting/*.py baseball_counting/*.sh baseball_counting/README.md \
    baseball_counting/requirements.txt baseball_counting/requirements.lock.txt \
    baseball_counting/baseball_image.jpeg \
    baseball_counting/outputs/final_count.png baseball_counting/outputs/final_count.json \
    baseball_counting/outputs/summary.md \
    report/main.tex report/main.pdf report/refs.bib report/numbers.tex report/scene_table.tex \
    report/sensor_table.tex report/sensor_compact_table.tex report/fix_table.tex report/fix_summary_table.tex \
    report/make_figures.py report/make_diagrams.py report/cvpr.sty report/ieeenat_fullname.bst report/fig )
{ find outputs outputs_dev outputs_clean3 -name '*.json' 2>/dev/null
  find outputs/phantom -maxdepth 1 \( -name '*.png' -o -name '*.jpg' \)
  echo outputs/final_count.png; } | sort -u > /tmp/bundle_list.$$
tar -czf ../baseball_counting_results.tar.gz -T /tmp/bundle_list.$$
rm -f /tmp/bundle_list.$$
ls -la ../baseball_counting_code.zip ../baseball_counting_results.tar.gz
