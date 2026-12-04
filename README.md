# PhantomCount: In-Situ Calibration of MLLM Object Counters

**CSED603 Vision & Language (2026 Fall) — Extra Credit: Count Baseballs**  
*Jueun Kim*

[![Report PDF](https://img.shields.io/badge/Report-PDF%20(9p)-blue)](report/main.pdf)

<p align="center">
  <img src="report/fig/teaser.png" width="96%" alt="Teaser: Final result (228 baseballs) and PhantomCount calibration"/>
</p>

## Final Result on `baseball_image.jpeg`

- **Final count:** **228 baseballs** (honest range **174–249**, Prop. 1 appearance bounds **[112, 313]**)
- **Zero human labels, zero human counts, zero manual box edits**
- **Clean 3-model open-weight pipeline:** `Molmo2-8B` + `Rex-Omni` + `Qwen3-VL-8B` (masked factorized sensor)
- **Annotated deliverable:** [`baseball_counting/outputs/final_count.png`](baseball_counting/outputs/final_count.png) & [`final_count.json`](baseball_counting/outputs/final_count.json)

---

## Method Overview

<p align="center">
  <img src="report/fig/pipeline.png" width="98%" alt="4-Stage 3-Model Counting Pipeline"/>
</p>

1. **In-Situ Calibration (PhantomCount):** Paste known baseballs (**S**), stitch-erased *blanks* (**W**), and other balls (**O**) into copies of the target image and re-run the counter to measure recovery and diagnose reference-class impurity ($1/(1-\varepsilon)$ inflation law, Prop. 3).
2. **Multi-Zoom Localization:** `Molmo2-8B` (pointing) and `Rex-Omni` (detection) across 4 tile zooms ($4\text{--}10\times$); keep balls detected $\ge 2$ times.
3. **Background-Masked Factorized Sensor:** Mask everything outside $r=0.9$ ball radii with flat grey, then query `Qwen3-VL-8B` with two complementary object-only prompts (**ball identity** $\times$ **visible stitching**) plus an object-only lightness gate. This cuts false stitching to $\le 1\%$ on white marbles and $0/0/6\%$ on coloured decoys (sets A/B/C).
4. **Size-Stratified Context & Resolution Limit:** Estimate the plain-baseball share $\lambda$ within $K=4$ size quartiles from S and O neighbours, explicitly flagging balls $<10.6\,\text{px}$ (where 4:2:0 JPEG compression erases thin seams) as an unresolved range.

---

## Main Benchmark Across 55 Known-Truth Scenes

Mean relative count error (%) across Development (31 scenes), Set B (4), Set C (12), and **8 untouched Virgin JPEG test scenes** (4:2:0 JPEG compression matching the assignment image; `D+JPEG` uses never-before-used Set D baseballs):

| Method | Dev (31) | Set B (4) | Set C (12) | C+JPEG (4) | D+JPEG (4) | Virgin all (8) |
|---|---:|---:|---:|---:|---:|---:|
| Direct question, best MLLM | 30.1 | 34.1 | 35.5 | 49.2 | 47.6 | 48.4 |
| CountGD++, best setting | 21.5 | 16.8 | 24.7 | -- | -- | -- |
| Uncalibrated 10-model ensemble | 59.1 | 58.9 | 68.2 | -- | -- | -- |
| Divide-and-count audit (Qwen3-VL tiles) | 20.8 | 16.6 | 15.3 | 18.3 | 3.7 | 11.0 |
| Unmasked fused cues (10-model, calibrated) | 20.2 | 33.5 | 21.6 | -- | -- | -- |
| Single-prompt masked sensor (10-model, strata) | 6.4 | 1.4 | 13.5 | -- | -- | -- |
| 3-model + factorized sensor, pooled over sizes | 7.3 | 3.3 | 14.8 | 17.5 | 21.2 | 19.3 |
| **3-model + factorized sensor, size strata (ours)** | **6.9** | **3.5** | **8.2** | **11.0** | **9.0** | **10.0** |
| *Prop. 1 bounds contain truth* | *31/31* | *4/4* | *12/12* | *4/4* | *4/4* | *8/8* |

Across all 55 non-empty scenes, Prop. 1 bounds achieve **55/55 (100%)** coverage, and across all 20 scenes with an unresolved small-ball quartile, the unresolved range achieves **20/20 (100%)** coverage.

---

## Quick Start

### 1. Environment Setup
```bash
conda create -n vlcount python=3.10 -y && conda activate vlcount
pip install --no-deps -r baseball_counting/requirements.lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
# Rex-Omni requires transformers==4.51.3 in a side directory:
pip install --target /path/to/tf451 "transformers==4.51.3"
export REX_PYTHONPATH=/path/to/tf451
```

### 2. Run the Standalone 3-Model Counter (GPU)
```bash
cd baseball_counting
CUDA_VISIBLE_DEVICES=0 bash run_clean3.sh baseball_image.jpeg outputs_clean3
python h5_clean3.py --clean_dir outputs_clean3 --mode 3model --out outputs/h5_clean3_standalone.json
```

### 3. Recompile the Report
```bash
cd report
tectonic main.tex
```

For full details on all scripts, phantom rounds, baseline comparisons, and offline CPU reproduction from the results archive, see [`baseball_counting/README.md`](baseball_counting/README.md) and [`report/main.pdf`](report/main.pdf).

---

## Repository Layout

```text
.
├── README.md
├── baseball_counting/
│   ├── run_clean3.sh          # Standalone 3-model pipeline (Molmo2 + Rex-Omni + Qwen3-VL-8B)
│   ├── h5_clean3.py           # Factorized object-only 3-class + size-stratified estimator
│   ├── v3_object_only.py      # Background-masked (r=0.9) mc & st sensor
│   ├── run_all.sh             # Initial 10-model baseline pipeline
│   ├── run_phantoms.sh        # Spike, Blank, Recover calibration & scene evaluation
│   ├── baseball_image.jpeg    # Target assignment illustration
│   ├── outputs/               # Final annotated image, boxes JSON, and v3 result summaries
│   └── README.md              # Detailed Korean documentation & script reference
└── report/
    ├── main.tex / main.pdf    # CVPR-format report (7p main + 1p refs + 2p supplementary)
    ├── make_figures.py        # Quantitative figures, tables, and LaTeX number macros
    ├── make_diagrams.py       # Vector overview & 4-stage pipeline figures
    └── fig/                   # Generated PDF/PNG figures
```
