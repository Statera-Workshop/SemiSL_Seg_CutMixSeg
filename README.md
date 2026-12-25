# SemiSL_Seg_CutMixSeg (S validation failed - help wanted)

<!-- registry:begin (Physical AI Model Taxonomy & Registry v1.3, 13.5) -->
| Registry field | Value |
| --- | --- |
| Primary function | `perception.semantic_segmentation` |
| Learning paradigm (method) | semi_supervised |
| weights_origin | workshop (trained here) |
| evidence_level | smoke |
| S verdict | **fail**, seed repeats 1/4 pass (see table below) |
| Training / inference / checkpoint / functional validation | S check only / not_tested / not published / not_tested |
<!-- registry:end -->

> **Status: S validation failed.** In our short first-pass check this model did not converge, or did not beat
> the trivial reference below. The code and the result are published so that the attempt is visible; this is
> not yet a working reference implementation.

## What failed

- Verdict: **fail** - not above the supervised-only reference
- val mIoU (19 classes): **0.2962** (reference: 0.3111)
- Training loss, first 10 % -> last 10 % of steps: 0.94189 -> 0.23389
- Re-check with 10x training steps: **pass** - val mIoU (19 classes) = 0.3256 (reference 0.3014)
- Our setup is a small, simplified benchmark with a fixed budget and no tuning (see the docstring of the
  script in `code/`), so the cause may be our simplification rather than the method.

## Help wanted: making it converge

Have you trained this model successfully, or can you see what our setup is missing? We would be glad to hear
from you. Please open an **issue** or a **pull request** with:

- the settings (learning rate, schedule, batch size, number of steps) or code changes that made it converge,
- the data you used and the result you obtained,
- any known pitfalls of the method.

Contributions that reach a pass will be credited in this README.

Part of the *Physical AI* model library of **Statera-Workshop** (PAI-SG Phase 3).

| | |
| --- | --- |
| Check level | **S - first-pass check**: the model runs and converges on a small benchmark under a short fixed budget. Not a performance claim; the detailed verification follows later. |
| What was run | trained here (short fixed budget) |
| Data | KITTI-STEP 96x320, 10 % labelled |
| Verdict | **fail** - not above the supervised-only reference |
| Metric | val mIoU (19 classes) = **0.2962** (reference: chance / trivial baseline = 0.3111) |
| Training loss, first 10 % → last 10 % | 0.94189 → 0.23389 |
| Compute | 0.026 GPU-h on one RTX 4090, seed 777 |
| Seed repeats (778-781) | 1/4 pass |

![training loss](results/curve.png)

## Notes

CutMix-Seg (French et al. 2020): mean teacher (0.99); the student on CutMix of two unlabelled frames matches the CutMix of teacher predictions (CE on confident pixels, p > 0.95); 502 labelled / 4525 unlabelled frames; 4000 steps; seed 777

## Method and Workshop deviations

See the docstring at the top of `code/semisl_b.py`: it names the paper, what is implemented, and every simplification.

## Run

```bash
# 1. data (see code/prep_*.py where present), 2. the check:
python code/semisl_b.py --model cutmix_seg
python - <<'EOF'
import json; print(json.load(open("runs/semib_cutmix_seg/result.json")))
EOF
```

`code/common.py` holds the shared logger, the S pass rule and the reference metrics.

## Licence

Code of this repository: MIT (see LICENSE). Pretrained weights, datasets and third-party code that the scripts
download keep their own licences; check them before redistribution or commercial use.
