# Validation framework

A realistic-looking video is not necessarily physically or biologically accurate, and an accurate synthetic video
is not necessarily useful for training. The pipeline therefore validates at four separate levels. The goal is to show
that adding Cosmos to a physics simulator produces better training data for real-world Atlantic sturgeon conservation.

| Layer | What is tested | Reference | Implemented in |
|---|---|---|---|
| 1. Physical accuracy | Does the simulated environment behave correctly? | Physical equations, measured inputs | `validate/metrics.py: layer_physical` |
| 2. Biological accuracy | Does the sturgeon look and move correctly? | Cited literature (and, later, real footage and experts) | `layer_biological` |
| 3. Annotation fidelity | Does Cosmos preserve the simulator's ground truth? | Original simulation outputs | `layer_annotation` + `models_infer.py` |
| 4. Real-world usefulness | Does synthetic data improve detection of real sturgeon? | Held-out real footage | `detector_experiment.py` |

Layer 4 is the one that ultimately demonstrates scientific and commercial value, and it is the one blocked on data.

## Acceptance criteria

Proposed engineering targets, fixed before generating data (`configs/acceptance.yaml`). They are not established
scientific standards.

| Metric | Measurement | Target |
|---|---|---|
| Segmentation fidelity | IoU between SAM2's mask of the fish in the enhanced video (box prompt from ground truth, dilated 15%) and the simulator mask | >= 0.90 |
| Object count consistency | animals added or removed by Cosmos: Grounding DINO "a fish." detections per frame. *Added* = more than both the original footage and the ground truth show; *removed* = fewer than both | 0 |
| Body proportion deviation | change in mask length/depth ratio (minimum-area rectangle) vs ground truth | <= 5% |
| Temporal consistency | frames without a major anomaly (IoU < 0.5, robust frame-difference z > 4, or detection-count jump) | >= 98% |
| Telemetry completeness | missing or non-finite telemetry values | 0% |
| Timestamp synchronisation | telemetry time vs video frame index, frame counts of all videos | within 1 frame |
| Biological realism | independent expert assessment (`docs/expert_review_form.md`) | >= 4/5 (pending) |
| Visual realism | blind human A/B evaluation versus simulator (`s2r blind-study`) | one-sided binomial p < 0.05 (pending) |

### Environment fidelity (added after the first run)

The first run showed that Cosmos removes the measured turbidity, so two descriptive metrics were added:

* **Global RMS contrast**, enhanced vs original.
* **Edge density where the physical transmission is < 1%**: structure Cosmos draws that no camera could see.

`s2r recompose` produces a `dse_phys` variant that re-applies the measured optics to the Cosmos frames. All variants
are scored with the same metrics.

### Why the measurement models are trustworthy enough

SAM2, Grounding DINO and Depth Anything are used as fixed external instruments. They are also run on the *original*
simulation, where the exact ground truth is known. That gives each instrument's own error floor (for example "SAM2
reaches IoU 0.9x on frames whose true mask we know"), and the enhanced-video score is reported next to it. The brief
suggests calibrating SAM2 against manually annotated samples as well; that needs people and is listed as future work.

## Layer 1: physical checks

* Hydrostatic pressure at the Bar30 location vs p_atm + rho g z with TEOS-10 density.
* Depth the autopilot would report (fixed 1025 kg/m3) vs true depth: exposes the density-setting bias.
* PhysX self-consistency: position vs integrated velocity, yaw vs integrated yaw rate.
* Vehicle limits: speed vs measured BlueROV2 Heavy maximum, thrust vs saturation limits, IMU reads +g at hover.
* Optics: the beam attenuation is *recovered from the exported 8-bit frames* and compared with the coefficient
  derived from MWRA Secchi/Kd data. Every 8th frame keeps its linear daylight pass A, lamp pass L and range r. Each
  well-conditioned pixel is inverted from I = (A + L t) t + B (1 - t), using only pixels where that curve is
  monotonic and the object differs from the veil by >= 0.02. A forward-model residual is also reported.

## Layer 2: biological checks

Measured on the generated mesh and the logged motion, compared with cited ranges: total length, max depth/FL,
FL/TL, swimming speed in BL/s, Strouhal number of the rendered tail motion, depth range. Every parameter without a
source (`kind: not_found`) is listed in the report as an explicit assumption. Expert review is pending.

The model does **not** claim biologically accurate behaviour: the path, the undulation envelope, the tailbeat
frequency and the height above the bottom are configured or derived from general fish-swimming theory and juvenile
sturgeon of other species. No kinematic data for adult Atlantic sturgeon were found.

## Layer 4: the A/B/C/D experiment

Four identical detectors (torchvision Faster R-CNN MobileNetV3-FPN, same schedule and image budget):

| Arm | Training data |
|---|---|
| A | Real footage only (baseline) |
| B | Physics simulator only (synthetic baseline) |
| C | Physics simulator + Cosmos (proposed) |
| D | Real footage + Cosmos-enhanced synthetic (hybrid) |

All arms are tested on the same held-out real footage, split by **recording session**, never used for training or
tuning. Reported: AP50, precision and recall at 0.5, share of images with a false positive, and the same on the
low-visibility subset. If D beats A consistently, synthetic data adds value; if C beats B, Cosmos adds value.
A comparable methodology (synthetic data from OceanSim evaluated against real sea-urchin detection) is cited in the
project brief as precedent (OceanSim authors, arXiv, September 2026; not independently verified here).

### Real data status

| Source | Status (2026-11-28) |
|---|---|
| FathomNet | Queried via its API: 0 images for *Acipenser* / Acipenseridae among 3,002 annotated concepts |
| NOAA Fisheries, USFWS, NOAA video archive | Not yet requested |
| Massachusetts DMF, New England Aquarium | Potential footage and expert review; not yet contacted |

The biggest unresolved dependency is enough independently annotated real Atlantic sturgeon footage for a
statistically robust benchmark. Until then layer 4 is reported as PENDING, and only a smoke test of the code path
(synthetic frames standing in for real ones, clearly labelled as meaningless) is run.

## Blind study

`s2r blind-study <experiment>` writes `outputs/<exp>/blind_study.html` (pairs in random left/right order) and a
separate `blind_study_key.json`. Raters export `votes.json`; `validate.blind_study.analyse()` runs the binomial test.
