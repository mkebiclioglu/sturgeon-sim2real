# First experiment: `poc_small` (2026-11-28)

Two 5-second clips (121 frames, 24 fps), one per water preset, run end to end on RunPod with
`configs/experiments/poc_small.yaml`. Full machine-readable report: `outputs/poc_small/validation_report.json`
(regenerate with `s2r validate`). Targets are the proposed engineering criteria in `configs/acceptance.yaml`.

![Boston Harbor, frame 60](img/boston_harbor_aug_frame60.jpg)

*Boston Harbor (c = 2.76 1/m, visibility 1.7 m).*

| Position | Panel |
|---|---|
| Top left | Original simulation |
| Top right | Cosmos3 (depth + seg + edge) |
| Bottom left | Segmentation control |
| Bottom right | Cosmos output with the measured water re-applied (`dse_phys`) |

![Massachusetts Bay, frame 60](img/mass_bay_oct_frame60.jpg)

*Massachusetts Bay at 30 m (c = 0.81 1/m, visibility 6 m), same layout.*

## Cost and runtime

| Stage | Hardware | Wall time | Cost |
|---|---|---|---|
| Simulation, 2 clips (incl. Isaac Sim install) | RTX 5080 / 5090 (community) | 13-15 min | $0.10-0.15 |
| Cosmos3-Nano, 2 clips x 1 variant + measurement models | H100 80GB (secure) | 15 min | $1.11 |
| Measurement models only (`s2r measure`) | RTX 4090 | 4.3 min | $0.06 |
| Whole project including development, debugging and the second variant | 12 pods | | $3.29 |

* **Cosmos generation:** 210-300 s per clip at 832x480, 121 frames, 35 steps, with 3-4 controls on one H100.
* **Startup:** the 35 GB checkpoint downloaded in 2 min and the server was ready 70 s later.

## Reproducibility

The simulation was run twice on different GPU models (RTX 5080 and RTX 5090) with the same seed:

* `telemetry.csv`: byte-identical.
* Semantic maps: identical.
* RGB frames: differ by 0.002-0.08 grey levels on average (max 12), from renderer sampling noise.

## Layer 1: physical accuracy

| Check | Boston Harbor | Mass Bay | Target |
|---|---|---|---|
| Hydrostatic pressure at the sensor vs p_atm + rho g z | 5e-5 mbar | 5e-5 mbar | < 0.01 |
| Position vs integrated PhysX velocity (max) | 0.08 mm | 0.07 mm | < 5 mm |
| Yaw vs integrated yaw rate (max) | 0.25 deg | 0.19 deg | < 0.5 deg |
| IMU specific force at hover | 9.810 m/s^2 | 9.810 m/s^2 | ~ g |
| ROV speed / thrust within BlueROV2 Heavy limits | yes | yes | |
| Depth readout bias (autopilot density 1025 vs TEOS-10 in-situ) | -0.0350 m (predicted -0.0349) | -0.0091 m (predicted -0.0091) | info |
| **Beam attenuation recovered from exported 8-bit frames** | R 2.63 vs 2.67 (1.8%), G 2.80 vs 2.81 (0.5%), B too dark | G 0.811 vs 0.814 (0.4%), B 0.935 vs 0.943 (0.8%), R too dark | < 10% |
| Image-formation forward residual | 0.42 levels | 0.46 levels | < 3 |

The optics check is the strongest result of this layer. Starting from the MWRA Secchi depth and Kd, the derived
attenuation is recovered from the final exported video frames to within 2%. This uses the saved linear daylight and
lamp passes and the exact image-formation equation. The channels marked "too dark" are physically expected: blue
light in turbid harbour water, and red light at 30 m, are attenuated below what an 8-bit camera can resolve.

## Layer 2: biological accuracy

* **Passed:** total length, max depth / FL (0.131 vs cited 0.13-0.16), FL / TL (0.851 vs 0.877), speed 0.5 BL/s,
  Strouhal number 0.30 of the rendered tail motion, and depth inside the occupied range.
* **Explicit assumptions with no source:** body width/depth ratio, and height above the bottom.
* **Pending:** the expert review ([form](expert_review_form.md)).

## Layer 3: annotation fidelity (Cosmos vs simulator ground truth)

Three Cosmos variants were evaluated:

* **`dse`:** depth + seg + edge controls.
* **`dseb`:** `dse` plus a blur control made from the physically rendered footage.
* **`dse_phys`:** the `dse` output with the measured water optics re-applied using the simulator's range, on CPU,
  as a post-process.

| Clip | Variant | Seg. IoU (target >= 0.90) | SAM2 floor on original | Animals added/removed (0) | Body proportion dev. (<= 5%) | Temporal OK (>= 98%) | Global contrast vs original |
|---|---|---|---|---|---|---|---|
| Harbor | dse | 0.829 | 0.814 | 3 added | 2.2% | 97.5% | 35.5x |
| Harbor | dseb | 0.831 | 0.814 | 3 added | 2.5% | 98.4% | 31.1x |
| Harbor | dse_phys | 0.786 | 0.814 | 4 removed* | 3.4% | 86.8%* | 1.8x |
| Mass Bay | dse | 0.751 | 0.933 | 0 | 1.8% | 100% | 14.3x |
| Mass Bay | dseb | 0.759 | 0.933 | 0 | 1.7% | 100% | 13.4x |
| Mass Bay | dse_phys | 0.882 | 0.933 | 0 | 5.8% | 99.2% | 2.8x |

\* With the measured turbidity restored, the real fish falls below the detector's threshold in a few frames. This is
the physics of 1.7 m visibility, not an animal removed by Cosmos.

What the numbers say:

1. **Geometry is mostly preserved.**
   - Body proportions changed by about 2% in the pure Cosmos variants.
   - Fish position and pose follow the controls.
   - In the turbid harbour, the segmentation IoU on Cosmos output (0.83) matches what SAM2 achieves on the original
     simulation (0.81). Within the precision of the instrument, Cosmos did not distort the fish there.
2. **The fish gets slimmer in clear water.** In Mass Bay, IoU drops from the instrument's 0.93 to 0.75, because
   Cosmos draws the sturgeon slimmer and with finer fins than the mesh. Visible in the image above.
3. **Cosmos invents one animal in the harbour.** It adds a flatfish-like object near the bottom in the last frames,
   detected as a second animal in 3 frames. This fails the "0 animals added" criterion.
4. **Cosmos removes the measured turbidity.**
   - Global contrast rises 14-35x.
   - The harbour output shows the water surface and a seabed far beyond the 1.7 m physical visibility.
   - Adding a blur control from the hazy footage (`dseb`) barely changed this through the vLLM-Omni path, which
     cannot weight controls.
   - Re-applying the measured optics (`dse_phys`) restores physically consistent visibility. In Mass Bay it also
     brings segmentation IoU back to 0.88, near the 0.93 instrument floor, while keeping Cosmos' fish and sediment
     textures.
5. **The CLIP "real photo" proxy is not usable.** It rates the hazy teal Mass Bay simulation as a real photograph
   with p = 0.995. The blind human study (`s2r blind-study`) remains the acceptance test for visual realism.

Timestamps, frame counts and telemetry completeness passed for every clip.

## Layer 4: real-world usefulness

Not run. No independently annotated real Atlantic sturgeon footage was available (FathomNet: 0 images for
*Acipenser*). The A/B/C/D harness ran end to end as a smoke test, with synthetic frames standing in for real ones;
its numbers are meaningless by construction.

## Conclusions from the proof of concept

1. **The simulator works as an authoritative, reproducible source of ground truth.** It produces:
   - water optics consistent with MWRA measurements to within 2%
   - self-consistent PhysX telemetry
   - geometrically exact sturgeon masks and keypoints
2. **Cosmos3 transfer makes the footage look far more like real video,** while keeping the animal's position,
   proportions and timing.
3. **It does not respect the measured water clarity, and it occasionally adds content.** As configured here it is
   not acceptable as a drop-in replacement for physically grounded footage. Physics-consistent recomposition
   (`dse_phys`) is a cheap way to keep the measured optics.
4. **Next steps, in order:**
   1. Obtain real annotated sturgeon footage (NOAA, USFWS, Massachusetts DMF, New England Aquarium) and run layer 4.
   2. Try per-control weights through the native Cosmos Framework path (higher blur/vis weight, lower edge weight).
   3. Run the blind human study.
   4. Get expert review of the sturgeon model.
   5. Scale to the 100-clip target once the criteria above are met.

## Known issues found along the way

* **Isaac Sim 5.1 drivers:** it crashed in `rtx.scenedb` on driver 595.112. It works on 570-580, so the pipeline
  pins CUDA 12.8-13.0 hosts.
* **Lost sturgeon labels:** Isaac Sim's segmentation annotator dropped the label of the deforming sturgeon mesh in
  most frames. The pipeline therefore builds the sturgeon mask geometrically: it rasterises the mesh and checks
  agreement with the renderer's depth. The annotator's disagreement is reported in `clip_meta.json` (`fish_mask_qa`).
* **Light switching:** setting a light's intensity to 0 between render passes was not honoured by RTX; visibility
  toggling is used instead.
* **Unreliable community hosts:** one community host had a GPU that could not initialise CUDA, and one downloaded at
  3 MB/s. The simulation stage now checks CUDA first and retries once on a new pod.
