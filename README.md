# sturgeon-sim2real

**Proof of concept.** Two simulated 5-second clips with detailed ground truth, not a training dataset. Turning it
into one needs many more clips with more varied ROV motion and fish behaviour; see [what is not yet passed](#results-of-the-first-experiment).

Synthetic underwater observation data for the **Atlantic sturgeon** (*Acipenser oxyrinchus oxyrinchus*) in
Massachusetts coastal waters. A physics simulator (NVIDIA Isaac Sim with the OceanSim underwater image-formation
model) generates footage from a simulated **BlueROV2** together with physically meaningful ground truth. **NVIDIA
Cosmos3** then acts as a photorealism layer, and a four-layer validation framework measures whether the enhanced
footage keeps the simulator's annotations intact.

The two clips, one in Boston Harbor conditions and one in Massachusetts Bay conditions, ran end to end on rented
GPUs for a few dollars.

> The simulator is the authoritative source of physical ground truth. Cosmos only changes appearance; every
> annotation comes from the simulator, and layer 3 of the validation measures how much Cosmos disturbs it.

## What it produces

For each clip (`outputs/<experiment>/<clip>/`, details in [docs/METADATA.md](docs/METADATA.md)):

* **Footage:** original simulation MP4 + lossless PNG frames (1280x720, 24 fps) and the Cosmos-enhanced MP4 (832x480).
* **Annotations:** metric depth maps, semantic and instance segmentation, COCO masks, boxes and 7 body keypoints.
* **Timestamped metadata:**
  - ROV pose and velocity from PhysX
  - camera pose and intrinsics
  - simulated Bar30 pressure, depth and temperature
  - simulated 240 Hz IMU and thruster commands
  - sturgeon pose, speed, size, distance and height above the bottom
  - water temperature, salinity, Kd and beam attenuation
* **Provenance:** every value is tagged `ground_truth`, `simulated` (sensor model applied), `derived`,
  `configured`, `measured`, `estimated` or `not_found`, with its source.
* **Validation report:** `validation_report.md/json` with physical, biological, annotation-fidelity and real-world
  checks against the acceptance criteria in [configs/acceptance.yaml](configs/acceptance.yaml).

## Architecture

```mermaid
flowchart LR
  subgraph L[Laptop: configuration, orchestration, validation]
    C[configs/*.yaml<br/>species, BlueROV2, MA water<br/>value + kind + source] --> J[jobs.py<br/>TEOS-10 density, derived optics,<br/>scenario geometry]
    V[validate/metrics.py<br/>4-layer report]
  end
  subgraph S[RunPod RTX GPU: simulation]
    I[Isaac Sim 5.1<br/>PhysX: BlueROV2 rigid body,<br/>measured damping, buoyancy, current] --> R[RTX render<br/>daylight pass + lamp pass,<br/>depth, semantic, instance]
    F[procedural sturgeon<br/>travelling-wave undulation] --> R
    R --> O[OceanSim image formation<br/>attenuation + backscatter<br/>from MWRA Secchi / Kd]
    O --> W[frames, MP4, telemetry,<br/>COCO, control videos]
  end
  subgraph K[RunPod H100: enhancement + measurement]
    X[Cosmos3-Nano transfer<br/>vLLM-Omni, depth + seg + edge] --> M[SAM2, Grounding DINO,<br/>Depth Anything V2, CLIP]
  end
  J -->|job.json| I
  W -->|controls + prompt| X
  W --> V
  M -->|predictions| V
  X -->|enhanced MP4| V
```

Every GPU stage provisions its own pod through the RunPod API, prints a cost estimate first, and terminates the pod
in a `finally` block. An in-pod watchdog also terminates the pod if the laptop goes silent or a hard time limit
passes. Pods are addressed only by the IDs this project recorded.

## Technology choices

| Component | Choice | Why |
|---|---|---|
| Simulator | [Isaac Sim 5.1](https://github.com/isaac-sim/IsaacSim) + [OceanSim](https://github.com/umfieldrobotics/OceanSim) (BSD-3) | The only one of OceanSim, HoloOcean and Stonefish with RGB, depth, semantic and instance segmentation, runtime loading of a custom mesh, a Python API and a free headless install. HoloOcean cannot load a custom animal without the Unreal Editor; Stonefish is C++/GPL with no headless mode and rigid bodies only |
| Underwater optics | OceanSim's `UW_render_2` model, I = J e^(-beta_D r) + B_inf (1 - e^(-beta_B r)) | Coefficients derived from measured MWRA water clarity (see below); applied to linear HDR radiance, not to 8-bit sRGB |
| Sim-to-real model | [Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) video2video transfer (OpenMDW-1.1) | Cosmos 3 is NVIDIA's current sim-to-real path; Cosmos-Transfer2.5 is in limited maintenance. Served with `vllm/vllm-omni:cosmos3`, guardrails off (the license allows it; the face-blur guardrail would alter frames). Variants in the experiment YAML: `dse` (depth + seg + edge) and `dseb` (+ blur of the physical footage). `s2r recompose` adds `dse_phys` (measured optics re-applied) |
| Observation device | BlueROV2 Heavy | Widely used, publicly documented; hydrodynamic parameters measured by von Benzon et al. (2022) |
| GPUs | Simulation: RTX 4090/5080/5090 class (RT cores required, ~$0.35-0.70/hr). Cosmos: H100 80GB (~$4.39/hr secure) | Isaac Sim does not support A100/H100 (no RT cores) and crashed on driver 595 (fine on 570-580). Cosmos3 transfer is documented only on >= 72 GB GPUs; NVIDIA's benchmarks put H100 well ahead of other single GPUs, and a measured clip took ~4 min (~$0.30). A100 was not tested |

## Scientific inputs (short version)

Full table with sources: [docs/PARAMETERS.md](docs/PARAMETERS.md).

| | Boston Harbor, August | Massachusetts Bay, October |
|---|---|---|
| Seabed depth | 12 m (configured; harbor approaches) | 30 m (configured; sturgeon detections 30-80 m) |
| Temperature / salinity | 18.5 C (est., NDBC 44013 + A01) / 30.6 PSU (MWRA) | 10.4 C / 32.0 PSU (NERACOOS A01, 50 m) |
| Kd(PAR) | 0.52 1/m (measured, MWRA) | 0.16 1/m (MWRA model estimate) |
| Secchi depth | 2.65 m (measured, MWRA) | 9.0 m (derived, Kd * zSD = 1.44) |
| Beam attenuation c(550) | 2.76 1/m (derived) | 0.81 1/m (derived) |
| Black-target visibility | 1.74 m (derived, 4.8/c) | 5.95 m (derived) |
| Seabed | sand, gravel, mud, cobble (USGS OFR 2006-1008) | coarse sand and gravel (USGS I-2734) |

**Sturgeon:**

* **Size:** 1.40 m TL subadult, inside the 0.66-1.96 m range of Gulf of Maine subadults (Altenritter et al. 2017).
* **Proportions:** head 27% of FL, max depth 14% of FL, caudal peduncle 17.5% of FL (Murawski & Pacheco 1977).
* **Anatomy:** five scute rows, barbels and a heterocercal tail.
* **Swimming:**
  - 0.5 BL/s, inside the 0.36-3.18 BL/s range of field and lab data.
  - Tailbeat frequency from Strouhal number 0.3.
  - 8 deg head-up pitch (Wilga & Lauder 1999, juvenile white sturgeon).

**What the model does not claim:** the behaviour is configured, not simulated. No adult Atlantic sturgeon
swimming kinematics were found, and the height above the bottom and the body width are explicit assumptions.

## Setup

Requirements on your machine: Python >= 3.10, [uv](https://docs.astral.sh/uv/) (or pip), ffmpeg, and a RunPod
account. No local GPU is needed.

```bash
git clone https://github.com/mkebiclioglu/sturgeon-sim2real && cd sturgeon-sim2real
uv venv && uv pip install -e ".[dev]"         # add ",models" to run the measurement models locally on CPU
export RUNPOD_API_KEY_FILE=~/path/to/runpod_api_key.txt   # or RUNPOD_API_KEY=...; never committed or printed
pytest -q                                      # fast CPU tests
```

The key is read from `RUNPOD_API_KEY`, or from the file named by `RUNPOD_API_KEY_FILE` (default
`~/Desktop/runpod_api_key.txt`). It is never written to disk, logged or sent to a pod; RunPod injects a pod-scoped
key that the in-pod watchdog uses to terminate its own pod. Hugging Face access is not required: the Cosmos3 and
measurement-model repositories are public.

## Reproduce the proof of concept

```bash
s2r plan      configs/experiments/poc_small.yaml   # scene summary + per-stage cost estimate, no GPU
s2r simulate  configs/experiments/poc_small.yaml   # Isaac Sim on an RTX 4090/5080/5090: ~15 min, ~$0.10-0.15
s2r enhance   configs/experiments/poc_small.yaml   # Cosmos3 (each variant) + measurement models on an H100:
                                                   #   ~15 min, ~$1.10 per variant for both clips
s2r recompose configs/experiments/poc_small.yaml   # CPU: re-apply the measured water optics to Cosmos output
s2r measure   configs/experiments/poc_small.yaml   # measurement models for any video without predictions (~$0.06)
s2r validate  configs/experiments/poc_small.yaml   # local; writes outputs/poc_small/validation_report.md
s2r blind-study configs/experiments/poc_small.yaml # static page for the blind human A/B test
# or everything:  s2r run configs/experiments/poc_small.yaml -y
s2r pods --down                                    # safety net: terminate any pod this project recorded
```

Each GPU stage prints its estimate, refuses to start if the hard-cap cost exceeds your balance, and asks for
confirmation unless `-y` is given. Runs are deterministic given the experiment seed. Rendering is GPU-dependent at
the level of noise, and Cosmos sampling is seeded.

To scale up, add clips (water presets, distances, turn directions, seeds) to an experiment YAML. The per-clip
estimates in `s2r plan` scale linearly. Cosmos dominates the cost: about 4 min, or ~$0.30, per 5 s clip and variant
at 480p on an H100, plus ~6 min of server startup per session.

## Results of the first experiment

Full write-up: [docs/RESULTS.md](docs/RESULTS.md). Total RunPod spend for the whole project, development included:
$3.29.

![Massachusetts Bay, frame 60](docs/img/mass_bay_oct_frame60.jpg)

*Massachusetts Bay, frame 60.*

| Position | Panel |
|---|---|
| Top left | Original simulation |
| Top right | Cosmos3 (depth + seg + edge) |
| Bottom left | Segmentation control |
| Bottom right | Cosmos output with the measured water re-applied |

* **The simulator is a trustworthy ground-truth source.**
  - The water's beam attenuation, derived from MWRA Secchi/Kd data, is recovered from the exported 8-bit frames
    within 0.4-1.8%.
  - PhysX telemetry is self-consistent to under 0.1 mm.
  - Re-running on a different GPU model gives byte-identical telemetry.
* **Cosmos3 keeps the animal's geometry.**
  - Body proportions change by about 2%.
  - In turbid water, segmentation IoU of the enhanced fish (0.83) equals the instrument's own floor on the
    original simulation.
* **Cosmos3 does not keep the physics of the water.**
  - It removes the measured turbidity, raising contrast 14-35x and showing the seabed and surface far beyond the
    1.7 m visibility.
  - It added a second animal in 3 frames of the harbour clip.
  - In clear water it slims the fish: IoU 0.75 vs a 0.93 floor.
* **Re-applying the measured optics on top of Cosmos restores physically consistent visibility.** In Mass Bay it
  lifts segmentation IoU to 0.88.
* **Not yet passed:** the 0.90 IoU and "0 animals added" targets, plus three items still pending:
  - the blind realism study
  - expert review
  - the real-footage detector experiment, which is blocked on real annotated sturgeon footage

## Validation

[docs/VALIDATION.md](docs/VALIDATION.md) describes the four layers, the acceptance criteria and the A/B/C/D
detector experiment. In short:

* **Physical:** checked against equations and measured inputs, including recovering the water's beam attenuation
  from the rendered frames.
* **Biological:** checked against cited literature ranges, with expert review pending.
* **Annotation fidelity:** Cosmos output compared with simulator ground truth, using SAM2, Grounding DINO and
  Depth Anything V2 as independent instruments, each calibrated on the original simulation.
* **Real-world usefulness:** this needs held-out real Atlantic sturgeon footage, which this project does not have
  yet. FathomNet, for example, has no *Acipenser* images.

## Repository layout

```
configs/          species, device, water presets (value + kind + source), experiments, acceptance criteria
src/sturgeon_sim2real/
  runpod/         stdlib RunPod client, pod session with cost estimate + guaranteed teardown, in-pod agent/watchdog
  assets/         procedural sturgeon (morphometrics, undulation) and seabed (composition, rocks)
  sim/            isaac_run.py (scene, PhysX, rendering, calibration) and frames.py (sensors, export, controls)
  cosmos/         structured Cosmos3 caption built from the same configuration
  validate/       measurement models, four-layer metrics, blind study, A/B/C/D detector experiment
pod_scripts/      Isaac Sim install, Cosmos server start and in-pod request client
docs/             parameters, metadata schema, validation framework, results, expert review form
tests/            CPU tests
```

## Limitations

* **Optics:**
  - single-scattering fog model with beta_D = beta_B = c per channel
  - no backscatter from the ROV's own lamps, no marine snow particles
  - pinhole camera without port refraction
* **Sturgeon:**
  - kinematic only, with a rigid head and no fin flexion
  - its path is a smooth arc rather than observed behaviour
* **ROV dynamics:**
  - diagonal added mass, applied by scaling the forces
  - no tether, no thruster dynamics
* **Cosmos resolution:** runs at 480p in this proof of concept, for cost.
* **Validation instruments:** SAM2 and Grounding DINO are imperfect. Their error floors on the original simulation
  are reported next to every enhanced-video score.

## Licensing

* **This repository:** Apache-2.0.
* **Isaac Sim:** the source is Apache-2.0, and running it requires accepting NVIDIA's Isaac Sim additional software
  license (`OMNI_KIT_ACCEPT_EULA=YES` is set in the pod).
* **Not redistributed:** no Isaac Sim, Omniverse or Cosmos binaries or weights are included here.
* **OceanSim:** BSD-3-Clause. It is cloned at run time.
* **Cosmos3 weights:** OpenMDW-1.1. The Cosmos negative prompt is fetched at run time from NVIDIA's repository at a
  pinned commit.
* **Measurement models:**
  - SAM2: Apache-2.0
  - Grounding DINO: Apache-2.0
  - Depth Anything V2 Small: Apache-2.0
  - CLIP: MIT

## References

Altenritter et al. 2017, *Mar. Coast. Fish.* 9:216 · Dunton et al. 2010, *Fish. Bull.* 108:450 ·
Murawski & Pacheco 1977, NOAA · Wilga & Lauder 1999, *J. Exp. Biol.* 202:2413 · Liao & Lauder 2000, *J. Exp. Biol.*
203:3585 · Webb 1986, *Can. J. Zool.* 64:2137 · Thiem et al. 2015, *Can. J. Zool.* · Taylor et al. 2016, *PLoS ONE*
11:e0152470 · Taylor, Nudds & Thomas 2003, *Nature* 425:707 · Wippelhauser et al. 2017, *Mar. Coast. Fish.* 9:93 ·
Taylor 2006, 2018, MWRA reports 2006-16, 2018-06 · Ackerman et al. 2006, USGS OFR 2006-1008 · Butman et al. 2004,
USGS I-2734 · Zaneveld & Pegau 2003, *Opt. Express* 11:2997 · Preisendorfer 1986, *Limnol. Oceanogr.* 31:909 ·
Pope & Fry 1997, *Appl. Opt.* 36:8710 · Akkaynak & Treibitz 2018, CVPR · von Benzon et al. 2022, *J. Mar. Sci. Eng.*
10:1898 · NOAA Fisheries species page · Blue Robotics product documentation · NVIDIA Cosmos3 model cards.
