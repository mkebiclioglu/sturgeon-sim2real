# Output format and metadata provenance

Each clip is written to `outputs/<experiment>/<clip>/`. Large outputs are not committed to git.

## Files

| file | content |
|---|---|
| `sim_underwater.mp4` | Original simulation at 1280x720, 24 fps: RTX render, then the OceanSim underwater image-formation model applied in linear radiance, sRGB-encoded, H.264 CRF 14 |
| `sim_clean.mp4` | Same frames without water (exposure-normalised daylight + lamps); for inspection only |
| `frames/rgb/NNNN.png` | Lossless original underwater frames |
| `frames/depth_mm/NNNN.png` | 16-bit z-depth (distance to the image plane) in millimetres; 0 = no surface (open water) |
| `frames/semantic/NNNN.png` | Class id per pixel: 0 water, 1 seabed, 2 rock, 3 atlantic_sturgeon. Seabed and rocks come from the renderer's instance map; the sturgeon mask is geometric (mesh rasterised, accepted where it matches the renderer's depth within 2 cm + 1%), because Isaac Sim's segmentation annotator dropped the deforming sturgeon in most frames (`clip_meta.json: fish_mask_qa`) |
| `frames/instance/NNNN.png` | Renderer instance id per pixel (16-bit) |
| `telemetry.csv` | One row per video frame: vehicle state, camera pose, simulated sensors, environment |
| `imu.csv` | 240 Hz IMU samples and thruster commands |
| `sturgeon_ground_truth.csv` | One row per frame: animal pose, velocity, dimensions, distances, 2D keypoints, bbox |
| `annotations_coco.json` | COCO instance segmentation (RLE) + 7 keypoints per frame, full resolution |
| `cosmos_input_vision.mp4` | Original simulation cropped/resized to the Cosmos resolution (832x480) |
| `cosmos_control_{depth,seg,edge}.mp4` | Control videos given to Cosmos (see below) |
| `gt_cosmos_res.npz` | Ground truth at the Cosmos resolution: `fish_mask`, `semantic`, `depth_m` (visibility-gated) |
| `optics_passes.npz` | Every 8th frame: linear daylight pass, lamp pass and range at the Cosmos resolution (for the optics check) |
| `cosmos_control_blur.mp4` | Blur control made from the original footage (approximates Cosmos' "medium" preset) |
| `cosmos_enhanced_<variant>.mp4` | Cosmos3 output per control variant (832x480, 121 frames, 24 fps). `dse_phys` = `dse` with the measured water optics re-applied |
| `cosmos_prompt.json`, `cosmos_run_<variant>.json` | Exact caption and request used for Cosmos |
| `preds_sim.npz`, `preds_enh_<variant>.npz` | Outputs of the independent measurement models on the original and enhanced footage |
| `validation_per_frame_<variant>.npz` | Per-frame IoU, detection counts, anomaly flags |
| `clip_meta.json` | Intrinsics, optics coefficients, calibration gains, water parameters, full provenance table |

The Cosmos-resolution frames are a centre crop of 16 px on each side (1280 -> 1248) followed by a 1.5x downscale, so
`x_cosmos = (x_full - 16) / 1.5`, `y_cosmos = y_full / 1.5`.

## Column provenance

`ground_truth` = exact simulator state. `simulated` = a sensor reading produced by passing ground truth through a
documented sensor model. `derived` = computed from ground truth. `configured` = scene constant.

### telemetry.csv

| column | kind | notes |
|---|---|---|
| frame, t_s | ground_truth | t_s = frame / fps exactly; the video frame with the same index has PTS t_s |
| t_physics_s | ground_truth | PhysX time accumulated in 1/240 s steps; equals t_s |
| rov_x/y/z_m, rov_depth_m, rov_q* | ground_truth | PhysX rigid-body pose (world: z up, surface at z = 0) |
| rov_roll/pitch/yaw_deg | derived | ZYX Euler angles from the quaternion |
| rov_v*_m_s, rov_p/q/r_rad_s | ground_truth | PhysX linear (world) and angular (world, rad/s) velocity |
| rov_u/v/w_body_m_s | derived | velocity in the vehicle frame (x forward, y left, z up) |
| cam_x/y/z_m, cam_q*_cv | ground_truth | camera optical centre and orientation, OpenCV convention (x right, y down, z forward) |
| baro_true_mbar | derived | p_atm + rho g z at the Bar30 location (0.05 m below, 0.1 m aft of the origin) |
| baro_meas_mbar | simulated | + fixed accuracy offset ~N(0, 100 mbar) per run + N(0, 0.2 mbar) noise, quantised to 0.2 mbar (Bar30 datasheet) |
| depth_from_baro_m | simulated | what ArduSub would display: uses its configured density 1025 kg/m3, not the in-situ value |
| water_temp_true_c | configured | water-preset temperature |
| water_temp_meas_c | simulated | + fixed offset ~N(0, 2 C) (Bar30 temperature accuracy +/-4 C) + noise |
| salinity_psu, kd_par_per_m, beam_c550_per_m, current_* | configured / derived | constant per clip |

### imu.csv (240 Hz)

| column | kind | notes |
|---|---|---|
| gt_specific_force_body_*, gt_rate_body_* | derived | from PhysX velocities (acceleration by finite difference over one physics step) |
| imu_accel_*, imu_gyro_* | simulated | white noise with ICM-20602 typical densities (estimated; no bias random walk) |
| thrust_*_n, thrust_yaw_nm | ground_truth | saturated controller commands applied in PhysX |

### sturgeon_ground_truth.csv

| column | kind | notes |
|---|---|---|
| fish_x/y/z_m, fish_q*, fish_heading_deg, fish_pitch_deg | ground_truth (configured behaviour) | kinematic path; not a hydrodynamic simulation |
| fish_vx/vy_m_s, fish_speed_m_s, fish_speed_bl_s | ground_truth | analytic derivative of the path |
| fish_height_above_bottom_m | derived | lowest body or fin vertex minus seabed height under the body origin |
| fish_total_length_m | configured | |
| distance_cam_to_fish_m, rov_fish_min_distance_m | derived | used to verify the observation stayed passive |
| fish_vertices_in_view_frac, fish_mask_pixels, bbox_* | derived | from the deformed mesh and the renderer's segmentation |
| kp_<name>_u/v/z_m | derived | pinhole projection of mesh keypoints (snout tip, head end, max depth dorsal/ventral, dorsal-fin origin, caudal fork, upper-lobe tip) |

## Cosmos control videos

| control | encoding |
|---|---|
| depth | normalised inverse depth, near = bright (the convention of NVIDIA's sample depth control). Pixels whose green-channel transmission exp(-c r) < 0.01 are set to 0: the control only describes geometry the camera could see |
| seg | flat colours per class: water (20,45,110), seabed (150,120,60), rock (90,90,90), sturgeon (235,40,40); same visibility gate |
| edge | Canny 100/200 (Cosmos' "medium" preset) on the underwater frames after one clip-wide 1-99 percentile contrast stretch and a 5x5 Gaussian blur |
