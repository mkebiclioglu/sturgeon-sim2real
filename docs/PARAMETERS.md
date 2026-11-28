# Parameter provenance

Every physical parameter is stored in `configs/` as `{value, kind, source}`. This file is generated from those YAML
files (`python scripts/gen_parameters_md.py`), so it cannot drift from what the simulator uses.

| kind | meaning |
|---|---|
| measured | reported from observations of real animals, water or hardware (cited) |
| configured | a choice for this simulation, inside a cited range where one exists |
| estimated | derived by us from cited values or general theory (method in the source column) |
| derived | computed at run time from other parameters (optics, density); see `clip_meta.json` |
| not_found | no source located; an explicit assumption, flagged in every validation report |

## `configs/species/atlantic_sturgeon.yaml`

| parameter | value | kind | source |
|---|---|---|---|
| esa_status | Gulf of Maine DPS threatened; New York Bight, Chesapeake ... | measured | https://www.fisheries.noaa.gov/species/atlantic-sturgeon |
| body.total_length_m | 1.4 | configured | Gulf of Maine subadults 65.6-196.4 cm TL, mean ~120 cm (Altenritter et al. 2017, MCF 9:216, https://academic.oup.com/mcf/article/9/1/216/7827104); marine-phase mean 108 cm (Dunton et al. 2010, Fish. Bull. 108:450) |
| body.tl_minus_fl_fraction_of_fl | 0.14 | measured | Vladykov & Greeley 1963 via Murawski & Pacheco 1977 (https://repository.library.noaa.gov/view/noaa/33310) |
| body.head_length_frac_fl | 0.27 | measured | Murawski & Pacheco 1977 Table 2 (specimens 48-60 cm FL) |
| body.snout_length_frac_fl | 0.135 | measured | Murawski & Pacheco 1977 Table 2 |
| body.max_depth_frac_fl | 0.14 | measured | Murawski & Pacheco 1977 Table 2 |
| body.max_width_over_depth | 1.05 | not_found | No published body-width ratio located; near-circular pentagonal cross-section assumed (FWS ERSS 2018 describes the body as pentagonal in cross-section) |
| body.caudal_peduncle_frac_fl | 0.175 | measured | Murawski & Pacheco 1977 Table 2 |
| body.pectoral_fin_frac_fl | 0.13 | measured | Murawski & Pacheco 1977 Table 2 |
| body.scute_rows | {'dorsal': 11, 'lateral_per_side': 29, 'ventral_per_side'... | configured | Dorsal 7-16, lateral 24-35 (FWS ERSS 2018 quoting FishBase); ventral count not found (10 assumed) |
| body.coloration | {'dorsal': [0.16, 0.15, 0.11], 'flank': [0.36, 0.33, 0.27... | estimated | Blue-black/olive-brown above, paler sides, white belly, white-tipped scutes (NOAA; NatureServe via FWS ERSS 2018); RGB values are our rendering of that description |
| body.mass_kg |  | estimated | Length-weight relationship of Magnin 1962, reported in Murawski & Pacheco 1977 (https://repository.library.noaa.gov/view/noaa/33310) |
| swimming.speed_body_lengths_per_s | 0.5 | configured | Lake sturgeon volitional 0.51-3.18 BL/s (Thiem et al. 2015, Can. J. Zool.); Atlantic sturgeon migration ~0.5 m/s ground speed (Taylor et al. 2016, PLoS ONE 11:e0152470) = 0.36 BL/s for a 1.4 m fish; white sturgeon steady undulation 0.5-2.0 L/s (Wilga & Lauder 1999, JEB 202:2413) |
| swimming.strouhal_number | 0.3 | estimated | Cruising fish swim at St 0.2-0.4 (Taylor, Nudds & Thomas 2003, Nature 425:707). Used to derive tailbeat frequency f = St * U / A |
| swimming.tail_peak_to_peak_amplitude_frac_l | 0.2 | estimated | Typical carangiform/subcarangiform value ~0.2 L (Bainbridge 1958, JEB 35:109); not measured for Atlantic sturgeon |
| swimming.body_wavelength_frac_l | 0.7 | estimated | Lake sturgeon lambda = 11.0 + 0.039U cm for a 15.7 cm fish (Webb 1986, Can. J. Zool. 64:2137, via secondary summary) => ~0.7 L |
| swimming.body_pitch_deg | 8.0 | measured | White sturgeon juveniles holding position at 1.0-1.2 L/s: ~8 deg / 7.4 +/- 1.9 deg head-up (Wilga & Lauder 1999; Liao & Lauder 2000, JEB 203:3585). Extrapolated from 25-32 cm juveniles to a 1.4 m subadult |
| swimming.height_above_bottom_m | 0.35 | not_found | No numeric swimming height found; benthic bottom feeder (NOAA). Assumed 0.25 body lengths |
| swimming.heading_drift_deg_per_s | 4.0 | configured | Gentle curved path so the observation geometry changes; no behavioural source |
| habitat.depth_range_m | [5, 50] | measured | 94.8% of NMFS survey captures < 20 m (Dunton et al. 2010); subadults/adults 10-50 m nearshore over gravel and sand (NOAA 2010 via FWS ERSS 2018); Mass Bay detections 30-80 m (Wippelhauser et al. 2017) |
| habitat.substrates | ['sand', 'gravel', 'mud'] | measured | NOAA 2010 via FWS ERSS 2018; USGS Boston Harbor seafloor maps (Ackerman et al. 2006, OFR 2006-1008) |

## `configs/device/bluerov2_heavy.yaml`

| parameter | value | kind | source |
|---|---|---|---|
| dimensions_m | [0.457, 0.575, 0.254] | measured | Standard frame 457 x 338 x 254 mm (https://bluerobotics.com/store/rov/bluerov2/); Heavy kit widens the frame to ~575 mm (Blue Robotics heavy retrofit page) |
| mass_kg | 13.5 | measured | von Benzon et al. 2022, J. Mar. Sci. Eng. 10:1898, Table A1 (experimental, heavy configuration incl. ballast) |
| inertia_kg_m2 | [0.26, 0.23, 0.37] | measured | von Benzon et al. 2022 Table A1 (CAD) |
| added_mass | {'surge_kg': 6.36, 'sway_kg': 7.12, 'heave_kg': 18.68, 'y... | estimated | von Benzon et al. 2022 Table A1 (strip-theory estimates) |
| damping_linear | {'surge': 13.7, 'sway': 0.0, 'heave': 33.0, 'yaw': 0.0} | measured | von Benzon et al. 2022 Table A1 (pool experiments), units N s/m and N m s |
| damping_quadratic | {'surge': 141.0, 'sway': 217.0, 'heave': 190.0, 'yaw': 1.5} | measured | von Benzon et al. 2022 Table A1, units N s^2/m^2 and N m s^2 |
| max_thrust | {'surge_n': 85.0, 'sway_n': 85.0, 'heave_n': 120.0, 'yaw_... | measured | von Benzon et al. 2022 Table 4 |
| max_speed_m_s | 0.72 | measured | von Benzon et al. 2022 Table 4 (surge). Blue Robotics quotes 1 m/s (docs) and 1.5 m/s (store page) for the standard frame; these conflict |
| displaced_volume_m3 | 0.0134 | measured | von Benzon et al. 2022 Table A1 (experimental); buoyancy = rho_seawater * g * V, so the vehicle is slightly positive in seawater and the vertical thrusters hold depth |
| autopilot_fluid_density_kg_m3 | 1025 | configured | ArduSub/BlueOS fluid-density setting for salt water; the depth readout uses this constant, not the true in-situ density |
| buoyancy | neutral | configured | ROVs are trimmed close to neutral; von Benzon et al. 2022 measure buoyancy 0.0134 m^3 * rho vs m = 13.5 kg (slightly positive in fresh water) |
| camera.sensor | Sony IMX322/323, 1/2.9 inch, 2.8 um pixels | measured | https://bluerobotics.com/store/sensors-cameras/cameras/cam-usb-low-light-r1/ |
| camera.focal_length_mm | 2.97 | measured | Low-Light HD USB camera page |
| camera.horizontal_fov_deg | 80.0 | configured | Camera page: 80 deg H x 64 deg V (medium not stated); BlueROV2 page: 110 deg H underwater. Conflict; 80 deg used |
| camera.max_resolution | [1920, 1080] | measured | Low-Light HD USB camera page (1080p30) |
| camera.fps | 24 | configured | Camera supports up to 30 fps; 24 fps matches a Cosmos3-supported frame rate |
| camera.mount_offset_m | [0.2, 0.0, 0.03] | estimated | Camera sits behind the front dome of the main tube |
| camera.tilt_deg | -15.0 | configured | Camera tilt range +/-90 deg (camera page) |
| lights.count | 4 | configured | 2 or 4 Lumen lights |
| lights.lumens_each | 1500 | measured | https://docs.bluerobotics.com/lumen/ |
| lights.beam_angle_deg | 135 | measured | Lumen docs (in water) |
| lights.color_temperature_k | 5700 | measured | Lumen store page (docs say 6200 K) |
| sensors.pressure.model | Bar30 (MS5837-30BA) | measured | https://bluerobotics.com/store/sensors-cameras/sensors/bar30-sensor-r1/ |
| sensors.pressure.resolution_mbar | 0.2 | measured | Bar30 page |
| sensors.pressure.noise_std_mbar | 0.2 | estimated | Set equal to the resolution; the +/-200 mbar absolute accuracy is modelled as a fixed per-run offset |
| sensors.pressure.accuracy_mbar | 200.0 | measured | Bar30 page |
| sensors.pressure.temperature_accuracy_c | 4.0 | measured | Bar30 page |
| sensors.imu.model | ICM-20602 (Navigator) | measured | https://bluerobotics.com/store/comm-control-power/control/navigator/ |
| sensors.imu.gyro_noise_dps_per_rthz | 0.004 | estimated | TDK ICM-20602 datasheet typical rate noise spectral density (value not re-verified here) |
| sensors.imu.accel_noise_ug_per_rthz | 100.0 | estimated | TDK ICM-20602 datasheet typical (value not re-verified here) |
| sensors.imu.rate_hz | 240 | configured | Sampled at the physics rate; ArduSub rates not documented by Blue Robotics |

## `configs/water/boston_harbor_august.yaml`

| parameter | value | kind | source |
|---|---|---|---|
| location | [42.33, -70.95] | configured | Outer harbor / President Roads approaches |
| seabed_depth_m | 12.0 | configured | Outer harbor max depth ~28 m (USGS OFR 2006-1008); sturgeon 94.8% of captures < 20 m (Dunton et al. 2010) |
| temperature_c | 18.5 | estimated | NDBC 44013 August surface mean 19.9 C (2019-24); NERACOOS A01 50 m 7.7 C; harbor is tidally mixed, near-bottom value at 12 m assumed slightly below surface |
| salinity_psu | 30.6 | measured | Boston Harbor long-term mean 30.6 PSU (Taylor 2018, MWRA report 2018-06) |
| kd_par_per_m | 0.52 | measured | Boston Harbor Kd(PAR) 0.52 +/- 0.12 (Taylor 2006, MWRA 2006-16) |
| secchi_m | 2.65 | measured | Boston Harbor Secchi 2.65 +/- 0.60 m (Taylor 2006, MWRA 2006-16) |
| tss_mg_l | 3.6 | measured | MWRA 2006-16 |
| chlorophyll_ug_l | 5.4 | measured | Summer mean 2013 (MWRA) |
| cdom_a440_per_m | 0.3 | not_found | No CDOM absorption for Boston Harbor located; typical coastal value assumed |
| current_m_s | [0.12, 0.04, 0.0] | configured | Weak tidal current; disturbance for station keeping (no site measurement used) |
| seabed.composition | {'sand': 0.55, 'gravel': 0.25, 'mud': 0.1, 'cobble_boulde... | configured | Harbor approaches: low-relief sand with gravel, cobble and boulder highs (Ackerman et al. 2006, USGS OFR 2006-1008); fractions not published |
| seabed.ripple_wavelength_m | 0.12 | configured | Small wave ripples (no site measurement); large sand waves ~10 m long, <1 m high (USGS) exceed the 30 m scene |
| seabed.ripple_height_m | 0.015 | configured | as above |
| surface_irradiance.shortwave_kwh_m2_day | 5.6 | estimated | NASA POWER CERES climatology at 42.35N, -70.9 (Jul 6.03, interpolated for Aug) |
| surface_irradiance.sun_elevation_deg | 55.0 | estimated | Mid-morning sun in August at 42.3N (solar geometry) |

## `configs/water/mass_bay_october.yaml`

| parameter | value | kind | source |
|---|---|---|---|
| location | [42.38, -70.75] | configured | Western Massachusetts Bay |
| seabed_depth_m | 30.0 | configured | Mass Bay sturgeon detections 30-80 m (Wippelhauser et al. 2017 via Altenritter et al. 2017) |
| temperature_c | 10.4 | measured | NERACOOS buoy A01 50 m October mean 10.4 C (A01 1 m: 14.5 C); value at 50 m used as bottom-water proxy |
| salinity_psu | 32.0 | measured | NERACOOS A01 50 m monthly means 32.0-32.6 PSU |
| kd_par_per_m | 0.16 | estimated | MWRA Bays hydrodynamic/water-quality model uses 0.16 offshore (MWRA 2008-12); no measured Mass Bay Kd located |
| secchi_m |  | not_found | Not published in recent MWRA reports; derived from Kd with Kd*zSD = 1.44 (Holmes 1970) |
| cdom_a440_per_m | 0.1 | not_found | Typical shelf value assumed |
| current_m_s | [0.08, -0.05, 0.0] | configured | Weak current (no site measurement used) |
| seabed.composition | {'sand': 0.45, 'gravel': 0.4, 'mud': 0.0, 'cobble_boulder... | configured | Shallower than ~45 m the bottom is reworked coarse sand and gravel (Butman et al. 2004, USGS I-2734); fractions not published |
| seabed.ripple_wavelength_m | 0.1 | configured | No site measurement |
| seabed.ripple_height_m | 0.01 | configured | No site measurement |
| surface_irradiance.shortwave_kwh_m2_day | 2.84 | estimated | NASA POWER CERES climatology, October |
| surface_irradiance.sun_elevation_deg | 35.0 | estimated | Late-morning sun in October at 42.3N |

## Derived at run time

| quantity | method |
|---|---|
| beam attenuation c(550) | Secchi relation z_SD = Gamma/(c + Kd), Gamma = 8.7 (Preisendorfer 1986; Tyler 1968 as commonly cited). Without a Secchi depth: Kd * z_SD = 1.44 (Holmes 1970) |
| per-channel c, Kd | pure-water absorption (Pope & Fry 1997, transcribed), CDOM a_g(440) exp(-0.014(lambda-440)), particle attenuation ~ lambda^-1 (Zaneveld & Pegau 2003) |
| black-target visibility | y = 4.8/c (Zaneveld & Pegau 2003; Davies-Colley 1988) |
| seawater density | TEOS-10 (`gsw`) from temperature, practical salinity and depth |
| ROV lamp vs daylight ratio | Lumen lights (4 x 1500 lm, 135 deg beam) attenuated by exp(-c x 1 m), ~250 lm per W PAR, vs NASA POWER surface shortwave x 0.45 (PAR fraction) x exp(-Kd z) |
| tailbeat frequency | f = St U / A with St = 0.3, A = 0.2 L (species file) |
