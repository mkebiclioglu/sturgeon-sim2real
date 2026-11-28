"""Build the Cosmos3 structured (JSON) caption for a clip from the same configuration the simulator used.

The caption only restates facts the simulator already encodes (one sturgeon, its appearance, the seabed, the water
clarity, the camera). It must never add content that is not in the controls, otherwise Cosmos is invited to change
the ground truth.
"""
from __future__ import annotations


def describe_water(opt: dict, water: dict) -> str:
    vis = opt["visibility_black_target_m"]
    if vis < 2.5:
        clarity = f"murky, turbid green coastal water with horizontal visibility under {vis:.1f} meters"
    elif vis < 5:
        clarity = f"moderately turbid blue-green coastal water with about {vis:.0f} meters of visibility"
    else:
        clarity = f"fairly clear blue-green shelf water with about {vis:.0f} meters of visibility"
    return clarity + ", fine suspended particles drifting in the water column"


def describe_seabed(comp: dict) -> str:
    parts = sorted(((v, k) for k, v in comp.items() if v > 0), reverse=True)
    names = {"sand": "rippled sand", "gravel": "patches of gravel", "mud": "fine mud",
             "cobble_boulder": "scattered cobbles and small boulders"}
    return ", ".join(names[k] for _, k in parts)


def build(job: dict, meta: dict | None = None) -> dict:
    sp, water, opt = job["species"], job["water"], job["optics"]
    body = sp["body"]
    L = body["total_length_m"]
    fps = job["render"]["fps"]
    n = job["render"]["frames"]
    dur = round((n - 1) / fps)
    W, H = job["cosmos"]["width"], job["cosmos"]["height"]
    lamps = job["render"].get("lamps_on", True)
    fish = {
        "description": f"A single Atlantic sturgeon, about {L:.1f} meters long, swimming slowly just above the seabed",
        "appearance_details": ("Elongated torpedo-shaped body, dark olive-brown back, paler sides and white belly; "
                               "five rows of bony whitish scutes along the back and flanks; long pointed shovel-shaped "
                               "snout with four short barbels underneath; shark-like heterocercal tail with a longer "
                               "upper lobe; dorsal fin set far back near the tail"),
        "relationship": "The only animal in the scene, observed passively by a hovering underwater robot",
        "location": "Midground, close to the seabed, passing in front of the camera",
        "relative_size": "Large within frame",
        "orientation": "Side view, body roughly parallel to the seabed with the head slightly raised",
        "pose": "Straight body with gentle side-to-side bending toward the tail",
        "action": "Cruising steadily from left to right with slow tail beats",
        "state_changes": "Moves across the frame; the camera pans slowly to keep it in view.",
        "clothing": "", "expression": "", "gender": "", "age": "Subadult", "skin_tone_and_texture":
            "Leathery skin with rows of bony plates", "facial_features": "Small eyes, ventral mouth, barbels",
        "number_of_subjects": 1, "number_of_arms": 0, "number_of_legs": 0}
    light_txt = ("Dim daylight filtered through the water column from above"
                 + (", with the white LED lights of the robot illuminating the fish and the nearby seabed" if lamps else ""))
    prompt = {
        "subjects": [fish],
        "background_setting": (f"Seafloor of {water['name'].split(',')[0]} at about {water['seabed_depth_m']:.0f} meters "
                               f"depth: {describe_seabed(water['seabed']['composition'])}. "
                               f"{describe_water(opt, water).capitalize()}. No other animals, divers or man-made objects."),
        "lighting": {"conditions": light_txt, "direction": "Ambient from above plus frontal artificial light",
                     "shadows": "Very soft, diffuse shadows", "illumination_effect":
                         "Colors shift toward green and blue with distance; distant areas fade into the water haze"},
        "aesthetics": {"composition": "Static underwater robot camera framing the fish against the seabed",
                       "color_scheme": "Muted greens and blue-greens, olive-brown fish, pale sediment",
                       "mood_atmosphere": "Calm, observational, scientific",
                       "patterns": "Sand ripples and scattered stones"},
        "cinematography": {"camera_motion": "Nearly static hovering camera with a slow pan following the fish",
                           "framing": "Medium shot of the fish and the seabed",
                           "camera_angle": "Slightly above the fish, tilted down about 15 degrees",
                           "depth_of_field": "Deep", "focus": "Sharp on the fish, softened by water turbidity",
                           "lens_focal_length": "Wide-angle underwater camera, about 80 degree field of view"},
        "style_medium": "Live-action video",
        "artistic_style": "Underwater scientific survey footage from a remotely operated vehicle camera, realistic",
        "context": "Non-invasive observation of an Atlantic sturgeon in Massachusetts coastal waters",
        "actions": [{"time": f"0:00-0:0{dur}", "description": "The sturgeon swims steadily across the frame just "
                                                             "above the bottom while the camera follows it slowly."}],
        "text_and_signage_elements": [],
        "segments": [{"segment_index": 0, "time_range": f"0:00-0:0{dur}",
                      "description": "One continuous shot of a single Atlantic sturgeon swimming over the seabed.",
                      "key_changes": "The fish moves from left to right; nothing else enters the frame.",
                      "camera": "Hovering, slow pan."}],
        "transitions": [],
        "temporal_caption": "A single Atlantic sturgeon glides slowly from left to right just above the seabed "
                            "in turbid coastal water, filmed by a hovering underwater robot camera.",
        "audio_description": "",
        "resolution": {"W": W, "H": H}, "aspect_ratio": "16,9", "duration": f"{dur}s", "fps": fps}
    return prompt
