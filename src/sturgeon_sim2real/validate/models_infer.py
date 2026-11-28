"""Independent perception models used to *measure* the footage (runs on the GPU pod, or CPU for tests).

    python -m sturgeon_sim2real.validate.models_infer --video enhanced.mp4 --gt gt_cosmos_res.npz --out preds.npz

None of these models were trained on our data; they act as external, fixed instruments:
- SAM2.1 (facebook/sam2.1-hiera-large) prompted with the ground-truth box (dilated 15%) -> fish mask per frame.
  Box prompting tests whether the *shape* inside the expected region still matches; the box itself comes from the
  simulator, so location shifts larger than the dilation are caught by the IoU drop.
- Grounding DINO (IDEA-Research/grounding-dino-base), text "a fish." -> number of fish-like detections per frame.
- Depth Anything V2 Small -> relative inverse depth, compared to simulator depth after scale/shift alignment.
- CLIP ViT-L/14 zero-shot: P("a real underwater photograph") vs P("a computer-generated 3D render").
  This is a crude realism proxy, not a substitute for the blind human study.
"""
from __future__ import annotations

import argparse
import time

import numpy as np

MODELS = {"sam2": "facebook/sam2.1-hiera-large", "gdino": "IDEA-Research/grounding-dino-base",
          "depth": "depth-anything/Depth-Anything-V2-Small-hf", "clip": "openai/clip-vit-large-patch14"}
CLIP_TEXTS = ["a real underwater photograph taken by a camera", "a computer-generated 3D rendering"]


def read_video(path):
    import imageio.v3 as iio
    return np.stack([f for f in iio.imiter(path)])


def dilate_box(b, f, W, H):
    x0, y0, x1, y1 = b
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * (1 + f), (y1 - y0) * (1 + f)
    return [max(0, cx - w / 2), max(0, cy - h / 2), min(W - 1, cx + w / 2), min(H - 1, cy + h / 2)]


def run(video, gt_masks, device="cuda", stride=1, which=("sam2", "gdino", "depth", "clip"), batch=8):
    import torch
    from PIL import Image
    frames = read_video(video)[::stride]
    gt = gt_masks[::stride]
    n, H, W = len(frames), frames.shape[1], frames.shape[2]
    assert gt.shape[1:] == (H, W), (gt.shape, frames.shape)
    out = {"frame_index": np.arange(0, n * stride, stride)}
    dt = torch.float16 if device == "cuda" else torch.float32
    imgs = [Image.fromarray(f) for f in frames]
    if "sam2" in which:
        from transformers import Sam2Model, Sam2Processor
        t0 = time.time()
        proc = Sam2Processor.from_pretrained(MODELS["sam2"])
        model = Sam2Model.from_pretrained(MODELS["sam2"], torch_dtype=dt).to(device).eval()
        masks = np.zeros((n, H, W), bool)
        scores = np.full(n, np.nan, np.float32)
        for i in range(n):
            ys, xs = np.nonzero(gt[i])
            if len(xs) < 20:
                continue
            box = dilate_box([xs.min(), ys.min(), xs.max(), ys.max()], 0.15, W, H)
            inp = proc(images=imgs[i], input_boxes=[[box]], return_tensors="pt").to(device)
            inp = {k: (v.to(dt) if torch.is_floating_point(v) else v) for k, v in inp.items()}
            with torch.no_grad():
                o = model(**inp, multimask_output=False)
            m = proc.post_process_masks(o.pred_masks.float().cpu(), inp["original_sizes"].cpu())[0]
            masks[i] = m[0, 0].numpy() > 0.5
            scores[i] = float(o.iou_scores.float().cpu().ravel()[0])
        out["sam2_mask"] = np.packbits(masks, axis=-1)
        out["sam2_score"] = scores
        out["sam2_shape"] = np.array([n, H, W])
        print(f"sam2 {time.time() - t0:.0f}s", flush=True)
        del model
    if "gdino" in which:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        t0 = time.time()
        proc = AutoProcessor.from_pretrained(MODELS["gdino"])
        model = AutoModelForZeroShotObjectDetection.from_pretrained(MODELS["gdino"]).to(device).eval()
        counts, boxes = np.zeros(n, np.int32), []
        for i in range(n):
            inp = proc(images=imgs[i], text="a fish.", return_tensors="pt").to(device)
            with torch.no_grad():
                o = model(**inp)
            r = proc.post_process_grounded_object_detection(o, inp["input_ids"], threshold=0.35, text_threshold=0.3,
                                                            target_sizes=[(H, W)])[0]
            b = r["boxes"].cpu().numpy()
            counts[i] = len(b)
            boxes.append(np.concatenate([b, r["scores"].cpu().numpy()[:, None]], 1) if len(b) else np.zeros((0, 5)))
        out["gdino_count"] = counts
        out["gdino_boxes"] = np.array(boxes, dtype=object)
        print(f"gdino {time.time() - t0:.0f}s", flush=True)
        del model
    if "depth" in which:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        t0 = time.time()
        proc = AutoImageProcessor.from_pretrained(MODELS["depth"])
        model = AutoModelForDepthEstimation.from_pretrained(MODELS["depth"]).to(device).eval()
        preds = np.zeros((n, H, W), np.float16)
        for i in range(0, n, batch):
            inp = proc(images=imgs[i:i + batch], return_tensors="pt").to(device)
            with torch.no_grad():
                o = model(**inp).predicted_depth
            o = torch.nn.functional.interpolate(o[:, None], size=(H, W), mode="bilinear", align_corners=False)[:, 0]
            preds[i:i + batch] = o.cpu().numpy().astype(np.float16)
        out["depth_rel_inv"] = preds
        print(f"depth {time.time() - t0:.0f}s", flush=True)
        del model
    if "clip" in which:
        from transformers import CLIPModel, CLIPProcessor
        t0 = time.time()
        proc = CLIPProcessor.from_pretrained(MODELS["clip"])
        model = CLIPModel.from_pretrained(MODELS["clip"]).to(device).eval()
        probs = []
        for i in range(0, n, batch):
            inp = proc(text=CLIP_TEXTS, images=imgs[i:i + batch], return_tensors="pt", padding=True).to(device)
            with torch.no_grad():
                p = model(**inp).logits_per_image.softmax(-1)[:, 0]
            probs.append(p.cpu().numpy())
        out["clip_p_real"] = np.concatenate(probs).astype(np.float32)
        print(f"clip {time.time() - t0:.0f}s", flush=True)
    out["models"] = np.array([f"{k}={MODELS[k]}" for k in which])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", required=True, help="gt_cosmos_res.npz from the simulator")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--which", default="sam2,gdino,depth,clip")
    a = ap.parse_args()
    gt = np.load(a.gt)["fish_mask"]
    res = run(a.video, gt, a.device, a.stride, tuple(a.which.split(",")))
    np.savez_compressed(a.out, **res)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
