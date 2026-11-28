"""Layer 4: does synthetic data improve Atlantic sturgeon detection on held-out *real* footage?

Arms (identical detector, schedule and image budget; only the training data differs):
  A  real only                          baseline
  B  simulator only                     synthetic baseline
  C  simulator + Cosmos                 proposed
  D  real + Cosmos-enhanced synthetic   hybrid
Test set: real footage from recording sessions never used for training or tuning (split by session, not frame).

Real data: a COCO-style JSON whose images carry a "session" field (and optionally "low_visibility": true).
    python -m sturgeon_sim2real.validate.detector_experiment --real real.json --real-root imgs/ \
        --synthetic outputs/poc_small --out results/ --epochs 12 --budget 2000
Smoke test of the code path only (no real data; NOT a result):
    python -m sturgeon_sim2real.validate.detector_experiment --smoke --synthetic outputs/poc_small --out /tmp/x

Detector: torchvision Faster R-CNN MobileNetV3-Large FPN (BSD-3), ImageNet backbone, one foreground class.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np


# ------------------------------------------------------------ data
def boxes_from_mask(m):
    ys, xs = np.nonzero(m)
    return [[float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]] if len(xs) >= 50 else []


def synthetic_items(exp_dir: Path, kind: str, variant: str = "dse"):
    """kind 'sim' (original simulator video) or 'cosmos' (enhanced). Boxes come from simulator ground truth."""
    import imageio.v3 as iio
    items = []
    for clip in sorted(p for p in exp_dir.iterdir() if (p / "gt_cosmos_res.npz").exists()):
        vid = clip / ("cosmos_input_vision.mp4" if kind == "sim" else f"cosmos_enhanced_{variant}.mp4")
        if not vid.exists():
            continue
        masks = np.load(clip / "gt_cosmos_res.npz")["fish_mask"]
        for i, frame in enumerate(iio.imiter(vid)):
            items.append({"image": frame, "boxes": boxes_from_mask(masks[i]), "session": f"{kind}:{clip.name}",
                          "low_visibility": "harbor" in clip.name})
    return items


def coco_items(path: Path, root: Path):
    import imageio.v3 as iio
    d = json.loads(Path(path).read_text())
    by_img = {}
    for a in d["annotations"]:
        x, y, w, h = a["bbox"]
        by_img.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return [{"image": iio.imread(root / im["file_name"]), "boxes": by_img.get(im["id"], []),
             "session": im.get("session", "unknown"), "low_visibility": bool(im.get("low_visibility", False))}
            for im in d["images"]]


def split_by_session(items, test_frac, seed):
    sessions = sorted({it["session"] for it in items})
    rng = random.Random(seed)
    rng.shuffle(sessions)
    n_test = max(1, round(len(sessions) * test_frac))
    test_s = set(sessions[:n_test])
    return [i for i in items if i["session"] not in test_s], [i for i in items if i["session"] in test_s]


# ------------------------------------------------------------ model
def make_model():
    import torchvision
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    m = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone="DEFAULT", num_classes=91)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    return m


def to_tensor(items, device):
    import torch
    imgs = [torch.from_numpy(it["image"][..., :3]).permute(2, 0, 1).float().div(255).to(device) for it in items]
    tg = [{"boxes": torch.tensor(it["boxes"], dtype=torch.float32).reshape(-1, 4).to(device),
           "labels": torch.ones(len(it["boxes"]), dtype=torch.int64).to(device)} for it in items]
    return imgs, tg


def train(items, epochs, device, seed, batch=4):
    import torch
    torch.manual_seed(seed)
    random.seed(seed)
    m = make_model().to(device).train()
    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * (len(items) // batch)))
    for ep in range(epochs):
        order = list(range(len(items)))
        random.shuffle(order)
        for b in range(0, len(order), batch):
            imgs, tg = to_tensor([items[i] for i in order[b:b + batch]], device)
            loss = sum(m(imgs, tg).values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return m.eval()


def evaluate(m, items, device, iou_thr=0.5):
    import torch
    from torchvision.ops import box_iou
    dets, n_gt = [], 0
    fp_imgs = 0
    with torch.no_grad():
        for it in items:
            imgs, tg = to_tensor([it], device)
            o = m(imgs)[0]
            gt = tg[0]["boxes"]
            n_gt += len(gt)
            used = set()
            ious = box_iou(o["boxes"], gt) if len(gt) and len(o["boxes"]) else None
            for k in torch.argsort(o["scores"], descending=True).tolist():
                s = float(o["scores"][k])
                hit = False
                if ious is not None:
                    j = int(torch.argmax(ious[k]))
                    if float(ious[k, j]) >= iou_thr and j not in used:
                        used.add(j)
                        hit = True
                dets.append((s, hit))
            fp_imgs += sum(1 for k in range(len(o["scores"])) if float(o["scores"][k]) > 0.5) > len(gt)
    dets.sort(key=lambda d: -d[0])
    tp = np.cumsum([d[1] for d in dets])
    fp = np.cumsum([not d[1] for d in dets])
    rec = tp / max(1, n_gt)
    prec = tp / np.maximum(1, tp + fp)
    ap = 0.0
    for r in np.linspace(0, 1, 101):  # 101-point interpolated AP (COCO style) at IoU 0.5
        p = prec[rec >= r]
        ap += (p.max() if len(p) else 0) / 101
    at = [d for d in dets if d[0] >= 0.5]
    P = sum(h for _, h in at) / max(1, len(at))
    R = sum(h for _, h in at) / max(1, n_gt)
    return {"AP50": ap, "precision@0.5": P, "recall@0.5": R, "images_with_false_positive": fp_imgs / max(1, len(items)),
            "n_images": len(items), "n_gt": n_gt}


def run(real, synth_sim, synth_cosmos, budget, epochs, device, seed, test_frac=0.3):
    train_real, test = split_by_session(real, test_frac, seed)
    rng = random.Random(seed)

    def cap(xs):
        xs = list(xs)
        rng.shuffle(xs)
        return xs[:budget]
    arms = {"A_real_only": cap(train_real), "B_simulator_only": cap(synth_sim),
            "C_simulator_plus_cosmos": cap(synth_cosmos),
            "D_real_plus_cosmos": cap(train_real)[:budget // 2] + cap(synth_cosmos)[:budget - budget // 2]}
    low = [t for t in test if t["low_visibility"]]
    res = {"test_sessions": sorted({t["session"] for t in test}), "budget": budget, "epochs": epochs, "seed": seed}
    for name, items in arms.items():
        if not items:
            res[name] = {"skipped": "no training data"}
            continue
        m = train(items, epochs, device, seed)
        res[name] = {"train_images": len(items), "test": evaluate(m, test, device),
                     "test_low_visibility": evaluate(m, low, device) if low else None}
        print(name, json.dumps(res[name]["test"]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real")
    ap.add_argument("--real-root")
    ap.add_argument("--synthetic", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="code-path test: synthetic clips stand in for real data")
    a = ap.parse_args()
    exp = Path(a.synthetic)
    sim, cos = synthetic_items(exp, "sim"), synthetic_items(exp, "cosmos")
    if a.smoke:
        real = [dict(it, session=f"fake_real:{it['session']}") for it in sim[::3]]
        res = run(real, sim[1::3], cos[1::3], budget=min(a.budget, 16), epochs=1, device=a.device, seed=a.seed)
        res["WARNING"] = "SMOKE TEST: synthetic frames stand in for real footage. These numbers mean nothing."
    else:
        if not a.real:
            raise SystemExit("--real is required (COCO JSON of real, session-labelled footage), or pass --smoke")
        real = coco_items(Path(a.real), Path(a.real_root))
        res = run(real, sim, cos, a.budget, a.epochs, a.device, a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "detector_experiment.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", Path(a.out) / "detector_experiment.json")


if __name__ == "__main__":
    main()
