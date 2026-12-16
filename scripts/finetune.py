"""Fine-tune yolo11n on the UCSD/WSDOT I-5 traffic clips (archive.zip).

The dataset only has clip-level congestion labels (light/medium/heavy), no boxes.
Boxes are therefore pseudo-labelled by a larger teacher (yolo11x) and the small
model is fine-tuned on them (knowledge distillation). Clips, not frames, are split
into train/val so that near-identical frames never leak across the split.

    python scripts/finetune.py --archive archive.zip --teacher yolo11x.pt
"""
from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from pathlib import Path

import cv2
from ultralytics import YOLO

# COCO ids -> fine-tuned class ids
CLASS_MAP = {2: 0, 3: 1, 5: 2, 7: 3}
NAMES = ["car", "motorcycle", "bus", "truck"]


def prepare(archive: Path, teacher: Path, out: Path, stride: int, conf: float, val_ratio: float, seed: int, device: str,
            extra_dir: Path | None = None, hd_stride: int = 10) -> Path:
    raw = out / "raw"
    if not raw.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(raw, [n for n in z.namelist() if n.startswith("video/") and n.endswith(".avi")])
    clips = sorted((raw / "video").glob("*.avi"))
    # extra higher-resolution clips (e.g. video/2/*.mp4), sampled less densely
    # because consecutive frames of long clips are nearly identical
    extra = sorted(extra_dir.rglob("*.mp4")) if extra_dir and extra_dir.is_dir() else []
    strides = {c: stride for c in clips} | {c: hd_stride for c in extra}
    clips = clips + extra
    random.Random(seed).shuffle(clips)
    n_val = max(1, int(len(clips) * val_ratio))
    split = {c: ("val" if i < n_val else "train") for i, c in enumerate(clips)}
    for s in ("train", "val"):
        for kind in ("images", "labels"):
            (out / "dataset" / kind / s).mkdir(parents=True, exist_ok=True)

    model = YOLO(str(teacher))
    kept = {"train": 0, "val": 0}
    for clip, s in split.items():
        cap = cv2.VideoCapture(str(clip))
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # frame 0 is corrupted by another video signal (see README_TRAFFICDB)
            if index >= 1 and index % strides[clip] == 0:
                res = model.predict(frame, imgsz=640, conf=conf, classes=list(CLASS_MAP), device=device, verbose=False)[0]
                lines = [
                    f"{CLASS_MAP[int(c)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"
                    for c, (x, y, w, h) in zip(res.boxes.cls.tolist(), res.boxes.xywhn.tolist())
                ]
                stem = f"{clip.stem}_{index:03d}"
                cv2.imwrite(str(out / "dataset/images" / s / f"{stem}.jpg"), frame)
                (out / "dataset/labels" / s / f"{stem}.txt").write_text("\n".join(lines))
                kept[s] += 1
            index += 1
        cap.release()
    print("frames:", kept)
    yaml = out / "traffic.yaml"
    yaml.write_text(
        f"path: {(out / 'dataset').resolve()}\ntrain: images/train\nval: images/val\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    )
    return yaml


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("archive.zip"))
    p.add_argument("--teacher", type=Path, default=Path("yolo11x.pt"))
    p.add_argument("--base", default="yolo11n.pt")
    p.add_argument("--work", type=Path, default=Path("runs/finetune_data"))
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--extra-dir", type=Path, default=Path("video"), help="folder with extra .mp4 clips")
    p.add_argument("--hd-stride", type=int, default=10)
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    yaml = a.work / "traffic.yaml"
    if not yaml.exists():
        yaml = prepare(a.archive, a.teacher, a.work, a.stride, a.conf, 0.2, a.seed, a.device,
                       a.extra_dir, a.hd_stride)

    # baseline: stock COCO model remapped to the 4 classes cannot be scored directly by
    # ultralytics, so evaluate it via its own class ids on the same val split.
    base = YOLO(a.base)
    tuned = YOLO(a.base)
    tuned.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                seed=a.seed, project=str(a.work.parent), name="finetune", exist_ok=True,
                patience=10, workers=2, plots=False)
    best = Path(tuned.trainer.best)
    shutil.copy(best, "yolo11n-traffic.pt")
    m = YOLO("yolo11n-traffic.pt").val(data=str(yaml), imgsz=a.imgsz, device=a.device, verbose=False)
    print(f"fine-tuned  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")


if __name__ == "__main__":
    main()
