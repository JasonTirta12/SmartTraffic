"""Compare the stock COCO yolo11n with the fine-tuned model on the same validation clips.

The validation labels are the teacher's pseudo-labels written by finetune.py, so the
scores measure agreement with the teacher on held-out clips, not human annotation.

    python scripts/compare_models.py --work runs/finetune_data --tuned yolo11n-traffic.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

# fine-tuned class id -> COCO id (the stock model uses the 80 COCO classes)
TO_COCO = {0: 2, 1: 3, 2: 5, 3: 7}
NAMES = ["car", "motorcycle", "bus", "truck"]


def build_coco_copy(work: Path) -> Path:
    """Copy the val split with labels remapped to COCO ids so the stock model can be scored."""
    src = work / "dataset"
    dst = work / "dataset_coco"
    for kind in ("images", "labels"):
        (dst / kind / "val").mkdir(parents=True, exist_ok=True)
    for image in (src / "images" / "val").glob("*.jpg"):
        target = dst / "images" / "val" / image.name
        if not target.exists():
            shutil.copy2(image, target)
    for label in (src / "labels" / "val").glob("*.txt"):
        lines = []
        for line in label.read_text().splitlines():
            if line.strip():
                cls, *rest = line.split()
                lines.append(" ".join([str(TO_COCO[int(cls)]), *rest]))
        (dst / "labels" / "val" / label.name).write_text("\n".join(lines))
    coco_names = YOLO("yolo11n.pt").names
    yaml = dst / "coco.yaml"
    yaml.write_text(
        f"path: {dst.resolve()}\ntrain: images/val\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in coco_names.items())
    )
    return yaml


def row(label: str, metrics) -> str:
    return (
        f"| {label} | {metrics.box.mp:.3f} | {metrics.box.mr:.3f} | "
        f"{metrics.box.map50:.3f} | {metrics.box.map:.3f} | {metrics.speed['inference']:.1f} |"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("runs/finetune_data"))
    p.add_argument("--base", default="yolo11n.pt")
    p.add_argument("--tuned", default="yolo11n-traffic.pt")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()

    base_yaml = build_coco_copy(a.work)
    tuned_yaml = a.work / "traffic.yaml"
    base = YOLO(a.base).val(data=str(base_yaml), imgsz=a.imgsz, device=a.device, verbose=False, plots=False)
    tuned = YOLO(a.tuned).val(data=str(tuned_yaml), imgsz=a.imgsz, device=a.device, verbose=False, plots=False)

    print("\n| Model | Precision | Recall | mAP50 | mAP50-95 | Inference (ms/img) |")
    print("| --- | --- | --- | --- | --- | --- |")
    print(row(f"{a.base} (COCO, before)", base))
    print(row(f"{a.tuned} (fine-tuned, after)", tuned))
    print("\nPer-class mAP50-95 (after):")
    for index, name in zip(tuned.box.ap_class_index, tuned.box.maps[tuned.box.ap_class_index]):
        print(f"  {NAMES[int(index)]:<11} {name:.3f}")


if __name__ == "__main__":
    main()
