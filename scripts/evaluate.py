"""Score detectors on a hand-labelled test set.

The test set is a folder with images/, labels/ (YOLO format, ids car=0 motorcycle=1
bus=2 truck=3) and classes.txt, as written by `finetune.py --export-manual`.
COCO models (80 classes) are scored on a copy of the labels mapped back to COCO ids.

    python scripts/evaluate.py --data runs/manual_test --device 0

A model can carry its own image size: yolo11x.pt@960.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finetune import CLASS_MAP, INV_CLASS_MAP, NAMES, write_yaml  # noqa: E402

DEFAULT_MODELS = ["yolo11n.pt", "yolo11n-traffic.pt", "yolo11s-traffic.pt", "yolo11x.pt@960"]


def build_split(src: Path, dst: Path, names: dict[int, str] | list[str], remap: dict[int, int] | None) -> Path:
    """Copy src images/labels into dst/images/val, dst/labels/val, optionally remapping class ids."""
    if dst.exists():
        shutil.rmtree(dst)
    for d in ("images/val", "labels/val", "images/train"):  # ultralytics expects the train key to resolve
        (dst / d).mkdir(parents=True)
    for img in sorted((src / "images").iterdir()):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        shutil.copy2(img, dst / "images/val" / img.name)
        lbl = src / "labels" / f"{img.stem}.txt"
        lines = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c, *rest = line.split()
                    c = int(c)
                    lines.append(" ".join([str(remap[c] if remap else c), *rest]))
        (dst / "labels/val" / f"{img.stem}.txt").write_text("\n".join(lines))
    return write_yaml(dst / "data.yaml", dst, names)


def parse_model(spec: str, default_imgsz: int) -> tuple[str, int]:
    path, _, size = spec.partition("@")
    return path, int(size) if size else default_imgsz


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("runs/manual_test"), help="hand-labelled folder")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="weights, optionally path@imgsz")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--work", type=Path, default=Path("runs/manual_test_eval"))
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    if not (a.data / "images").exists():
        raise SystemExit(f"{a.data}/images not found")

    yamls: dict[str, Path] = {}
    rows = []
    for spec in a.models:
        path, imgsz = parse_model(spec, a.imgsz)
        if not Path(path).exists():
            print(f"skip {path}: file not found")
            continue
        model = YOLO(path)
        coco = len(model.names) > len(NAMES)
        if coco:
            if "coco" not in yamls:
                yamls["coco"] = build_split(a.data, a.work / "coco", model.names, INV_CLASS_MAP)
            data, classes = yamls["coco"], list(CLASS_MAP)
        else:
            if "four" not in yamls:
                yamls["four"] = build_split(a.data, a.work / "four", NAMES, None)
            data, classes = yamls["four"], None
        r = model.val(data=str(data), imgsz=imgsz, device=a.device, classes=classes,
                      verbose=False, plots=False, project=str(a.work.resolve()), name="val", exist_ok=True)
        per_class = {}
        for i, c in enumerate(r.box.ap_class_index):
            c = int(c)
            name = NAMES[CLASS_MAP[c]] if coco else NAMES[c]
            per_class[name] = float(r.box.ap50[i])
        rows.append((f"{Path(path).name}@{imgsz}", r.box.map50, r.box.map, per_class, r.speed["inference"]))

    print(f"\nscored against {a.data} ({sum(1 for _ in (a.data / 'images').iterdir())} images)")
    head = f"{'model':<26}{'mAP50':>8}{'mAP50-95':>10}" + "".join(f"{n:>12}" for n in NAMES) + f"{'ms/img':>9}"
    print(head)
    print("-" * len(head))
    for name, m50, m, per_class, ms in rows:
        cells = "".join(f"{per_class[n]:>12.3f}" if n in per_class else f"{'-':>12}" for n in NAMES)
        print(f"{name:<26}{m50:>8.3f}{m:>10.3f}{cells}{ms:>9.1f}")
    print("per-class columns are mAP50; '-' means no instances of that class in the test set")


if __name__ == "__main__":
    main()
