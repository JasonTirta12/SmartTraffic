"""Fine-tune yolo11n on the local traffic clips: video/avi (UCSD I-5, 320x240) and video/mp4 (960x540).

The clips have no boxes, so a large teacher (yolo11x) pseudo-labels them and the small
student (yolo11n) is fine-tuned on those labels (knowledge distillation). The goal is a
student whose accuracy is close to the teacher's while keeping the student's latency.

Pseudo-labels are cleaned with tracking: the teacher tracks vehicles through each clip,
tracks that only flicker for a frame or two are dropped, short gaps are filled by
interpolation, and each track keeps one majority-vote class.

Validation is split by group, never by frame: .avi clips by hour block (from the file
name), .mp4 clips by recording site (the first 3 digits of MVI_xxxyy). Neighbouring
clips are near-identical, so a random split would leak answers into validation.

    python scripts/finetune.py --video-dir video --device 0

To train on a merged dataset (CCTV pseudo-labels + hand-labelled InaTRC/Roboflow sets, built by
scripts/merge_datasets.py) skip the labelling step with --data:

    python scripts/finetune.py --data runs/finetune_data_v5/traffic.yaml --name finetune_v5 ^
        --output yolo11n-traffic-v5.pt --freeze 0 --device 0
"""
from __future__ import annotations

import argparse
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# COCO ids -> fine-tuned class ids
CLASS_MAP = {2: 0, 3: 1, 5: 2, 7: 3}
INV_CLASS_MAP = {v: k for k, v in CLASS_MAP.items()}
NAMES = ["car", "motorcycle", "bus", "truck"]


def find_clips(video_dir: Path, archive: Path | None, raw: Path) -> list[Path]:
    clips = sorted([*video_dir.rglob("*.avi"), *video_dir.rglob("*.mp4")]) if video_dir.is_dir() else []
    if not clips and archive is not None and archive.exists():
        if not raw.exists():
            with zipfile.ZipFile(archive) as z:
                z.extractall(raw, [n for n in z.namelist() if n.startswith("video/") and n.endswith(".avi")])
        clips = sorted(raw.rglob("*.avi"))
    if not clips:
        raise SystemExit(f"No .avi or .mp4 clips in {video_dir} (and no usable --archive)")
    return clips


def group_of(clip: Path) -> str:
    """Clips in one group are recorded close together and must share a split.

    cctv052x2004080516x01638.avi -> 'avi:2004080516' (date + hour)
    MVI_40981.mp4                -> 'mp4:409'        (recording site)
    """
    if clip.suffix.lower() == ".mp4":
        digits = clip.stem.split("_")[-1]
        return f"mp4:{digits[:3]}"
    parts = clip.stem.split("x")
    return f"avi:{parts[1] if len(parts) >= 3 else clip.stem}"


def split_clips(clips: list[Path], val_ratio: float, seed: int) -> dict[Path, str]:
    """Pick whole groups for validation, separately per format, so both formats are validated."""
    rng = random.Random(seed)
    val: set[Path] = set()
    by_kind: dict[str, list[Path]] = defaultdict(list)
    for c in clips:
        by_kind[c.suffix.lower()].append(c)
    for kind_clips in by_kind.values():
        groups: dict[str, list[Path]] = defaultdict(list)
        for c in kind_clips:
            groups[group_of(c)].append(c)
        target = max(1, round(len(kind_clips) * val_ratio))
        order = sorted(groups)
        rng.shuffle(order)
        picked: set[Path] = set()
        for g in order:
            if len(picked) >= target:
                break
            if len(picked) + len(groups[g]) >= len(kind_clips):  # always leave something to train on
                continue
            picked.update(groups[g])
        val |= picked
    print("val groups:", sorted({group_of(c) for c in val}))
    return {c: ("val" if c in val else "train") for c in clips}


def interpolate(a: list[float], b: list[float], t: float) -> list[float]:
    return [x + (y - x) * t for x, y in zip(a, b)]


def label_clip(teacher: YOLO, clip: Path, track_stride: int, save_stride: int,
               args: argparse.Namespace, stats: Counter) -> dict[int, tuple]:
    """Track one clip with the teacher; return {frame_index: (frame, [label lines])} for saved frames.

    The teacher sees every `track_stride`-th frame. Only every `save_stride`-th frame is
    kept in memory and saved, so long clips do not fill the RAM.
    """
    if teacher.predictor is not None:
        teacher.predictor.trackers = []  # fresh tracker (and ids) for every clip
    saved: dict[int, object] = {}
    tracks: dict[int, dict[int, tuple[int, list[float]]]] = defaultdict(dict)
    cap = cv2.VideoCapture(str(clip))
    index = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        # frame 0 of the UCSD clips is corrupted by another video signal (see README_TRAFFICDB)
        if index >= 1 and index % track_stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if index % save_stride == 0:
                saved[index] = frame
            res = teacher.track(frame, persist=True, tracker=args.tracker, imgsz=args.teacher_imgsz,
                                conf=args.teacher_conf, classes=list(CLASS_MAP), device=args.device,
                                verbose=False)[0]
            boxes = res.boxes
            if boxes is not None and boxes.id is not None:
                for tid, c, xywhn in zip(boxes.id.int().tolist(), boxes.cls.int().tolist(), boxes.xywhn.tolist()):
                    tracks[tid][index] = (c, xywhn)
                    stats["raw_boxes"] += 1
        index += 1
    cap.release()

    per_frame: dict[int, list[str]] = defaultdict(list)
    for hits in tracks.values():
        if len(hits) < args.min_track_len:
            stats["dropped_tracks"] += 1
            stats["dropped_boxes"] += len(hits)
            continue
        stats["kept_tracks"] += 1
        cls = CLASS_MAP[Counter(c for c, _ in hits.values()).most_common(1)[0][0]]
        idxs = sorted(hits)
        filled = {i: hits[i][1] for i in idxs}
        for a, b in zip(idxs, idxs[1:]):
            missing = (b - a) // track_stride - 1  # tracked frames without a hit
            if 0 < missing <= args.max_gap:
                for i in range(a + track_stride, b, track_stride):
                    filled[i] = interpolate(hits[a][1], hits[b][1], (i - a) / (b - a))
                    stats["interpolated_boxes"] += 1
        for i, (x, y, w, h) in filled.items():
            if i in saved:
                per_frame[i].append(f"{cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")

    return {i: (frame, per_frame.get(i, [])) for i, frame in saved.items()}


def write_yaml(path: Path, root: Path, names: dict[int, str] | list[str]) -> Path:
    items = names.items() if isinstance(names, dict) else enumerate(names)
    path.write_text(
        f"path: {root.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in items)
    )
    return path


def prepare(args: argparse.Namespace) -> Path:
    out: Path = args.work
    dataset = out / "dataset"
    if dataset.exists():
        shutil.rmtree(dataset)  # a previous labelling run was interrupted; start clean
    clips = find_clips(args.video_dir, args.archive, out / "raw")
    if args.limit_clips:
        step = max(1, len(clips) // args.limit_clips)
        clips = clips[::step][: args.limit_clips]
    split = split_clips(clips, args.val_ratio, args.seed)
    for s in ("train", "val"):
        for kind in ("images", "labels"):
            (dataset / kind / s).mkdir(parents=True, exist_ok=True)

    teacher = YOLO(str(args.teacher))
    stats: Counter = Counter()
    per_class: Counter = Counter()
    for n, (clip, s) in enumerate(split.items(), 1):
        mp4 = clip.suffix.lower() == ".mp4"
        track_stride = args.mp4_track_stride if mp4 else 1
        save_stride = args.hd_stride if mp4 else args.stride
        kind = "mp4" if mp4 else "avi"
        for index, (frame, lines) in label_clip(teacher, clip, track_stride, save_stride, args, stats).items():
            stem = f"{clip.stem}_{index:05d}"
            cv2.imwrite(str(dataset / "images" / s / f"{stem}.jpg"), frame)
            (dataset / "labels" / s / f"{stem}.txt").write_text("\n".join(lines))
            stats[f"{s}_{kind}_frames"] += 1
            stats[f"{s}_boxes"] += len(lines)
            per_class.update(NAMES[int(line.split()[0])] for line in lines)
        stats[f"{s}_{kind}_clips"] += 1
        print(f"\rlabelled {n}/{len(split)} clips", end="", flush=True)
    print()
    print("stats:", dict(stats))
    print("boxes per class:", dict(per_class))
    return write_yaml(out / "traffic.yaml", dataset, NAMES)


def prepare_coco_val(work: Path, coco_names: dict[int, str]) -> Path:
    """Copy the val split with labels mapped back to COCO ids, so COCO models can be scored."""
    src = work / "dataset"
    dst = work / "coco_val"
    if dst.exists():
        shutil.rmtree(dst)
    for d in ("images/val", "labels/val", "images/train"):  # ultralytics expects the train key to resolve
        (dst / d).mkdir(parents=True)
    for img in (src / "images/val").glob("*.jpg"):
        shutil.copy2(img, dst / "images/val" / img.name)
    for lbl in (src / "labels/val").glob("*.txt"):
        lines = []
        for line in lbl.read_text().splitlines():
            if line.strip():
                c, *rest = line.split()
                lines.append(" ".join([str(INV_CLASS_MAP[int(c)]), *rest]))
        (dst / "labels/val" / lbl.name).write_text("\n".join(lines))
    return write_yaml(work / "coco_val.yaml", dst, coco_names)


def export_manual(work: Path, n: int, dest: Path) -> None:
    """Copy n evenly spaced val frames (with pseudo-labels as pre-annotations) for hand labelling."""
    imgs = sorted((work / "dataset/images/val").glob("*.jpg"))
    if not imgs:
        return
    step = max(1, len(imgs) // n)
    picked = imgs[::step][:n]
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    for img in picked:
        shutil.copy2(img, dest / "images" / img.name)
        lbl = work / "dataset/labels/val" / f"{img.stem}.txt"
        if lbl.exists():
            shutil.copy2(lbl, dest / "labels" / lbl.name)
    (dest / "classes.txt").write_text("\n".join(NAMES))
    print(f"exported {len(picked)} frames for hand labelling to {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video-dir", type=Path, default=Path("video"), help="searched recursively for .avi and .mp4")
    p.add_argument("--archive", type=Path, default=None, help="optional archive.zip, used if --video-dir has no clips")
    p.add_argument("--teacher", type=Path, default=Path("yolo11x.pt"))
    p.add_argument("--teacher-imgsz", type=int, default=960)
    p.add_argument("--teacher-conf", type=float, default=0.25)
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--min-track-len", type=int, default=3, help="drop teacher tracks seen in fewer tracked frames")
    p.add_argument("--max-gap", type=int, default=2, help="fill track gaps up to this many tracked frames")
    p.add_argument("--stride", type=int, default=2, help=".avi: save every n-th frame")
    p.add_argument("--hd-stride", type=int, default=10, help=".mp4: save every n-th frame")
    p.add_argument("--mp4-track-stride", type=int, default=2, help=".mp4: teacher tracks every n-th frame")
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--limit-clips", type=int, default=0, help="debug: use only n clips")
    p.add_argument("--base", default="yolo11n.pt")
    p.add_argument("--work", type=Path, default=Path("runs/finetune_data"))
    p.add_argument("--name", default="finetune")
    p.add_argument("--output", type=Path, default=Path("yolo11n-traffic.pt"))
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=2, help="dataloader workers; more can run out of RAM on Windows")
    p.add_argument("--optimizer", default="AdamW")
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--freeze", type=int, default=10, help="freeze the first n layers (backbone)")
    p.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--relabel", action="store_true", help="redo pseudo-labelling even if traffic.yaml exists")
    p.add_argument("--export-manual", type=int, default=0, help="copy n val frames to <work>/manual_label")
    p.add_argument("--data", type=Path, default=None,
                   help="train on this data yaml (e.g. from merge_datasets.py) and skip pseudo-labelling")
    a = p.parse_args()
    if a.hd_stride % a.mp4_track_stride:
        p.error("--hd-stride must be a multiple of --mp4-track-stride")

    if a.data is not None:
        if not a.data.exists():
            p.error(f"{a.data} not found")
        yaml = a.data
    else:
        yaml = a.work / "traffic.yaml"
        if a.relabel or not yaml.exists():
            yaml = prepare(a)

    if a.export_manual:
        export_manual(a.work, a.export_manual, a.work / "manual_label")

    tuned = YOLO(a.base)
    tuned.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                seed=a.seed, project=str(a.work.parent.resolve()), name=a.name, exist_ok=True,
                patience=a.patience, workers=a.workers, optimizer=a.optimizer, lr0=a.lr0,
                freeze=a.freeze, flipud=0.0, plots=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(tuned.trainer.best), a.output)

    if a.data is not None:
        # the merged val split mixes hand labels and pseudo-labels, so score on the hand-labelled sets instead
        print(f"saved {a.output}")
        print("score it on hand-labelled data, e.g.:")
        print(f"  python scripts/evaluate.py --data runs/manual_test --models yolo11n.pt {a.output} yolo11x.pt@960")
        for t in sorted((a.data.parent / "test").glob("*")):
            print(f"  python scripts/evaluate.py --data {t.as_posix()} --models yolo11n.pt {a.output} yolo11x.pt@960"
                  f" --work runs/eval_{t.name}")
        return

    # score student, stock model and teacher on the same val frames
    rows = []
    for label, weights, imgsz in (("stock", a.base, a.imgsz), ("fine-tuned", str(a.output), a.imgsz),
                                  ("teacher", str(a.teacher), a.teacher_imgsz)):
        model = YOLO(weights)
        if len(model.names) > len(NAMES):
            r = model.val(data=str(prepare_coco_val(a.work, model.names)), imgsz=imgsz, device=a.device,
                          classes=list(CLASS_MAP), verbose=False, plots=False)
        else:
            r = model.val(data=str(yaml), imgsz=imgsz, device=a.device, verbose=False, plots=False)
        rows.append((f"{label} ({Path(weights).name}@{imgsz})", r.box.map50, r.box.map, r.speed["inference"]))

    print("\nscored against the teacher's cleaned pseudo-labels on the val groups, not hand labels")
    print("(the teacher row is a ceiling: the labels come from it)")
    print(f"{'model':<40}{'mAP50':>8}{'mAP50-95':>10}{'ms/img':>9}")
    for name, m50, m, ms in rows:
        print(f"{name:<40}{m50:>8.3f}{m:>10.3f}{ms:>9.1f}")
    print(f"saved {a.output}")


if __name__ == "__main__":
    main()
