"""Merge the CCTV pseudo-label dataset with extra hand-labelled datasets into one 4-class dataset.

Every source is mapped onto the project's classes: car=0, motorcycle=1, bus=2, truck=3.
All trucks (2, 3, 4 or 5+ axles; 4, 6, 8 or more tyres) become the single class "truck".

Sources:
  --base       the pseudo-labelled CCTV dataset written by finetune.py (images/{train,val}, labels/{train,val})
  --inatrc     InaTRC (Indonesia toll-road CCTV), a folder or the .zip.
               Its classes: 0 = non-truck (sedan, pick-up, minibus, bus, MPV, SUV), 1..4 = trucks by axle count.
               Buses sit inside class 0, so a teacher (yolo11x) relabels class-0 boxes that it sees as a bus
               (turn off with --no-fix-inatrc-bus). Every change is written to bus_fix.csv for checking.
  --roboflow   a Roboflow YOLO export, folder or .zip, optionally named: --roboflow "surabaya=path.zip"; repeatable.
               With --complete-roboflow the teacher adds boxes for vehicles the annotators left out, because an
               unlabelled vehicle teaches the model that it is background. Human boxes are never changed.
               Every added box is written to added_labels.csv, and test sets keep the human-only labels in
               labels_human/.
  --roboflow-url  a Roboflow download link; repeatable. Downloaded and unzipped into data/extra/.

Class names of Roboflow datasets are mapped by keyword (see map_name). A name the script cannot place
stops the run with a list of names; place them with --map, e.g. --map "roda 4=car" --map "rambu=drop".
Mapping targets: car, motorcycle, bus, truck, drop (remove the box; for non-vehicles such as person or
plate) or skipimage (leave out images that contain it; for vehicle labels that cannot be mapped, because
dropping a vehicle box would teach the model that the vehicle is background).

Splits: each source keeps its own train/val/test split. train and val are merged; the test splits of
hand-labelled sources are written as separate folders under <out>/test/<source> (images/, labels/,
classes.txt), ready for scripts/evaluate.py. Held-out images of every source take priority: exact duplicates
are removed, and train images that nearly match a val/test image (--near-dup) are dropped and listed in
near_duplicates.csv.

    python scripts/merge_datasets.py --base data/extra/cctv ^
        --inatrc data/extra/InaTRC.zip ^
        --roboflow "surabaya=data/extra/surabaya.zip" --complete-roboflow ^
        --out runs/finetune_data_v5 --device 0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

NAMES = ["car", "motorcycle", "bus", "truck"]
CAR, MOTORCYCLE, BUS, TRUCK = range(4)
TARGETS = {"car": CAR, "motorcycle": MOTORCYCLE, "bus": BUS, "truck": TRUCK, "drop": "drop", "skipimage": "skipimage"}
INATRC_MAP = {0: CAR, 1: TRUCK, 2: TRUCK, 3: TRUCK, 4: TRUCK}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}
COCO_BUS = 5
COCO_MAP = {2: CAR, 3: MOTORCYCLE, 5: BUS, 7: TRUCK}


NOT_VEHICLE = {"person", "pedestrian", "people", "rider", "driver", "orang", "plate", "plat", "license", "helmet",
               "light", "lampu", "sign", "rambu", "face", "bicycle", "cyclist"}
VEHICLE_WORDS = [  # InaTRC counts pick-ups and minibuses as non-truck, so they are cars here too
    (MOTORCYCLE, {"motorcycle", "motorbike", "motor", "scooter", "moped"}),
    (TRUCK, {"truck", "truk", "lorry", "trailer", "tronton", "engkel", "tanker", "container"}),
    (BUS, {"bus", "buses"}),
    (CAR, {"car", "mobil", "sedan", "suv", "mpv", "van", "taxi", "taksi", "jeep", "hatchback"}),
]


def map_name(name: str, overrides: dict[str, object]) -> object | None:
    """Return a class id, 'drop', 'skipimage', or None when the name is unknown or ambiguous.

    Whole words are compared, so "orange" is not "orang" and "cargo" is not "car".
    """
    key = name.strip().lower()
    if key in overrides:
        return overrides[key]
    n = " ".join(re.findall(r"[^\W_]+", key))
    n = re.sub(r"\bmotor (bike|cycle)\b", r"motor\1", n)
    words = set(n.split())
    words |= {w[:-1] for w in words if w.endswith("s") and w != "bus"}
    other = bool(words & NOT_VEHICLE)
    if "sepeda" in words and "motor" not in words:
        return "drop"
    if words & {"pickup", "minibus", "microbus", "angkot"} or re.search(r"\b(pick up|mini bus)\b", n):
        return None if other else CAR
    hits = {c for c, ks in VEHICLE_WORDS if words & ks}
    if len(hits) == 1 and not other:
        return hits.pop()
    if other and not hits:
        return "drop"
    return None  # "vehicle", "roda 4", "motorcycle rider", "car truck": the user must decide


# ---------------------------------------------------------------- reading sources

def read_names(yaml_path: Path) -> list[str]:
    """Read the names list/dict from a Roboflow/Ultralytics data.yaml without needing PyYAML."""
    try:
        import yaml  # ultralytics depends on PyYAML, so it is normally there
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        names = data["names"]
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=int)]
        return [str(x) for x in names]
    except ImportError:
        pass
    text = yaml_path.read_text(encoding="utf-8")
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    m = re.search(r"^names:\s*\n((?:[ \t]+.*\n?)+)", text, re.M)
    if not m:
        raise SystemExit(f"cannot read names from {yaml_path}")
    out = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if line.startswith("-"):
            out.append(line[1:].strip().strip("'\""))
        elif ":" in line:
            out.append(line.split(":", 1)[1].strip().strip("'\""))
    return out


def find_splits(root: Path) -> dict[str, tuple[Path, Path]]:
    """Return {split: (images_dir, labels_dir)} for both <split>/images and images/<split> layouts."""
    found: dict[str, tuple[Path, Path]] = {}
    for d in sorted(root.rglob("*")):
        if not d.is_dir() or d.name not in ("images", "labels"):
            continue
        if d.name == "images":
            if d.parent.name.lower() in SPLIT_ALIASES:  # <split>/images
                split, lbl = SPLIT_ALIASES[d.parent.name.lower()], d.parent / "labels"
                found.setdefault(split, (d, lbl))
        for sub in d.iterdir() if d.name == "images" else []:
            if sub.is_dir() and sub.name.lower() in SPLIT_ALIASES:  # images/<split>
                found.setdefault(SPLIT_ALIASES[sub.name.lower()], (sub, d.parent / "labels" / sub.name))
    return found


def parse_label_line(line: str) -> tuple[int, list[float]] | None:
    """YOLO box (5 fields) or polygon (odd count >= 7) -> (class, [xc, yc, w, h]) clipped to 0..1."""
    p = line.split()
    if len(p) < 5:
        return None
    try:
        c = int(float(p[0]))
        v = [float(x) for x in p[1:]]
    except ValueError:
        return None
    if len(v) == 4:
        xc, yc, w, h = v
    elif len(v) >= 6 and len(v) % 2 == 0:
        xs, ys = v[0::2], v[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        xc, yc, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    else:
        return None
    x0, y0 = max(0.0, xc - w / 2), max(0.0, yc - h / 2)
    x1, y1 = min(1.0, xc + w / 2), min(1.0, yc + h / 2)
    if x1 - x0 <= 1e-4 or y1 - y0 <= 1e-4:
        return None
    return c, [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


# ---------------------------------------------------------------- download / unzip

def unzip_to(archive: Path, dest: Path) -> Path:
    if not dest.exists():
        tmp = dest.with_name(dest.name + "_partial")  # an interrupted unzip must not look complete
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        print(f"unzipping {archive.name} -> {dest}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        tmp.rename(dest)
    return dest


def download_roboflow(url: str, extra: Path, index: int) -> Path:
    dest = extra / f"roboflow_{index}"
    if dest.exists() and any(dest.rglob("data.yaml")):
        print(f"{dest} already downloaded")
        return dest
    zpath = extra / "_downloads" / f"roboflow_{index}.zip"
    zpath.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {url.split('?')[0]} -> {zpath}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(zpath, "wb") as f:
        shutil.copyfileobj(r, f)
    if not zipfile.is_zipfile(zpath):
        raise SystemExit(f"{url} did not return a zip file (expired key or no access?). Saved response in {zpath}")
    return unzip_to(zpath, dest)


# ---------------------------------------------------------------- writing

@dataclass
class Record:
    source: str
    split: str
    img: Path
    lines: list[str]
    human: list[str] | None = field(default=None)  # labels before the teacher added boxes


class Writer:
    def __init__(self, out: Path):
        self.out = out
        self.stats: dict[str, Counter] = defaultdict(Counter)
        self.used: set[Path] = set()

    def folder(self, kind: str, split: str, source: str) -> Path:
        d = self.out / "test" / source / kind if split == "test" else self.out / kind / split
        d.mkdir(parents=True, exist_ok=True)
        return d

    def add(self, r: Record) -> None:
        convert = r.img.suffix.lower() == ".webp"  # evaluate.py does not read .webp
        img_dir = self.folder("images", r.split, r.source)
        stem, n = f"{r.source}_{r.img.stem}", 1
        while img_dir / stem in self.used:  # a.jpg and a.png would share one label file
            n += 1
            stem = f"{r.source}_{r.img.stem}_{n}"
        self.used.add(img_dir / stem)
        if convert:
            import cv2
            cv2.imwrite(str(img_dir / f"{stem}.png"), cv2.imread(str(r.img)))
        else:  # copied, not linked: ultralytics may rewrite damaged JPEGs in place
            shutil.copy2(r.img, img_dir / f"{stem}{r.img.suffix.lower()}")
        (self.folder("labels", r.split, r.source) / f"{stem}.txt").write_text("\n".join(r.lines))
        if r.split == "test":
            (self.out / "test" / r.source / "classes.txt").write_text("\n".join(NAMES))
            if r.human is not None:
                (self.folder("labels_human", r.split, r.source) / f"{stem}.txt").write_text("\n".join(r.human))
        st = self.stats[f"{r.source}/{r.split}"]
        st["images"] += 1
        st.update(NAMES[int(ln.split()[0])] for ln in r.lines)


def fmt(c: int, b: list[float]) -> str:
    return f"{c} " + " ".join(f"{x:.6f}" for x in b)


def iter_images(img_dir: Path) -> list[Path]:
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)


# ---------------------------------------------------------------- leaks between splits

def drop_exact_duplicates(records: list[Record]) -> tuple[list[Record], int]:
    """Keep one copy of each image; test wins over val, val over train, whatever the source."""
    order = {"test": 0, "val": 1, "train": 2}
    with ThreadPoolExecutor(8) as ex:
        digests = list(ex.map(lambda r: hashlib.md5(r.img.read_bytes()).hexdigest(), records))
    seen: set[str] = set()
    kept = []
    for r, d in sorted(zip(records, digests), key=lambda t: order[t[0].split]):
        if d not in seen:
            seen.add(d)
            kept.append(r)
    return kept, len(records) - len(kept)


def thumbnail(path: Path, size: int = 32):
    import cv2
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f"cannot read image {path}")
    return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)


def nearest_held_out(train: list[Record], held: list[Record], device: str = "cpu") -> list[tuple[float, int]]:
    """For each train image: (distance, index) of the closest held-out image.

    Distance is the largest change in any cell of a 32x32 grey thumbnail. A mean would call every frame of a
    fixed camera a duplicate; the maximum still sees a vehicle that moved. Mirrored copies count as well,
    because Roboflow exports contain flipped train images.
    """
    import numpy as np
    import torch
    dev = torch.device(f"cuda:{device}" if device.isdigit() else device)
    with ThreadPoolExecutor(8) as ex:
        a, b = (torch.from_numpy(np.stack(list(ex.map(lambda r: thumbnail(r.img), rs)))).flatten(1).float().to(dev)
                for rs in (train, held))
    out = []
    both = torch.cat([b, b.view(-1, 32, 32).flip(2).flatten(1)])
    for chunk in a.split(512):
        d, i = torch.cdist(chunk, both, p=float("inf")).min(1)
        i %= len(b)
        out += zip(d.tolist(), i.tolist())
    return out


def drop_near_duplicates(records: list[Record], threshold: float, log_path: Path, device: str = "cpu") -> list[Record]:
    train, held = [r for r in records if r.split == "train"], [r for r in records if r.split != "train"]
    if threshold <= 0 or not train or not held:
        return records
    kept = []
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["source", "train_image", "held_out_source", "held_out_split", "held_out_image", "distance"])
        for r, (d, i) in zip(train, nearest_held_out(train, held, device)):
            if d > threshold:
                kept.append(r)
            else:
                log.writerow([r.source, r.img.name, held[i].source, held[i].split, held[i].img.name, f"{d:.1f}"])
    print(f"removed {len(train) - len(kept)} train images that nearly match a val/test image, see {log_path}")
    return held + kept


# ---------------------------------------------------------------- sources

def read_base(base: Path) -> list[Record]:
    out = []
    for split in ("val", "train"):
        img_dir, lbl_dir = base / "images" / split, base / "labels" / split
        if not img_dir.is_dir():
            raise SystemExit(f"{img_dir} not found; --base must be finetune.py's dataset folder")
        for img in iter_images(img_dir):
            lbl = lbl_dir / f"{img.stem}.txt"
            lines = [ln for ln in (lbl.read_text().splitlines() if lbl.exists() else []) if ln.strip()]
            out.append(Record("cctv", split, img, lines))
    return out


def iou(a: list[float], b: list[float]) -> float:
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def missing_boxes(human: list[tuple[int, list[float]]], found: list[tuple[int, list[float], float]],
                  max_iou: float = 0.4, max_inside: float = 0.7) -> list[tuple[int, list[float], float]]:
    """Teacher boxes (class, box, conf) for vehicles that have no human box yet.

    A box is a repeat if it overlaps a known box of any class, or if one lies mostly inside the other and both
    are motorcycles or both are not (a truck's cabin seen as a car). A motorcycle in front of a car is kept.
    """
    known = [(c, b) for c, b in human]
    out = []
    for c, b, conf in sorted(found, key=lambda t: -t[2]):
        repeat = False
        for kc, kb in known:
            o = iou(b, kb)
            inter = o * (b[2] * b[3] + kb[2] * kb[3]) / (1 + o)
            inside = inter / min(b[2] * b[3], kb[2] * kb[3])
            if o >= max_iou or (inside >= max_inside and (c == MOTORCYCLE) == (kc == MOTORCYCLE)):
                repeat = True
                break
        if not repeat:
            known.append((c, b))
            out.append((c, b, conf))
    return out


def teacher_boxes(teacher, images: list[Path], classes: list[int], conf: float, args: argparse.Namespace, label: str):
    """Yield [(coco class, xywhn, conf), ...] per image, in order."""
    for k in range(0, len(images), args.teacher_batch):
        part = [str(p) for p in images[k:k + args.teacher_batch]]
        for r in teacher.predict(part, imgsz=args.teacher_imgsz, conf=conf, classes=classes, batch=len(part),
                                 device=args.device, verbose=False):
            yield list(zip(r.boxes.cls.int().tolist(), r.boxes.xywhn.tolist(), r.boxes.conf.tolist()))
        if k // args.teacher_batch % 50 == 0 or k + len(part) == len(images):
            print(f"{label}: {k + len(part)}/{len(images)}", flush=True)


def parse_file(lbl: Path) -> list[tuple[int, list[float]]]:
    parsed = [parse_label_line(ln) for ln in (lbl.read_text().splitlines() if lbl.exists() else [])]
    return [p for p in parsed if p]


def read_inatrc(root: Path, args: argparse.Namespace, teacher, log_path: Path) -> list[Record]:
    splits = find_splits(root)
    if not splits:
        raise SystemExit(f"no train/val/test images found under {root}")
    out = []
    with open(log_path, "w", newline="", encoding="utf-8") as logf:
        log = csv.writer(logf)
        log.writerow(["split", "image", "box_xywhn", "teacher_conf", "iou"])
        for split, (img_dir, lbl_dir) in splits.items():
            images = iter_images(img_dir)
            found = (teacher_boxes(teacher, images, [COCO_BUS], args.bus_conf, args, f"inatrc {split}")
                     if args.fix_inatrc_bus else ([] for _ in images))
            for img, buses in zip(images, found, strict=True):
                boxes = [[INATRC_MAP[c], b] for c, b in parse_file(lbl_dir / f"{img.stem}.txt") if c in INATRC_MAP]
                for box in boxes:
                    if box[0] != CAR or not buses:
                        continue
                    _, b, conf = max(buses, key=lambda t: iou(box[1], t[1]))
                    o = iou(box[1], b)
                    if o >= args.bus_iou:
                        box[0] = BUS
                        log.writerow([split, img.name, " ".join(f"{x:.4f}" for x in box[1]), f"{conf:.2f}", f"{o:.2f}"])
                out.append(Record("inatrc", split, img, [fmt(c, b) for c, b in boxes]))
    print(f"inatrc buses relabelled by the teacher are listed in {log_path}")
    return out


def read_roboflow(root: Path, source: str, overrides: dict[str, object], args: argparse.Namespace | None = None,
                  teacher=None, log=None) -> list[Record]:
    yamls = sorted(root.rglob("data.yaml"))
    if not yamls:
        raise SystemExit(f"no data.yaml under {root}; is it a Roboflow YOLO export?")
    names = read_names(yamls[0])
    mapping = {i: map_name(n, overrides) for i, n in enumerate(names)}
    print(f"{source} classes:", {names[i]: (NAMES[m] if isinstance(m, int) else m) for i, m in mapping.items()})
    splits = find_splits(yamls[0].parent)
    if not {"train", "val"} <= set(splits):
        raise SystemExit(f"{yamls[0].parent} has splits {sorted(splits)}; train and valid are both needed")
    out = []
    skipped = Counter()
    for split, (img_dir, lbl_dir) in splits.items():
        todo = []
        for img in iter_images(img_dir):
            boxes = [(mapping.get(c, "skipimage"), b) for c, b in parse_file(lbl_dir / f"{img.stem}.txt")]
            if any(m == "skipimage" for m, _ in boxes):
                skipped[split] += 1
                continue
            todo.append((img, [(m, b) for m, b in boxes if m != "drop"]))
        found = (teacher_boxes(teacher, [i for i, _ in todo], list(COCO_MAP), args.complete_conf, args,
                               f"{source} {split}") if teacher else ([] for _ in todo))
        for (img, human), seen in zip(todo, found, strict=True):
            extra = missing_boxes(human, [(COCO_MAP[c], b, conf) for c, b, conf in seen])
            for c, b, conf in extra:
                log.writerow([source, split, img.name, NAMES[c], " ".join(f"{x:.4f}" for x in b), f"{conf:.2f}"])
            lines = [fmt(c, b) for c, b in human]
            out.append(Record(source, split, img, lines + [fmt(c, b) for c, b, _ in extra], lines if teacher else None))
    if skipped:
        print(f"{source}: left out images containing skipimage classes: {dict(skipped)}")
    return out


def check_names(roots: list[tuple[str, Path]], overrides: dict[str, object]) -> None:
    """Stop before writing anything if a class name cannot be mapped."""
    unknown = defaultdict(list)
    for source, root in roots:
        yamls = sorted(root.rglob("data.yaml"))
        if not yamls:
            raise SystemExit(f"no data.yaml under {root}; is it a Roboflow YOLO export?")
        for n in read_names(yamls[0]):
            if map_name(n, overrides) is None:
                unknown[source].append(n)
    if unknown:
        print("These class names cannot be mapped automatically:")
        for source, ns in unknown.items():
            print(f"  {source}: {ns}")
        print('Add one --map per name, e.g. --map "roda 4=car" --map "vehicle=skipimage"')
        print("targets: car, motorcycle, bus, truck, drop, skipimage")
        sys.exit(2)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=Path("data/extra/cctv"))
    p.add_argument("--no-base", action="store_true", help="leave out the CCTV pseudo-label dataset")
    p.add_argument("--inatrc", type=Path, default=None, help="InaTRC folder or .zip")
    p.add_argument("--roboflow", action="append", default=[], help="Roboflow YOLO export folder or .zip, or name=path")
    p.add_argument("--complete-roboflow", action="store_true", help="let the teacher label vehicles that have no box")
    p.add_argument("--complete-conf", type=float, default=0.5, help="teacher confidence to add a missing box")
    p.add_argument("--near-dup", type=float, default=26.0, help="drop train images this close to val/test (0 = off)")
    p.add_argument("--roboflow-url", action="append", default=[], help="Roboflow download link")
    p.add_argument("--extra", type=Path, default=Path("data/extra"), help="where downloads and unzips go")
    p.add_argument("--map", action="append", default=[], help='"class name=target", repeatable')
    p.add_argument("--out", type=Path, default=Path("runs/finetune_data_v5"))
    p.add_argument("--overwrite", action="store_true", help="replace an existing --out made by this script")
    p.add_argument("--teacher-batch", type=int, default=4)
    p.add_argument("--teacher", type=Path, default=Path("yolo11x.pt"))
    p.add_argument("--teacher-imgsz", type=int, default=960)
    p.add_argument("--bus-conf", type=float, default=0.5, help="teacher confidence to call an InaTRC box a bus")
    p.add_argument("--bus-iou", type=float, default=0.5, help="overlap between InaTRC box and teacher bus box")
    p.add_argument("--no-fix-inatrc-bus", dest="fix_inatrc_bus", action="store_false")
    p.add_argument("--device", default=None)
    a = p.parse_args()
    if a.device is None:
        try:
            import torch
            a.device = "0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            a.device = "cpu"

    overrides: dict[str, object] = {}
    for m in a.map:
        name, sep, target = m.rpartition("=")
        if not sep or target.strip().lower() not in TARGETS:
            p.error(f"bad --map {m!r}; use 'name=target' with target in {list(TARGETS)}")
        overrides[name.strip().lower()] = TARGETS[target.strip().lower()]

    if a.out.exists() and any(a.out.iterdir()):
        if not a.overwrite:
            p.error(f"{a.out} already exists; choose another --out or pass --overwrite")
        if not (a.out / "merge_report.json").exists():
            p.error(f"{a.out} was not finished by this script; delete it yourself if it is not needed")

    roboflow = []
    for i, spec in enumerate(a.roboflow, 1):
        name, sep, path = spec.partition("=")
        name, path = (name, Path(path)) if sep else (f"roboflow_{i}", Path(spec))
        if not re.fullmatch(r"[\w-]+", name) or name in {"cctv", "inatrc", *(n for n, _ in roboflow)}:
            p.error(f"bad or repeated source name {name!r}")
        roboflow.append((name, unzip_to(path, a.extra / name) if path.suffix.lower() == ".zip" else path))
    for i, url in enumerate(a.roboflow_url, len(roboflow) + 1):
        roboflow.append((f"roboflow_{i}", download_roboflow(url, a.extra, i)))
    check_names(roboflow, overrides)

    inatrc = a.inatrc
    if inatrc is not None and inatrc.suffix.lower() == ".zip":
        inatrc = unzip_to(inatrc, a.extra / "inatrc")

    teacher = None
    if (inatrc is not None and a.fix_inatrc_bus) or (roboflow and a.complete_roboflow):
        from ultralytics import YOLO
        teacher = YOLO(str(a.teacher))

    if a.out.exists():
        shutil.rmtree(a.out)
    a.out.mkdir(parents=True)
    records = [] if a.no_base else read_base(a.base)
    if inatrc is not None:
        records += read_inatrc(inatrc, a, teacher, a.out / "bus_fix.csv")
    with open(a.out / "added_labels.csv", "w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["source", "split", "image", "class", "box_xywhn", "teacher_conf"])
        for source, root in roboflow:
            records += read_roboflow(root, source, overrides, a, teacher if a.complete_roboflow else None, log)
    records, dupes = drop_exact_duplicates(records)
    print(f"removed {dupes} exact duplicate images")
    records = drop_near_duplicates(records, a.near_dup, a.out / "near_duplicates.csv", a.device)
    w = Writer(a.out)
    for r in records:
        w.add(r)

    yaml = a.out / "traffic.yaml"
    yaml.write_text(f"path: {a.out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                    "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    report = {k: dict(v) for k, v in sorted(w.stats.items())}
    (a.out / "merge_report.json").write_text(json.dumps(report, indent=2))

    totals: dict[str, Counter] = defaultdict(Counter)
    print(f"\n{'source/split':<22}{'images':>8}" + "".join(f"{n:>12}" for n in NAMES))
    for k, st in sorted(w.stats.items()):
        print(f"{k:<22}{st['images']:>8}" + "".join(f"{st[n]:>12}" for n in NAMES))
        totals[k.split("/")[1]].update(st)
    for split, st in sorted(totals.items()):
        print(f"{'TOTAL ' + split:<22}{st['images']:>8}" + "".join(f"{st[n]:>12}" for n in NAMES))
    print(f"\nwrote {yaml}")
    tests = sorted((a.out / "test").glob("*")) if (a.out / "test").exists() else []
    for t in tests:
        print(f"test set: {t}  ->  python scripts/evaluate.py --data {t.as_posix()} --models ...")


if __name__ == "__main__":
    main()
