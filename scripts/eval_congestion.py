"""Check the congestion classifier against the dataset's light/medium/heavy clip labels.

    python scripts/eval_congestion.py --archive archive.zip --model yolo11n.pt
"""
from __future__ import annotations

import argparse
import random
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from traffic.pipeline import TrafficProcessor

LABEL_MAP = {"light": "lancar", "medium": "padat", "heavy": "macet"}
LEVELS = ["lancar", "padat", "macet"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--archive", type=Path, default=Path("archive.zip"))
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--per-class", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    with zipfile.ZipFile(a.archive) as z:
        info = z.read("info.txt").decode().splitlines()
        labels = {}
        for line in info:
            if line.startswith("#") or not line.strip():
                continue
            cols = line.split("\t")
            labels[cols[0]] = LABEL_MAP[cols[8].strip()]
        by_class: dict[str, list[str]] = defaultdict(list)
        for name, level in labels.items():
            by_class[level].append(name)
        rng = random.Random(a.seed)
        chosen = [(n, lv) for lv, names in by_class.items() for n in rng.sample(names, min(a.per_class, len(names)))]
        tmp = Path(tempfile.mkdtemp())
        confusion: Counter[tuple[str, str]] = Counter()
        for name, truth in chosen:
            path = tmp / f"{name}.avi"
            path.write_bytes(z.read(f"video/{name}.avi"))
            proc = TrafficProcessor(a.model, 0.25, 0.6, (0.0, 1.0))
            cap = cv2.VideoCapture(str(path))
            frames = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frames += 1
                if frames == 1:
                    continue  # first frame is corrupted in this dataset
                proc.process(frame)
            cap.release()
            votes = proc.congestion_votes
            # ignore the warm-up while the smoothing window fills
            pred = votes.most_common(1)[0][0] if votes else "lancar"
            confusion[(truth, pred)] += 1

    total = sum(confusion.values())
    correct = sum(v for (t, pr), v in confusion.items() if t == pr)
    print("rows = true label, columns = predicted")
    print("          " + "  ".join(f"{l:>7}" for l in LEVELS))
    for t in LEVELS:
        print(f"{t:>9} " + "  ".join(f"{confusion[(t, pr)]:>7}" for pr in LEVELS))
    print(f"accuracy {correct}/{total} = {correct / total:.1%}  (chance with balanced classes: 33%)")


if __name__ == "__main__":
    main()
