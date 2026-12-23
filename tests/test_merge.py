import csv
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from merge_datasets import (BUS, CAR, MOTORCYCLE, TRUCK, Record, Writer, drop_exact_duplicates,  # noqa: E402
                            drop_near_duplicates, map_name, missing_boxes, parse_label_line, read_roboflow)


class NameTest(unittest.TestCase):
    def test_vehicle_names(self):
        for name, want in {"Car": CAR, "cars": CAR, "motor bike": MOTORCYCLE, "sepeda-motor": MOTORCYCLE,
                           "bus": BUS, "Buses": BUS, "dump_truck": TRUCK, "pickup truck": CAR, "mini bus": CAR}.items():
            self.assertEqual(map_name(name, {}), want, name)

    def test_whole_words_only(self):
        for name in ("orange", "cargo", "cart", "business"):
            self.assertIsNone(map_name(name, {}), name)

    def test_ambiguous_names_are_left_to_the_user(self):
        for name in ("motorcycle rider", "car truck", "vehicle", "roda 4"):
            self.assertIsNone(map_name(name, {}), name)
        self.assertEqual(map_name("Roda 4", {"roda 4": CAR}), CAR)

    def test_non_vehicles_are_dropped(self):
        for name in ("person", "license-plate", "sepeda", "bicycle"):
            self.assertEqual(map_name(name, {}), "drop", name)


class LabelTest(unittest.TestCase):
    def test_box_and_polygon(self):
        for line in ("2 0.5 0.5 0.2 0.4", "2 0.4 0.3 0.6 0.3 0.6 0.7 0.4 0.7"):
            c, box = parse_label_line(line)
            self.assertEqual(c, 2)
            np.testing.assert_allclose(box, [0.5, 0.5, 0.2, 0.4], atol=1e-9)

    def test_clipped_and_broken_lines(self):
        np.testing.assert_allclose(parse_label_line("0 0 0.5 0.2 0.2")[1], [0.05, 0.5, 0.1, 0.2], atol=1e-9)
        for line in ("", "0 1 2", "0 a b c d", "0 0.5 0.5 0 0.1"):
            self.assertIsNone(parse_label_line(line), line)


class MissingBoxTest(unittest.TestCase):
    human = [(TRUCK, [0.5, 0.5, 0.4, 0.4])]

    def test_repeats_are_ignored_whatever_the_class(self):
        found = [(CAR, [0.51, 0.5, 0.4, 0.4], 0.9), (CAR, [0.4, 0.5, 0.1, 0.2], 0.8)]  # same truck, and its cabin
        self.assertEqual(missing_boxes(self.human, found), [])

    def test_new_vehicles_are_added_once(self):
        moto = (MOTORCYCLE, [0.5, 0.6, 0.05, 0.1], 0.7)  # in front of the truck
        car = (CAR, [0.1, 0.1, 0.1, 0.1], 0.9)
        again = (TRUCK, [0.1, 0.1, 0.1, 0.1], 0.6)
        self.assertEqual(missing_boxes(self.human, [moto, again, car]), [car, moto])


class DatasetTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.scene = np.random.default_rng(0).integers(0, 255, (32, 32), np.uint8).repeat(10, 0).repeat(10, 1)

    def image(self, name, img):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), img)
        return path

    def test_exact_duplicate_is_removed_from_train_across_sources(self):
        a, b = self.image("a.png", self.scene), self.image("b.png", self.scene)
        kept, n = drop_exact_duplicates([Record("x", "train", a, []), Record("y", "val", b, [])])
        self.assertEqual((n, [r.split for r in kept]), (1, ["val"]))

    def test_near_duplicate_is_dropped_but_moved_vehicle_is_kept(self):
        moved = self.scene.copy()
        moved[100:140, 100:140] = 255 - moved[100:140, 100:140]
        held = Record("x", "test", self.image("t.png", self.scene), [])
        near = Record("y", "train", self.image("n.png", np.clip(self.scene.astype(int) + 2, 0, 255).astype(np.uint8)), [])
        flip = Record("y", "train", self.image("f.png", self.scene[:, ::-1]), [])
        other = Record("y", "train", self.image("m.png", moved), [])
        log = self.dir / "log.csv"
        self.assertEqual(drop_near_duplicates([held, near, flip, other], 5, log), [held, other])
        with open(log, newline="") as f:
            self.assertEqual([r["train_image"] for r in csv.DictReader(f)], ["n.png", "f.png"])

    def test_writer_keeps_colliding_names_apart_and_saves_human_labels(self):
        w = Writer(self.dir / "out")
        line = "0 0.5 0.5 0.1 0.1"
        w.add(Record("s", "test", self.image("a.png", self.scene), [line, line], [line]))
        w.add(Record("s", "test", self.image("a.webp", self.scene), []))
        test = self.dir / "out/test/s"
        self.assertEqual(sorted(p.name for p in (test / "images").iterdir()), ["s_a.png", "s_a_2.png"])
        self.assertEqual((test / "labels/s_a.txt").read_text().count("\n"), 1)
        self.assertEqual((test / "labels_human/s_a.txt").read_text(), line)

    def test_read_roboflow(self):
        (self.dir / "r").mkdir()
        (self.dir / "r/data.yaml").write_text("names: [car, person, kendaraan]\n")
        for split, label in {"train": "0 .5 .5 .1 .1\n1 .2 .2 .1 .1", "valid": "2 .5 .5 .1 .1"}.items():
            self.image(f"r/{split}/images/a.png", self.scene)
            (self.dir / f"r/{split}/labels").mkdir()
            (self.dir / f"r/{split}/labels/a.txt").write_text(label)
        got = read_roboflow(self.dir / "r", "s", {"kendaraan": "skipimage"})
        self.assertEqual([(r.split, len(r.lines)) for r in got], [("train", 1)])


if __name__ == "__main__":
    unittest.main()
