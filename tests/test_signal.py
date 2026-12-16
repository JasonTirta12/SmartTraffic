import unittest

import numpy as np

from traffic.signal import detect_light_state


class LightStateTests(unittest.TestCase):
    def _frame(self, bgr):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[10:30, 10:30] = bgr
        return frame

    def test_detects_colours(self):
        roi = (0.0, 0.0, 0.5, 0.5)
        self.assertEqual(detect_light_state(self._frame((0, 0, 255)), roi), "red")
        self.assertEqual(detect_light_state(self._frame((0, 255, 0)), roi), "green")
        self.assertEqual(detect_light_state(self._frame((0, 255, 255)), roi), "yellow")

    def test_dark_area_is_unknown(self):
        self.assertEqual(detect_light_state(np.zeros((100, 100, 3), np.uint8), (0, 0, 0.5, 0.5)), "unknown")
