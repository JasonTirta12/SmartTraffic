from collections import deque
import unittest

from traffic.analytics import crossed_line, is_wrong_way


class AnalyticsTests(unittest.TestCase):
    def test_crossed_line_detects_crossing_within_segment(self):
        self.assertTrue(crossed_line((5, 2), (5, 8), (0, 5), (10, 5)))

    def test_crossed_line_rejects_path_outside_segment(self):
        self.assertFalse(crossed_line((15, 2), (15, 8), (0, 5), (10, 5)))

    def test_crossed_line_rejects_motion_on_one_side(self):
        self.assertFalse(crossed_line((2, 2), (8, 2), (0, 5), (10, 5)))

    def test_wrong_way_requires_sustained_opposing_motion(self):
        self.assertFalse(is_wrong_way(deque([(0, 0), (1, 0), (2, 0)]), (1, 0)))
        self.assertTrue(is_wrong_way(deque([(12, 0), (8, 0), (4, 0), (0, 0)]), (1, 0)))
        self.assertFalse(is_wrong_way(deque([(0, 0), (4, 0), (8, 0), (12, 0)]), (1, 0)))
