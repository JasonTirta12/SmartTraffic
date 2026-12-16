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


class CongestionAndRedLightTests(unittest.TestCase):
    def test_congestion_levels(self):
        from traffic.analytics import classify_congestion

        self.assertEqual(classify_congestion(8, 0.002, 0.1), "macet")
        self.assertEqual(classify_congestion(5, 0.007, 0.1), "padat")
        self.assertEqual(classify_congestion(2, 0.03, 0.05), "lancar")
        self.assertEqual(classify_congestion(1, None, 0.0), "lancar")

    def test_track_speed_needs_enough_points(self):
        from traffic.analytics import track_speed

        self.assertIsNone(track_speed([(0, 0), (1, 0)], 100))
        self.assertAlmostEqual(track_speed([(0, 0), (10, 0), (20, 0)], 100), 0.1)

    def test_red_light_crossing_must_follow_legal_direction(self):
        from traffic.analytics import crossed_in_direction

        start, end = (0.0, 50.0), (100.0, 50.0)
        down = (0.0, 1.0)
        self.assertTrue(crossed_in_direction((50, 40), (50, 60), start, end, down))
        self.assertFalse(crossed_in_direction((50, 60), (50, 40), start, end, down))
