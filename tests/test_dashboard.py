import unittest

import numpy as np

from src.ui.dashboard import Dashboard


class DummyConfig:
    HEAD_POSE_DEBUG = True


class DashboardTests(unittest.TestCase):
    def test_dashboard_places_panel_beside_video_feed(self):
        dashboard = Dashboard(DummyConfig())
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        state_info = {
            "status": "AWAKE",
            "score": 0,
            "face_detected": True,
            "recording": False,
            "is_eye_closed": False,
            "head_pose": "Forward",
            "fps": 30.0,
            "ear": 0.25,
            "mar": 0.10,
            "blinks": 3,
            "bpm": 12.0,
            "eye_confidence": 0.91,
            "yawn_confidence": 0.13,
            "head_pose_debug": {
                "raw": [1.0, 2.0, 3.0],
                "smoothed": [1.0, 2.0, 3.0],
                "baseline": [0.5, 1.0, 1.5],
                "corrected": [0.5, 1.0, 1.5],
                "calibration_frames": 20,
                "calibration_target": 20,
            },
        }

        rendered = dashboard.draw(frame, state_info)

        self.assertEqual(rendered.shape[1], frame.shape[1] + 360)
        self.assertGreaterEqual(rendered.shape[0], frame.shape[0])


if __name__ == "__main__":
    unittest.main()
