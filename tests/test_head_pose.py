import unittest
from unittest.mock import patch

import numpy as np

from src.features.head_pose import HeadPoseEstimator


class HeadPoseEstimatorTests(unittest.TestCase):
    def setUp(self):
        self.landmarks = [(0, 0)] * 500
        self.landmarks[1] = (50, 50)
        self.landmarks[33] = (20, 40)
        self.landmarks[263] = (80, 40)

    def test_face_loss_resets_calibration_state(self):
        estimator = HeadPoseEstimator((480, 640))

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[10.0], [5.0], [0.0]])),
             ):
            pitch, yaw, roll, direction, debug = estimator.estimate_pose(self.landmarks)

        self.assertIsNotNone(estimator.baseline_angles)
        self.assertEqual(estimator.frames_calibrated, 1)
        self.assertEqual(direction, "Forward, Forward")
        self.assertIn("raw", debug)
        self.assertIn("baseline", debug)
        self.assertIn("corrected", debug)
        self.assertEqual(debug["calibration_frames"], 1)

        pitch, yaw, roll, direction, debug = estimator.estimate_pose(None)

        self.assertIsNone(estimator.smoothed_angles)
        self.assertIsNone(estimator.baseline_angles)
        self.assertEqual(estimator.frames_calibrated, 0)
        self.assertEqual(direction, "Unknown")
        self.assertFalse(debug["has_face"])

    def test_calibration_uses_average_of_warmup_frames(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0

        euler_sequence = [
            np.array([[0.0], [0.0], [0.0]]),
            np.array([[0.0], [0.0], [0.0]]),
            np.array([[30.0], [0.0], [0.0]]),
        ]

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 side_effect=[(None, None, None, None, None, None, angles) for angles in euler_sequence],
             ):
            for _ in euler_sequence:
                estimator.estimate_pose(self.landmarks)

        np.testing.assert_allclose(estimator.baseline_angles, np.array([10.0, 0.0, 0.0]), atol=0.2)

    def test_smoothing_handles_angle_wraparound_without_drifting(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 0.15
        estimator.smoothed_angles = np.array([179.0, 0.0, 0.0])
        estimator.baseline_angles = np.array([179.0, 0.0, 0.0])
        estimator.frames_calibrated = estimator.calibration_frames

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[-179.0], [0.0], [0.0]])),
             ):
            pitch, yaw, roll, direction, debug = estimator.estimate_pose(self.landmarks)

        self.assertLess(abs(pitch), 5.0)
        self.assertEqual(direction, "Forward, Forward")
        self.assertLess(abs(debug["corrected"][0]), 5.0)

    def test_calibration_uses_circular_mean_across_wraparound(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0

        euler_sequence = [
            np.array([[179.0], [0.0], [0.0]]),
            np.array([[-179.0], [0.0], [0.0]]),
        ]

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 side_effect=[(None, None, None, None, None, None, angles) for angles in euler_sequence],
             ):
            for _ in euler_sequence:
                estimator.estimate_pose(self.landmarks)

        self.assertGreater(abs(estimator.baseline_angles[0]), 170.0)

    def test_positive_pitch_maps_to_down_and_negative_pitch_maps_to_up(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0
        estimator.smoothed_angles = np.array([0.0, 0.0, 0.0])
        estimator.baseline_angles = np.array([0.0, 0.0, 0.0])
        estimator.frames_calibrated = estimator.calibration_frames

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[25.0], [0.0], [0.0]])),
             ):
            _, _, _, direction, _ = estimator.estimate_pose(self.landmarks)

        self.assertEqual(direction, "Down, Forward")

        estimator.smoothed_angles = np.array([0.0, 0.0, 0.0])
        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[-25.0], [0.0], [0.0]])),
             ):
            _, _, _, direction, _ = estimator.estimate_pose(self.landmarks)

        self.assertEqual(direction, "Up, Forward")

    def test_horizontal_landmark_score_can_trigger_left_when_yaw_is_small(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0
        estimator.smoothed_angles = np.array([0.0, 0.0, 0.0])
        estimator.baseline_angles = np.array([0.0, 0.0, 0.0])
        estimator.frames_calibrated = estimator.calibration_frames

        left_turn_landmarks = list(self.landmarks)
        left_turn_landmarks[1] = (68, 50)

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[0.0], [5.0], [0.0]])),
             ):
            _, _, _, direction, debug = estimator.estimate_pose(left_turn_landmarks)

        self.assertEqual(direction, "Forward, Left")
        self.assertGreater(debug["horizontal_score"], 0.12)

    def test_horizontal_landmark_score_can_trigger_right_when_yaw_is_small(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0
        estimator.smoothed_angles = np.array([0.0, 0.0, 0.0])
        estimator.baseline_angles = np.array([0.0, 0.0, 0.0])
        estimator.frames_calibrated = estimator.calibration_frames

        right_turn_landmarks = list(self.landmarks)
        right_turn_landmarks[1] = (32, 50)

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[0.0], [-5.0], [0.0]])),
             ):
            _, _, _, direction, debug = estimator.estimate_pose(right_turn_landmarks)

        self.assertEqual(direction, "Forward, Right")
        self.assertLess(debug["horizontal_score"], -0.12)

    def test_yaw_precedence_overrides_conflicting_horizontal_fallback(self):
        estimator = HeadPoseEstimator((480, 640))
        estimator.alpha = 1.0
        estimator.smoothed_angles = np.array([0.0, 0.0, 0.0])
        estimator.baseline_angles = np.array([0.0, 0.0, 0.0])
        estimator.frames_calibrated = estimator.calibration_frames

        conflicting_landmarks = list(self.landmarks)
        conflicting_landmarks[1] = (32, 50)  # Would suggest right via horizontal score

        with patch(
            "src.features.head_pose.cv2.solvePnP",
            return_value=(True, np.zeros((3, 1)), np.zeros((3, 1))),
        ), \
             patch("src.features.head_pose.cv2.Rodrigues", return_value=(np.eye(3), None)), \
             patch(
                 "src.features.head_pose.cv2.decomposeProjectionMatrix",
                 return_value=(None, None, None, None, None, None, np.array([[0.0], [18.0], [0.0]])),
             ):
            _, _, _, direction, debug = estimator.estimate_pose(conflicting_landmarks)

        self.assertEqual(direction, "Forward, Left")
        self.assertLess(debug["horizontal_score"], -0.12)


if __name__ == "__main__":
    unittest.main()
