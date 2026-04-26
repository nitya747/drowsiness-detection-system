import cv2
import numpy as np

class HeadPoseEstimator:
    def __init__(self, frame_size):
        """Initialize parameters for SolvePnP based on frame size."""
        self.frame_height, self.frame_width = frame_size
        
        # Camera internals
        focal_length = self.frame_width
        center = (self.frame_width / 2, self.frame_height / 2)
        self.camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype="double"
        )
        self.dist_coeffs = np.zeros((4, 1))  # Assume no lens distortion
        
        # 3D model points
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ])
        
        # Corresponding MediaPipe landmark indices
        self.landmark_indices = [1, 152, 226, 446, 61, 291]

        # Initialize EMA smoothing arrays
        self.smoothed_angles = None
        self.baseline_angles = None
        self.alpha = 0.15 # Strong smoothing
        self.calibration_frames = 20
        self.calibration_sin_sum = np.zeros(3, dtype="double")
        self.calibration_cos_sum = np.zeros(3, dtype="double")
        self.frames_calibrated = 0

    @staticmethod
    def _normalize_angles(angles):
        """Map Euler angles into [-180, 180) for stable comparisons."""
        angles = np.asarray(angles, dtype="double")
        return (angles + 180.0) % 360.0 - 180.0

    def _blend_angles(self, previous_angles, current_angles):
        """EMA blend using the shortest path on the angle circle."""
        previous_angles = self._normalize_angles(previous_angles)
        current_angles = self._normalize_angles(current_angles)
        delta = self._normalize_angles(current_angles - previous_angles)
        return self._normalize_angles(previous_angles + self.alpha * delta)

    def _update_baseline(self, angles):
        """Maintain a circular mean so wraparound does not corrupt calibration."""
        radians = np.deg2rad(self._normalize_angles(angles))
        self.calibration_sin_sum += np.sin(radians)
        self.calibration_cos_sum += np.cos(radians)
        mean_radians = np.arctan2(self.calibration_sin_sum, self.calibration_cos_sum)
        self.baseline_angles = self._normalize_angles(np.rad2deg(mean_radians))

    def _reset_tracking_state(self):
        """Drop smoothing and baseline so reacquired faces recalibrate cleanly."""
        self.smoothed_angles = None
        self.baseline_angles = None
        self.calibration_sin_sum = np.zeros(3, dtype="double")
        self.calibration_cos_sum = np.zeros(3, dtype="double")
        self.frames_calibrated = 0

    @staticmethod
    def _horizontal_turn_score(landmarks):
        """Estimate left/right turn from anatomical landmark distances.

        Positive values indicate looking left, negative values indicate looking right.
        """
        nose_tip = np.asarray(landmarks[1], dtype="double")
        left_outer_eye = np.asarray(landmarks[263], dtype="double")
        right_outer_eye = np.asarray(landmarks[33], dtype="double")

        left_distance = np.linalg.norm(nose_tip - left_outer_eye)
        right_distance = np.linalg.norm(nose_tip - right_outer_eye)
        eye_span = np.linalg.norm(left_outer_eye - right_outer_eye)

        if eye_span == 0:
            return 0.0

        return float((right_distance - left_distance) / eye_span)

    def _make_debug_payload(
        self,
        raw_angles=None,
        corrected_angles=None,
        has_face=True,
        horizontal_score=None,
        horizontal_direction="Forward",
        vertical_direction="Forward",
    ):
        """Return live pose internals to help debug tracking and classification issues."""
        def to_list(values):
            if values is None:
                return None
            normalized = self._normalize_angles(values)
            return [float(v) for v in normalized]

        return {
            "has_face": has_face,
            "raw": to_list(raw_angles),
            "smoothed": to_list(self.smoothed_angles),
            "baseline": to_list(self.baseline_angles),
            "corrected": to_list(corrected_angles),
            "calibration_frames": int(self.frames_calibrated),
            "calibration_target": int(self.calibration_frames),
            "horizontal_score": None if horizontal_score is None else float(horizontal_score),
            "horizontal_direction": horizontal_direction,
            "vertical_direction": vertical_direction,
        }

    def estimate_pose(self, landmarks):
        """Estimate head pose using SolvePnP and baseline calibration.
        
        Returns:
            pitch, yaw, roll (in degrees)
            head_direction (string)
        """
        if landmarks is None:
            self._reset_tracking_state()
            return 0, 0, 0, "Unknown", self._make_debug_payload(has_face=False)

        # Extract 2D points
        image_points = np.array([landmarks[idx] for idx in self.landmark_indices], dtype="double")
        
        # SolvePnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, image_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return 0, 0, 0, "Unknown", self._make_debug_payload(has_face=True)
            
        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        
        # Convert rotation matrix to Euler angles
        proj_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
        
        raw_pitch, raw_yaw, raw_roll = euler_angles.flatten()
        current_angles = self._normalize_angles(np.array([raw_pitch, raw_yaw, raw_roll]))

        # Apply Exponential Smoothing to eliminate jitter
        if self.smoothed_angles is None:
            self.smoothed_angles = current_angles
        else:
            self.smoothed_angles = self._blend_angles(self.smoothed_angles, current_angles)
            
        # Calibration: average the warm-up window instead of pinning to the last sample.
        if self.frames_calibrated < self.calibration_frames:
            self.frames_calibrated += 1
            self._update_baseline(self.smoothed_angles)
            
        # Apply baseline correction so 'Forward' is mathematically (0,0,0)
        corrected_angles = self._normalize_angles(self.smoothed_angles - self.baseline_angles)
        pitch, yaw, roll = corrected_angles
        horizontal_score = self._horizontal_turn_score(landmarks)

        # Determine horizontal and vertical direction independently.
        yaw_threshold = 15
        pitch_threshold = 20
        horizontal_threshold = 0.12

        horizontal_direction = "Forward"
        vertical_direction = "Forward"

        if yaw < -yaw_threshold:
            horizontal_direction = "Right"  # Flipped mapping logic for standard webcam mirroring
        elif yaw > yaw_threshold:
            horizontal_direction = "Left"
        elif horizontal_score < -horizontal_threshold:
            horizontal_direction = "Right"
        elif horizontal_score > horizontal_threshold:
            horizontal_direction = "Left"

        if pitch < -pitch_threshold:
            vertical_direction = "Up"
        elif pitch > pitch_threshold:
            vertical_direction = "Down"

        direction = f"{vertical_direction}, {horizontal_direction}"
            
        return (
            float(pitch),
            float(yaw),
            float(roll),
            direction,
            self._make_debug_payload(
                raw_angles=current_angles,
                corrected_angles=corrected_angles,
                has_face=True,
                horizontal_score=horizontal_score,
                horizontal_direction=horizontal_direction,
                vertical_direction=vertical_direction,
            ),
        )
