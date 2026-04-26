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
        self.frames_calibrated = 0

    def estimate_pose(self, landmarks):
        """Estimate head pose using SolvePnP and baseline calibration.
        
        Returns:
            pitch, yaw, roll (in degrees)
            head_direction (string)
        """
        if landmarks is None:
            self.smoothed_angles = None # Reset when face is lost
            return 0, 0, 0, "Unknown"

        # Extract 2D points
        image_points = np.array([landmarks[idx] for idx in self.landmark_indices], dtype="double")
        
        # SolvePnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, image_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if not success:
            return 0, 0, 0, "Unknown"
            
        # Convert rotation vector to rotation matrix
        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        
        # Convert rotation matrix to Euler angles
        proj_matrix = np.hstack((rotation_matrix, translation_vector))
        _, _, _, _, _, _, euler_angles = cv2.decomposeProjectionMatrix(proj_matrix)
        
        raw_pitch, raw_yaw, raw_roll = euler_angles.flatten()
        current_angles = np.array([raw_pitch, raw_yaw, raw_roll])

        # Apply Exponential Smoothing to eliminate jitter
        if self.smoothed_angles is None:
            self.smoothed_angles = current_angles
        else:
            self.smoothed_angles = self.alpha * current_angles + (1 - self.alpha) * self.smoothed_angles
            
        # Calibration: Assume the driver looks roughly forward during the first 20 frames
        if self.frames_calibrated < 20:
            self.baseline_angles = self.smoothed_angles.copy()
            self.frames_calibrated += 1
            
        # Apply baseline correction so 'Forward' is mathematically (0,0,0)
        corrected_angles = self.smoothed_angles - self.baseline_angles
        pitch, yaw, roll = corrected_angles

        # Determine direction based on smoothed and corrected yaw and pitch
        direction = "Forward"
        
        yaw_threshold = 20
        pitch_threshold = 20
        
        if yaw < -yaw_threshold:
            direction = "Right"  # Flipped mapping logic for standard webcam mirroring
        elif yaw > yaw_threshold:
            direction = "Left"
        elif pitch < -pitch_threshold:
            direction = "Down"
        elif pitch > pitch_threshold:
            direction = "Up"
            
        return float(pitch), float(yaw), float(roll), direction
