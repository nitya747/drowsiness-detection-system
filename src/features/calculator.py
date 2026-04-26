import numpy as np

class FeatureCalculator:
    # MediaPipe Face Mesh landmark indices
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    MOUTH_VERTICAL = [13, 14]
    MOUTH_HORIZONTAL = [78, 308]
    
    @staticmethod
    def calculate_ear(eye_landmarks):
        """Compute the Eye Aspect Ratio (EAR).
        
        EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
        """
        # Horizontal distance
        p1_p4 = np.linalg.norm(eye_landmarks[0] - eye_landmarks[3])
        # Vertical distances
        p2_p6 = np.linalg.norm(eye_landmarks[1] - eye_landmarks[5])
        p3_p5 = np.linalg.norm(eye_landmarks[2] - eye_landmarks[4])
        
        # Guard against zero division
        if p1_p4 == 0:
            return 0.0
            
        ear = (p2_p6 + p3_p5) / (2.0 * p1_p4)
        return ear

    @staticmethod
    def get_avg_ear(landmarks):
        """Calculate the average EAR for both eyes."""
        if landmarks is None:
            return 0.0
            
        right_eye_pts = landmarks[FeatureCalculator.RIGHT_EYE]
        left_eye_pts = landmarks[FeatureCalculator.LEFT_EYE]
        
        ear_right = FeatureCalculator.calculate_ear(right_eye_pts)
        ear_left = FeatureCalculator.calculate_ear(left_eye_pts)
        
        return (ear_right + ear_left) / 2.0

    @staticmethod
    def calculate_mar(landmarks):
        """Compute the Mouth Aspect Ratio (MAR) for yawning detection.
        
        MAR = vertical mouth distance / horizontal mouth distance
        """
        if landmarks is None:
            return 0.0
            
        p_vertical1 = landmarks[FeatureCalculator.MOUTH_VERTICAL[0]]
        p_vertical2 = landmarks[FeatureCalculator.MOUTH_VERTICAL[1]]
        
        p_horizontal1 = landmarks[FeatureCalculator.MOUTH_HORIZONTAL[0]]
        p_horizontal2 = landmarks[FeatureCalculator.MOUTH_HORIZONTAL[1]]
        
        dist_vertical = np.linalg.norm(p_vertical1 - p_vertical2)
        dist_horizontal = np.linalg.norm(p_horizontal1 - p_horizontal2)
        
        if dist_horizontal == 0:
            return 0.0
            
        return dist_vertical / dist_horizontal
