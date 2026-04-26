import cv2
import time
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import os

class LandmarkDetector:
    def __init__(self, max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """Initialize MediaPipe Face Landmarker using Tasks API."""
        model_path = os.path.join("models", "face_landmarker.task")
        
        # Attempt to create options for FaceLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=max_num_faces,
            min_face_detection_confidence=min_detection_confidence,
            min_face_presence_confidence=min_tracking_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            running_mode=vision.RunningMode.VIDEO # Optimized for sequential frames
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        self.start_time = os.times().elapsed # Use for timestamping

    def get_landmarks(self, frame):
        """Extract all 478 facial landmarks (Optimized for Video).
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            landmarks: NumPy array with (x, y) coordinates, or None if no face found.
        """
        # Convert BGR to RGB and then to MediaPipe Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Calculate timestamp in ms for VIDEO mode
        timestamp_ms = int(time.time() * 1000)
        
        # Detect landmarks using video-optimized method
        results = self.detector.detect_for_video(mp_image, timestamp_ms)
        
        if not results.face_landmarks:
            return None
            
        # Get the first face detected
        face_landmarks = results.face_landmarks[0]
        
        h, w, _ = frame.shape
        landmarks = np.array([(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks])
        
        return landmarks
        
    def draw_landmarks(self, frame, landmarks, indices=None, color=(0, 255, 0)):
        """Draw specified landmarks on the frame."""
        if landmarks is None:
            return frame
            
        if indices is None:
            indices = range(len(landmarks))
            
        for idx in indices:
            x, y = landmarks[idx]
            cv2.circle(frame, (x, y), 1, color, -1)
            
        return frame
