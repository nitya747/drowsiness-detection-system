import cv2
import time
import os
import sys

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import config

# Import modules from vertical slices
from src.detection.face_detector import FaceDetector
from src.landmarks.landmark_detector import LandmarkDetector
from src.features.calculator import FeatureCalculator
from src.features.head_pose import HeadPoseEstimator
from src.model.eye_classifier import EyeClassifier
from src.model.yawn_classifier import YawnClassifier
from src.decision.engine import DecisionEngine
from src.alert.alerter import AlertSystem
from src.ui.dashboard import Dashboard
from src.ui.recorder import EventRecorder

def main():
    print("Initializing Driver Drowsiness Detection System...")
    
    # Initialize hardware
    cap = cv2.VideoCapture(config.WEBCAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    
    if not cap.isOpened():
        print(f"Error: Could not open webcam at index {config.WEBCAM_INDEX}")
        return

    # Initialize modules
    face_detector = FaceDetector()
    landmark_detector = LandmarkDetector()
    head_pose_est = HeadPoseEstimator((config.FRAME_HEIGHT, config.FRAME_WIDTH))
    eye_classifier = EyeClassifier(config.EYE_MODEL_PATH)
    yawn_classifier = YawnClassifier(config.YAWN_MODEL_PATH)
    decision_engine = DecisionEngine(config)
    alerter = AlertSystem(config)
    dashboard = Dashboard(config)
    recorder = EventRecorder()
    
    # Variables for FPS calculation
    prev_time = time.time()
    
    print("System running. Press 'q' to quit.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.flip(frame, 1)  # Mirror frame
            display_frame = frame.copy()
            
            # FPS calculation
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time + 1e-6)
            prev_time = current_time
            
            # Slice 1: Face Detection (optional if MediaPipe handles it, 
            # but we use it here if needed. Since MediaPipe is robust, we'll just run landmarks)
            # To fulfill Slice 1 explicitly:
            # faces = face_detector.detect(frame)
            # display_frame = face_detector.draw_faces(display_frame, faces)
            
            # Slice 2: Landmark Detection (implicitly does face detection too)
            landmarks = landmark_detector.get_landmarks(frame)
            
            # State info dictionary for dashboard
            state_info = {
                'fps': fps,
                'ear': 0.0,
                'mar': 0.0,
                'head_pose': "Unknown",
                'head_pose_debug': None,
                'score': decision_engine.score,
                'status': decision_engine.get_status(),
                'blinks': decision_engine.blinks,
                'face_detected': landmarks is not None,
                'recording': recorder.recording,
                'is_eye_closed': False
            }
            
            if landmarks is not None:
                # Slice 3 & 6: Feature Extraction
                ear = FeatureCalculator.get_avg_ear(landmarks)
                mar = FeatureCalculator.calculate_mar(landmarks)
                
                # Slice 4: CNN Classification
                cnn_pred = eye_classifier.predict(frame, landmarks, FeatureCalculator.LEFT_EYE)
                cnn_yawn = yawn_classifier.predict(frame, landmarks, FeatureCalculator.MOUTH_VERTICAL + FeatureCalculator.MOUTH_HORIZONTAL)
                
                # Slice 7: Head Pose
                pitch, yaw, roll, direction, head_pose_debug = head_pose_est.estimate_pose(landmarks)
                
                # Slice 8: Decision Engine
                score = decision_engine.update(ear, mar, cnn_pred, cnn_yawn, direction)
                status = decision_engine.get_status()
                
                # Update state using hybrid logic (matches DecisionEngine)
                cnn_eye_closed = (cnn_pred[0] == 0 and cnn_pred[1] > 0.6) if isinstance(cnn_pred, tuple) else False
                is_eye_closed = cnn_eye_closed or (ear < config.EAR_THRESHOLD)
                
                state_info['ear'] = ear
                state_info['mar'] = mar
                state_info['head_pose'] = direction
                state_info['head_pose_debug'] = head_pose_debug
                state_info['score'] = score
                state_info['status'] = status
                state_info['blinks'] = decision_engine.blinks
                state_info['bpm'] = decision_engine.get_bpm()
                state_info['is_eye_closed'] = is_eye_closed

                if config.HEAD_POSE_DEBUG and fps > 0 and dashboard.frame_count % config.HEAD_POSE_DEBUG_LOG_INTERVAL == 0:
                    raw_vals = head_pose_debug.get('raw') or [0.0, 0.0, 0.0]
                    corrected_vals = head_pose_debug.get('corrected') or [0.0, 0.0, 0.0]
                    baseline_vals = head_pose_debug.get('baseline') or [0.0, 0.0, 0.0]
                    print(
                        "HEAD_POSE",
                        f"dir={direction}",
                        f"raw=({raw_vals[0]:.1f},{raw_vals[1]:.1f},{raw_vals[2]:.1f})",
                        f"corrected=({corrected_vals[0]:.1f},{corrected_vals[1]:.1f},{corrected_vals[2]:.1f})",
                        f"baseline=({baseline_vals[0]:.1f},{baseline_vals[1]:.1f},{baseline_vals[2]:.1f})",
                        f"cal={head_pose_debug.get('calibration_frames', 0)}/{head_pose_debug.get('calibration_target', 0)}",
                    )
                
                # Draw indicators
                # 1. Face Bounding Box
                x_pts = [p[0] for p in landmarks]
                y_pts = [p[1] for p in landmarks]
                x_min, x_max = min(x_pts), max(x_pts)
                y_min, y_max = min(y_pts), max(y_pts)
                
                bbox_color = (0, 255, 0)
                if status == "WARNING": bbox_color = (0, 255, 255)
                elif status == "DROWSY": bbox_color = (0, 0, 255)
                cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), bbox_color, 2)
                
                # 2. Draw Landmark Visualization (Eyes)
                eye_color = (0, 0, 255) if is_eye_closed else (0, 255, 0)
                display_frame = landmark_detector.draw_landmarks(display_frame, landmarks, 
                                                                 indices=FeatureCalculator.LEFT_EYE + FeatureCalculator.RIGHT_EYE,
                                                                 color=eye_color)
                                                                 
                # 3. Draw Head Pose Line (from nose tip)
                nose_tip = landmarks[1]
                line_len = 50
                # direction offset mapping
                dx, dy = 0, 0
                if direction == "Left": dx = -line_len
                elif direction == "Right": dx = line_len
                elif direction == "Down": dy = -line_len
                elif direction == "Up": dy = line_len
                if direction != "Forward" and direction != "Unknown":
                    cv2.line(display_frame, nose_tip, (nose_tip[0] + dx, nose_tip[1] + dy), (255, 0, 255), 2)
                
                # Slice 9 & 11: Alert & Record
                if status == "DROWSY":
                    alerter.trigger_alarm("DROWSY")
                    recorder.start_recording((config.FRAME_WIDTH, config.FRAME_HEIGHT))
                elif status == "WARNING":
                    alerter.trigger_alarm("WARNING")
                elif status == "AWAKE":
                    alerter.stop_alarm()
                    
            else:
                # If no face, gradually reduce penalties or handle gracefully
                alerter.stop_alarm()
                state_info['head_pose_debug'] = head_pose_est._make_debug_payload(has_face=False)
                
            # Recording
            if recorder.recording:
                recorder.write_frame(display_frame)
                
            # Slice 10: Dashboard display
            display_frame = dashboard.draw(display_frame, state_info)
            
            cv2.imshow("Driver Drowsiness Detection", display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        # Cleanup
        alerter.stop_alarm()
        recorder.stop_recording()
        cap.release()
        cv2.destroyAllWindows()
        print("System shut down cleanly.")

if __name__ == "__main__":
    main()
