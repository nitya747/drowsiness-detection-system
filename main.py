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
    
    # Variables for FPS calculation and optimization
    prev_time = time.time()
    frame_count = 0
    
    # Store predictions for frame skipping
    last_cnn_eye = (1, 1.0)  # Open
    last_cnn_yawn = (0, 0.0) # Not yawning
    
    print("System running. Press 'q' to quit.")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            frame = cv2.flip(frame, 1)  # Mirror frame
            display_frame = frame.copy()
            
            # FPS calculation
            current_time = time.time()
            fps = 1.0 / (current_time - prev_time + 1e-6)
            prev_time = current_time
            
            # Slice 2: Landmark Detection (implicitly does face detection too)
            landmarks = landmark_detector.get_landmarks(frame)
            
            # State info dictionary for dashboard
            state_info = {
                'fps': fps,
                'ear': 0.0,
                'mar': 0.0,
                'eye_confidence': "n/a",
                'yawn_confidence': "n/a",
                'head_pose': "Unknown, Unknown",
                'horizontal_head_pose': "Unknown",
                'vertical_head_pose': "Unknown",
                'head_pose_debug': None,
                'head_line': None,
                'score': decision_engine.score,
                'status': decision_engine.get_status(),
                'blinks': decision_engine.blinks,
                'face_detected': landmarks is not None,
                'recording': recorder.recording,
                'is_eye_closed': False
            }
            
            if landmarks is not None:
                # Slice 3 & 6: Feature Extraction (Run every frame - extremely cheap)
                ear = FeatureCalculator.get_avg_ear(landmarks)
                mar = FeatureCalculator.calculate_mar(landmarks)
                
                # Slice 4: CNN Classification (RUN EVERY 3RD FRAME TO SAVE CPU)
                # Geometric Ear/Mar provide fallback in between
                if frame_count % 3 == 0:
                    last_cnn_eye = eye_classifier.predict(frame, landmarks, FeatureCalculator.LEFT_EYE)
                    last_cnn_yawn = yawn_classifier.predict(frame, landmarks, FeatureCalculator.MOUTH_VERTICAL + FeatureCalculator.MOUTH_HORIZONTAL)
                
                # Slice 7: Head Pose
                pitch, yaw, roll, direction, head_pose_debug = head_pose_est.estimate_pose(landmarks)
                
                # Slice 8: Decision Engine
                score = decision_engine.update(ear, mar, last_cnn_eye, last_cnn_yawn, direction)
                status = decision_engine.get_status()
                
                # Update state using hybrid logic (matches DecisionEngine)
                cnn_eye_closed = (last_cnn_eye[0] == 0 and last_cnn_eye[1] > 0.6) if isinstance(last_cnn_eye, tuple) else False
                is_eye_closed = cnn_eye_closed or (ear < config.EAR_THRESHOLD)
                eye_confidence = (
                    f"{last_cnn_eye[1]:.2f}" if isinstance(last_cnn_eye, tuple) and last_cnn_eye[0] is not None else "n/a"
                )
                mar_confidence = min(1.0, mar / max(config.MAR_THRESHOLD, 1e-6))
                if isinstance(last_cnn_yawn, tuple) and last_cnn_yawn[0] is not None:
                    yawn_confidence_value = max(float(last_cnn_yawn[1]), mar_confidence)
                else:
                    yawn_confidence_value = mar_confidence if mar > 0 else None
                yawn_confidence = f"{yawn_confidence_value:.2f}" if yawn_confidence_value is not None else "n/a"
                
                state_info['ear'] = ear
                state_info['mar'] = mar
                state_info['eye_confidence'] = eye_confidence
                state_info['yawn_confidence'] = yawn_confidence
                state_info['head_pose'] = direction
                state_info['horizontal_head_pose'] = head_pose_debug.get('horizontal_direction', "Forward")
                state_info['vertical_head_pose'] = head_pose_debug.get('vertical_direction', "Forward")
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
                
                bbox_color = dashboard.colors['AWAKE']
                if status == "WARNING": bbox_color = dashboard.colors['WARNING']
                elif status == "DROWSY": bbox_color = dashboard.colors['DROWSY']
                cv2.rectangle(display_frame, (x_min, y_min), (x_max, y_max), bbox_color, 1)
                
                # 2. Draw Landmark Visualization (Eyes Only)
                eye_color = dashboard.colors['DROWSY'] if is_eye_closed else dashboard.colors['AWAKE']
                display_frame = landmark_detector.draw_landmarks(display_frame, landmarks, 
                                                                 indices=FeatureCalculator.LEFT_EYE + FeatureCalculator.RIGHT_EYE,
                                                                 color=eye_color)
                                                                 
                # 3. Draw Head Pose Line (from nose tip)
                nose_tip = landmarks[1]
                line_len = 50
                # direction offset mapping
                dx, dy = 0, 0
                horizontal_direction = head_pose_debug.get('horizontal_direction', "Forward")
                vertical_direction = head_pose_debug.get('vertical_direction', "Forward")

                if horizontal_direction == "Left": dx = -line_len
                elif horizontal_direction == "Right": dx = line_len
                if vertical_direction == "Down": dy = line_len
                elif vertical_direction == "Up": dy = -line_len

                if horizontal_direction != "Forward" or vertical_direction != "Forward":
                    state_info['head_line'] = {
                        'start': (int(nose_tip[0]), int(nose_tip[1])),
                        'end': (int(nose_tip[0] + dx), int(nose_tip[1] + dy)),
                        'color': bbox_color,
                    }
                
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
