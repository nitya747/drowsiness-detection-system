import cv2
import os
import time
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- CONFIGURATION ---
# Eye Dataset
EYE_DATASET_DIR = "dataset"
EYE_CLASSES = ["Closed_Eyes", "Open_Eyes"]

# Yawn Dataset
YAWN_DATASET_DIR = "yawn_dataset"
YAWN_CLASSES = ["No_Yawn", "Yawn"]

# Landmark Indices (MediaPipe)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [13, 14, 78, 308] # Vertical + Horizontal

def ensure_dirs():
    for d in [EYE_DATASET_DIR, YAWN_DATASET_DIR]:
        if not os.path.exists(d):
            os.makedirs(d)
        
    for c in EYE_CLASSES:
        path = os.path.join(EYE_DATASET_DIR, c)
        if not os.path.exists(path):
            os.makedirs(path)
            
    for c in YAWN_CLASSES:
        path = os.path.join(YAWN_DATASET_DIR, c)
        if not os.path.exists(path):
            os.makedirs(path)

class DataCollector:
    def __init__(self):
        self.model_path = os.path.join("models", "face_landmarker.task")
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)
        ensure_dirs()

    def get_landmarks(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self.detector.detect(mp_image)
        if not results.face_landmarks:
            return None
        face_landmarks = results.face_landmarks[0]
        h, w, _ = frame.shape
        return np.array([(int(pt.x * w), int(pt.y * h)) for pt in face_landmarks])

    def save_roi(self, frame, landmarks, indices, target_dir, size=(24, 24)):
        pts = np.array([landmarks[idx] for idx in indices])
        x, y, w, h = cv2.boundingRect(pts)
        
        # Padding
        pad = int(w * 0.2)
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(frame.shape[1] - x, w + 2*pad)
        h = min(frame.shape[0] - y, h + 2*pad)
        
        if w <= 0 or h <= 0: return False
        
        roi = frame[y:y+h, x:x+w]
        # Convert to Grayscale if EYE mode (matches EyeClassifier)
        if size[0] == 24:
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            
        roi = cv2.resize(roi, size)
        
        filename = f"img_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(os.path.join(target_dir, filename), roi)
        return True

def main():
    collector = DataCollector()
    cap = cv2.VideoCapture(0)
    
    mode = "EYE" 
    current_class = 0
    collecting = False
    
    print("\n--- DATA COLLECTION TOOL ---")
    print("Commands:")
    print("  'e' - Mode: EYE (Target mapping: 0=Closed, 1=Open)")
    print("  'y' - Mode: YAWN (Target mapping: 0=No_Yawn, 1=Yawn)")
    print("  '0' - Set target to class index 0")
    print("  '1' - Set target to class index 1")
    print("  's' - Start/Stop collecting (Auto-save frames every 100ms)")
    print("  'q' - Quit\n")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        landmarks = collector.get_landmarks(frame)
        
        class_name = EYE_CLASSES[current_class] if mode == "EYE" else YAWN_CLASSES[current_class]
        status_text = f"Mode: {mode} | Class: {class_name} ({current_class}) | Collecting: {collecting}"
        
        color = (0, 255, 0) if collecting else (0, 255, 255)
        cv2.putText(display, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)
        
        if landmarks is not None:
            if mode == "EYE":
                for idx in LEFT_EYE + RIGHT_EYE:
                    cv2.circle(display, landmarks[idx], 2, (255, 255, 0), -1)
            else:
                for idx in MOUTH:
                    cv2.circle(display, landmarks[idx], 2, (0, 255, 255), -1)
                    
            if collecting:
                if mode == "EYE":
                    dir_path = os.path.join(EYE_DATASET_DIR, EYE_CLASSES[current_class])
                    collector.save_roi(frame, landmarks, LEFT_EYE, dir_path, (24, 24))
                    collector.save_roi(frame, landmarks, RIGHT_EYE, dir_path, (24, 24))
                else:
                    dir_path = os.path.join(YAWN_DATASET_DIR, YAWN_CLASSES[current_class])
                    collector.save_roi(frame, landmarks, MOUTH, dir_path, (64, 64))
                time.sleep(0.1) 
        else:
            cv2.putText(display, "NO FACE DETECTED", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Data Collector", display)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('e'): mode = "EYE"
        elif key == ord('y'): mode = "YAWN"
        elif key == ord('0'): current_class = 0
        elif key == ord('1'): current_class = 1
        elif key == ord('s'): collecting = not collecting
        
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
