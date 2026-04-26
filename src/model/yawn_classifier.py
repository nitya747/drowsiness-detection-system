import os
import cv2
import numpy as np
try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
    HAS_TF = True
except ImportError:
    HAS_TF = False

class YawnClassifier:
    def __init__(self, model_path="models/yawn_cnn.h5"):
        self.model_path = model_path
        self.input_shape = (64, 64, 3) # Using color and slightly larger size for mouth
        self.model = self._build_model()
        self.is_loaded = False
        
        if HAS_TF and os.path.exists(self.model_path):
            try:
                self.model.load_weights(self.model_path)
                self.is_loaded = True
                print("Yawn CNN Model loaded successfully.")
            except Exception as e:
                print(f"Error loading yawn model: {e}")
        else:
            print("Yawn CNN Model not found. Will rely on MAR fallback.")

    def _build_model(self):
        """Define the CNN architecture for yawning detection.
        Matches train_yawn.py exactly.
        """
        if not HAS_TF:
            return None
            
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            MaxPooling2D((2, 2)),
            
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            
            Flatten(),
            Dense(64, activation='relu'),
            Dropout(0.5),
            
            # 1 Output class: Probability of Yawning (>0.5 is Yawn)
            Dense(1, activation='sigmoid') 
        ])
        model.compile(optimizer='adam', 
                      loss='binary_crossentropy', 
                      metrics=['accuracy'])
        return model

    def preprocess_mouth(self, mouth_roi):
        """Preprocess mouth region for model prediction."""
        # Convert BGR to RGB (Training data was processed via mediapipe/opencv RGB)
        if len(mouth_roi.shape) == 3:
            mouth_roi = cv2.cvtColor(mouth_roi, cv2.COLOR_BGR2RGB)
            
        # Resize to 64x64
        mouth_roi = cv2.resize(mouth_roi, (64, 64))
        
        # Normalize
        mouth_roi = mouth_roi / 255.0
        
        # Reshape for model (1, 64, 64, 3)
        mouth_roi = np.expand_dims(mouth_roi, axis=0)
        return mouth_roi

    def predict(self, frame, landmarks, mouth_indices):
        """Predict if the person is yawning."""
        if not self.is_loaded or landmarks is None or not HAS_TF:
            return None # Fallback
            
        # Extract mouth ROI
        pts = np.array([landmarks[idx] for idx in mouth_indices])
        x, y, w, h = cv2.boundingRect(pts)
        
        # Add some padding (slightly more for yawn context)
        pad_w = int(w * 0.3)
        pad_h = int(h * 0.1)
        x = max(0, x - pad_w)
        y = max(0, y - pad_h)
        w = min(frame.shape[1] - x, w + 2*pad_w)
        h = min(frame.shape[0] - y, h + 2*pad_h)
        
        if w <= 0 or h <= 0:
            return None
            
        mouth_roi = frame[y:y+h, x:x+w]
        
        try:
            processed_mouth = self.preprocess_mouth(mouth_roi)
            # Use __call__ instead of predict for much faster single-inference performance
            prediction = self.model(processed_mouth, training=False).numpy()
            
            # Sigmoid output: single value [probability]
            confidence = float(prediction[0][0])
            class_idx = 1 if confidence > 0.5 else 0
            
            return class_idx, confidence
        except Exception as e:
            print(f"Yawn prediction error: {e}")
            return None, 0.0
