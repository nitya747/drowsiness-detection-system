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

class EyeClassifier:
    def __init__(self, model_path="models/eye_cnn.h5"):
        self.model_path = model_path
        self.input_shape = (24, 24, 1)
        self.model = self._build_model()
        self.is_loaded = False
        
        if HAS_TF and os.path.exists(self.model_path):
            try:
                self.model.load_weights(self.model_path)
                self.is_loaded = True
                print("CNN Model loaded successfully.")
            except Exception as e:
                print(f"Error loading model: {e}")
        else:
            print("CNN Model not found. Will rely on EAR fallback.")

    def _build_model(self):
        """Define the CNN architecture."""
        if not HAS_TF:
            return None
            
        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=self.input_shape),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Conv2D(128, (3, 3), activation='relu'),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(2, activation='softmax') # 0: Closed, 1: Open
        ])
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        return model

    def preprocess_eye(self, eye_roi):
        """Preprocess eye region for model prediction."""
        # Convert to grayscale if not already
        if len(eye_roi.shape) == 3:
            eye_roi = cv2.cvtColor(eye_roi, cv2.COLOR_BGR2GRAY)
            
        # Resize to 24x24
        eye_roi = cv2.resize(eye_roi, (24, 24))
        
        # Normalize
        eye_roi = eye_roi / 255.0
        
        # Reshape to match model input (1, 24, 24, 1)
        eye_roi = eye_roi.reshape(1, 24, 24, 1)
        return eye_roi

    def predict(self, frame, landmarks, eye_indices):
        """Predict if the eye is open or closed."""
        if not self.is_loaded or landmarks is None or not HAS_TF:
            return None # Fallback
            
        # Extract eye ROI
        pts = np.array([landmarks[idx] for idx in eye_indices])
        x, y, w, h = cv2.boundingRect(pts)
        
        # Add some padding
        pad = int(w * 0.2)
        x = max(0, x - pad)
        y = max(0, y - pad)
        w = min(frame.shape[1] - x, w + 2*pad)
        h = min(frame.shape[0] - y, h + 2*pad)
        
        if w <= 0 or h <= 0:
            return None
            
        eye_roi = frame[y:y+h, x:x+w]
        
        try:
            processed_eye = self.preprocess_eye(eye_roi)
            # Use __call__ instead of predict for much faster single-inference performance
            prediction = self.model(processed_eye, training=False).numpy()
            class_idx = np.argmax(prediction[0])
            confidence = float(prediction[0][class_idx])
            # return 1 for open, 0 for closed and confidence
            return class_idx, confidence
        except:
            return None, 0.0
