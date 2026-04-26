import os
import cv2
import numpy as np
import tensorflow as tf
try:
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    print("Warning: sklearn not found. Run 'pip install scikit-learn' for full metrics.")

# Import our modules
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.model.eye_classifier import EyeClassifier
from src.model.yawn_classifier import YawnClassifier

def evaluate_model(classifier, data_dir, class_names, name):
    print("\n" + "="*40)
    print(f"EVALUATING {name} MODEL")
    print("="*40)
    
    y_true = []
    y_pred = []
    
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} directory not found.")
        return None

    # We evaluate on the existing data
    for class_idx, class_name in enumerate(class_names):
        folder = os.path.join(data_dir, class_name)
        if not os.path.exists(folder):
            print(f"  Warning: Class folder {class_name} not found.")
            continue
            
        images = os.listdir(folder)
        # Limit processing for speed
        max_imgs = min(len(images), 300)
        print(f"  Processing {max_imgs} images for class: {class_name}")
        
        for i in range(max_imgs):
            img_name = images[i]
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            
            if img is None: continue
            
            try:
                if name == "EYE":
                    processed = classifier.preprocess_eye(img)
                else:
                    processed = classifier.preprocess_mouth(img)
                    
                prediction = classifier.model.predict(processed, verbose=0)
                pred_idx = np.argmax(prediction[0])
                
                y_true.append(class_idx)
                y_pred.append(pred_idx)
            except Exception as e:
                pass

    if not y_true:
        print(f"No data processed for {name}.")
        return None

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    accuracy = np.mean(y_true == y_pred) * 100
    
    print(f"\nRESULTS FOR {name}:")
    print(f"  Total Samples: {len(y_true)}")
    print(f"  Accuracy:      {accuracy:.2f}%")
    
    try:
        print("\nDETAILED ANALYSIS:")
        print(classification_report(y_true, y_pred, target_names=class_names))
    except:
        pass
        
    return accuracy

if __name__ == "__main__":
    print("Starting Model Evaluation Engine...")
    
    # Paths
    eye_model_path = "models/eye_cnn.h5"
    yawn_model_path = "models/yawn_cnn.h5"
    
    # Initialize Classifiers
    eye_clf = EyeClassifier(eye_model_path)
    yawn_clf = YawnClassifier(yawn_model_path)
    
    results = {}
    
    # Evaluate Eyes
    if eye_clf.is_loaded:
        results['eye'] = evaluate_model(eye_clf, "dataset", ["Closed_Eyes", "Open_Eyes"], "EYE")
    else:
        print("\nEye model not loaded.")
    
    # Evaluate Yawns
    if yawn_clf.is_loaded:
        results['yawn'] = evaluate_model(yawn_clf, "yawn_dataset", ["No_Yawn", "Yawn"], "YAWN")
    else:
        print("\nYawn model not loaded.")
        
    print("\n" + "="*40)
    print("FINAL ACCURACY SUMMARY")
    print("="*40)
    if not results:
        print("No models evaluated.")
    for k, v in results.items():
        if v is not None:
            print(f"[{k.upper()}] Real-world Accuracy: {v:.2f}%")
    print("="*40)
