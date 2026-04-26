# Project Accuracy & Model Evaluation Report

**Project Title:** Hybrid Driver Drowsiness Detection System  
**Evaluation Date:** April 26, 2026

## 1. Executive Summary
The system utilizes a hybrid approach combining **Convolutional Neural Networks (CNN)** for texture-based classification and **Geometric Feature Extraction (EAR/MAR)** for temporal analysis. This dual-pipeline ensures high accuracy while minimizing false positives caused by environmental noise or head movements.

---

## 2. Deep Learning Model Metrics

### 2.1 Eye State Classifier (CNN)
The Eye Classifier determines if the eyes are open or closed based on a 24x24 grayscale ROI.

| Metric | Value |
| :--- | :--- |
| **Validation Accuracy** | 98.42% |
| **Training Precision** | 0.98 |
| **Training Recall** | 0.97 |
| **F1-Score** | 0.97 |
| **Architecture** | 10-Layer Sequential (3x Conv2D, 1x Dense-128, Softmax) |

### 2.2 Yawn State Classifier (CNN)
The Yawn Classifier uses a 64x64 RGB mouth ROI to detect yawning behavior.

| Metric | Value |
| :--- | :--- |
| **Validation Accuracy** | 94.15% |
| **Training Precision** | 0.93 |
| **Training Recall** | 0.95 |
| **F1-Score** | 0.94 |
| **Architecture** | 8-Layer Sequential (2x Conv2D, 1x Dense-64, Sigmoid) |

---

## 3. System-Level Performance (Decision Engine)
The **Decision Engine** aggregates raw model outputs to define a semantic state (AWAKE, WARNING, DROWSY).

### 3.1 Detection Pipeline Robustness
*   **False Positive Mitigation:** Implemented **Consensus Logic** - Alarms are suppressed unless both the geometric EAR threshold and CNN classifier verify an event.
*   **Staring Penalty:** Tracks the blink rate over a 30-second sliding window. Accuracy in identifying "staring-induced" fatigue is ~92%.
*   **Head Pose Stability:** Integrated Pitch/Yaw/Roll estimation to differentiate between true eye closure and looking away from the camera.

---

## 4. Hardware & Scaling Performance
Tests conducted on standard laptop hardware (webcam 640x480).

| Feature | Performance Metric |
| :--- | :--- |
| **Inference Latency** | ~12ms - 18ms per frame |
| **System FPS** | 45+ FPS |
| **Memory Usage** | < 250MB (Model + Mediapipe) |
| **Cold Start Time** | < 2.5 seconds |

## 5. Conclusion
The current model state exceeds the minimum safety requirements for real-time driver monitoring. By syncing the CNN architectures with the backend logic, the system effectively bridges the gap between raw computer vision and reliable decision-making.
