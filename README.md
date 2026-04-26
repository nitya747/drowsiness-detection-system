# Driver Drowsiness Detection System

## 1. Project Overview
This project is an advanced, real-time Computer Vision and Machine Learning system engineered to monitor driver fatigue and distraction. By analyzing live webcam feeds, the system maps 478 facial landmarks to evaluate key physiological markers of drowsiness—such as blink duration, eye closure (micro-sleeps), yawning, and prolonged off-road head poses. 

The system is built on a highly modular **Vertical Slice Architecture**, allowing independent modules (Detection, Feature Extraction, Classification, Decision Engine, UI, and Alerting) to interact seamlessly in a multi-threaded pipeline.

---

## 2. Core Models & Technologies

### A. Google MediaPipe Face Landmarker (Tasks API)
- **Role:** Handles both face tracking and spatial keypoint generation.
- **Implementation:** Uses a highly optimized TensorFlow Lite model (`face_landmarker.task`) executed via the CPU XNNPACK delegate.
- **Why it was used:** Rather than utilizing outdated Haarcascade models, MediaPipe generates highly precise, real-time 3D topographical meshes (478 coordinates) of the face, performing flawlessly even in low light or skewed angles.

### B. Deep Learning CNN Eye Classifier (Hybrid Component)
- **Role:** Deep Neural Network designed to classify cropped eye regions into "Open" or "Closed".
- **Architecture:** A standard Sequential Convolutional Neural Network (CNN) built in TensorFlow/Keras (`src/model/eye_classifier.py`). It consists of multiple `Conv2D` feature extraction layers, `MaxPooling2D` for downsampling, followed by dense layers and a softmax output layer.
- **Current Training Status:** The architecture and logic are fully built, but a finalized `eye_cnn.h5` weights file was not physically compiled (requires a dataset like the MRL Eye Dataset). Therefore, the system automatically runs in a highly accurate **"Geometric Fallback Mode"** leveraging pure Euclidean distances (EAR) tracking to establish closure, which bypasses the need for the CNN.

### C. Mathematical Geometric Modeling (Feature Calculators)
Instead of relying entirely on heavy Neural Networks computing every pixel, the system uses fast mathematical heuristics on the MediaPipe Landmarks (`src/features/calculator.py`):
1. **Eye Aspect Ratio (EAR):** Computes the ratio of the vertical distance between eyelids to horizontal distance. An EAR dropping below `0.20` signifies closed eyes.
2. **Mouth Aspect Ratio (MAR):** Computes lip separation. A MAR spanning above `0.80` triggers a yawn detection.

### D. OpenCV SolvePnP (Head Pose Estimation)
- **Role:** Computes where the driver is looking (Forward, Left, Right, Down, Up).
- **Implementation:** Projects 6 core 2D landmarks against an algorithmic 3D skull matrix mathematically using `cv2.solvePnP()`. 
- **Optimizations Added:** Because non-calibrated webcams create severe angle offsets, the model includes a **Dynamic Auto-Calibration Baseline**. It captures the user's natural resting state in the first 20 frames, uses circular-angle calibration to avoid `-180/180` wraparound drift, resets calibration cleanly after face loss, and applies an Exponential Moving Average (EMA) filter to stabilize the Yaw/Pitch/Roll vectors.

---

## 3. Decision Engine & Scoring Dynamics
Located in `src/decision/engine.py`, the system calculates a master `Fatigue Level` (0-100%).
The engine is not a dummy counter; it prevents artificial buildup/false positives through **Rapid Recovery Decay**:
- **Eye Closure (>300ms)** rapidly increases fatigue scoring. If the user opens their eyes immediately, the severity rapidly drops (cools down by -5 frames per tick).
- **Yawning** acts as a baseline amplifier.
- **Distraction** (>20 degrees offset for an extended time) contributes to minor warnings.
The combined score pushes the condition state cleanly from `AWAKE` -> `WARNING` -> `DROWSY`.

---

## 4. Sub-Systems
- **Dynamic Adaptive UI (`src/ui/dashboard.py`):** An optimized OpenCV Alpha-blended High-Tech HUD. It mathematically dynamically scales font-sizes based on camera width to prevent bounding issues, executing clean alpha overlays to highlight system metrics in Neon Green/Orange/Red.
- **Dual-Phase Alerting (`src/alert/alerter.py`):** Runs on a Daemon thread asynchronously to prevent video lag. Plays short rhythmic warnings for minor tracking losses, and continuous heavy 1000Hz beeps for active Drowsiness.
- **Event Recording (`src/ui/recorder.py`):** Captures 10-second XVid `.avi` video clips natively to the disk whenever a serious drowsy event initiates for forensic logging.

---

## 5. Potential Future Upgrades
For a developer looking to expand the project:
1. **CNN Training:** Download the *MRL Eye Dataset*, train the `EyeClassifier`, and export it as `models/eye_cnn.h5` to activate the true robust Hybrid Logic in the pipeline.
2. **Infrared Tracking:** Adapt the camera capturing mechanism for Night Vision/Infrared cameras for nighttime trucking environments.

---

## 6. Head Pose Debugging

The HUD can display internal head-pose values to help debug tracking and classification issues. This is controlled from `config.py`:

- `HEAD_POSE_DEBUG = True` enables the on-screen debug block and periodic terminal logging.
- `HEAD_POSE_DEBUG_LOG_INTERVAL = 20` controls how often compact `HEAD_POSE ...` logs are printed.

When enabled, the dashboard shows:

- `RAW P/Y/R`: direct Euler values from the pose decomposition
- `SMTH P/Y/R`: smoothed pose values after EMA stabilization
- `BASE P/Y/R`: the current forward-facing calibration baseline
- `CORR P/Y/R`: corrected values used for direction classification
- `CALIBRATE`: warm-up progress for the baseline

This makes it easier to tell whether a head-pose issue comes from landmark tracking, smoothing, calibration, or the final `Forward`/`Up`/`Down`/`Left`/`Right` thresholds.
