# Configuration settings for Driver Drowsiness Detection System

# Thresholds
EAR_THRESHOLD = 0.20
MAR_THRESHOLD = 0.55
DROWSINESS_THRESHOLD = 60
FRAME_WINDOW = 20

# Video settings
WEBCAM_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Debugging
HEAD_POSE_DEBUG = True
HEAD_POSE_DEBUG_LOG_INTERVAL = 20

# Paths
EYE_MODEL_PATH = "models/eye_cnn.h5"
YAWN_MODEL_PATH = "models/yawn_cnn.h5"
ALARM_SOUND_PATH = "data/alarm.wav"

# Score weights are used by the DecisionEngine
WEIGHT_EYE_CLOSURE = 0.5
WEIGHT_BLINK_RATE = 0.2
WEIGHT_YAWNING = 0.2
WEIGHT_HEAD_POSE = 0.1
