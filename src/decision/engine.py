import time

class DecisionEngine:
    def __init__(self, config):
        self.config = config
        
        self.score = 0
        self.max_score = 100
        
        # State tracking
        self.eye_closed_frames = 0
        self.yawn_frames = 0
        self.distracted_frames = 0
        
        self.blinks = 0
        self.blink_times = [] # Track timestamps of blinks for rate calculation
        self.is_blinking = False
        self.start_time = time.time()  # Track start time for warm-up period

    def update(self, ear, mar, cnn_eye, cnn_yawn, head_direction):
        """Update system state and calculate drowsiness score."""
        
        # Unpack Eye CNN data if it's a tuple
        cnn_eye_closed = False
        cnn_confidence = 0.0
        if isinstance(cnn_eye, tuple):
            cnn_eye_idx, cnn_confidence = cnn_eye
            if cnn_eye_idx == 0: # 0 is Closed
                cnn_eye_closed = True
        elif cnn_eye is not None:
            if cnn_eye == 0:
                cnn_eye_closed = True
        
        # Hybrid Eye Detection (Consensus Logic)
        # Improved Logic: Requires consensus or high-confidence signal
        is_eye_closed = False
        
        # Scenario A: Signals agree (High Confidence Consensus)
        if ear < self.config.EAR_THRESHOLD and cnn_eye_closed:
            is_eye_closed = True
            
        # Scenario B: EAR is very low (Safety net for noise)
        elif ear < (self.config.EAR_THRESHOLD - 0.05):
            is_eye_closed = True
            
        # Scenario C: CNN is extremely confident (Robustness to head tilt)
        elif cnn_eye_closed and cnn_confidence > 0.85:
            is_eye_closed = True

        # Track eye closure and blinks
        if is_eye_closed:
            self.eye_closed_frames += 1
            if not self.is_blinking:
                self.is_blinking = True
                self.blinks += 1
                self.blink_times.append(time.time())
        else:
            # Recover more slowly when eyes are opened (decay by 2 frames instead of 5)
            # This makes the fatigue score 'persistent'
            self.eye_closed_frames = max(0, self.eye_closed_frames - 2)  
            self.is_blinking = False
            
        # Maintain sliding window for blink rate (last 30 seconds)
        now = time.time()
        self.blink_times = [t for t in self.blink_times if now - t < 30]
        blink_rate_30s = len(self.blink_times)
        # Convert to estimated bpm (blinks per minute)
        estimated_bpm = blink_rate_30s * 2 
            
        # Track yawning (Hybrid Logic)
        is_yawning = False
        
        cnn_yawn_active = False
        if isinstance(cnn_yawn, tuple):
            cnn_yawn_idx, cnn_yawn_conf = cnn_yawn
            # 1 is Yawning, 0 is No_Yawn
            if cnn_yawn_idx == 1 and cnn_yawn_conf > 0.6:
                cnn_yawn_active = True
        elif cnn_yawn is not None:
            if cnn_yawn == 1:
                cnn_yawn_active = True

        if cnn_yawn_active or mar > self.config.MAR_THRESHOLD:
            is_yawning = True

        if is_yawning:
            self.yawn_frames += 1
        else:
            # Recover yawning slowly (decay by 2 frames)
            self.yawn_frames = max(0, self.yawn_frames - 2)
            
        # Track head pose
        if head_direction in ["Left", "Right", "Down", "Up"]:
            self.distracted_frames += 1
        else:
            # Recover distraction rapidly (decay by 3 frames)
            self.distracted_frames = max(0, self.distracted_frames - 3)

        # Calculate Instantaneous Penalty (Current Frame)
        instant_penalty = 0
        
        # 1. Prolonged Eye Closure (Very high instant penalty)
        if self.eye_closed_frames > 5:
            instant_penalty += (self.eye_closed_frames - 5) * self.config.WEIGHT_EYE_CLOSURE * 5
            
        # 2. Yawning (High instant penalty)
        if self.yawn_frames > 5:
            instant_penalty += (self.yawn_frames - 5) * self.config.WEIGHT_YAWNING * 8
            
        # 3. Distraction
        if self.distracted_frames > 15:
            instant_penalty += (self.distracted_frames - 15) * self.config.WEIGHT_HEAD_POSE * 5
            
        # 4. Blink Rate (Staring) - This is a slow penalty
        stare_penalty = 0
        # Only apply after a 15-second warm-up period to avoid initial cold-start penalty
        if (time.time() - self.start_time) > 15: 
            if len(self.blink_times) < 4:
                 stare_penalty = (6 - len(self.blink_times)) * 4
             
        # Update persistent Score (The "Memory" part)
        if instant_penalty > self.score:
            self.score = instant_penalty
        else:
            # Faster decay (0.5 units per frame)
            # If blinking normally (BPM > 10), recover even faster (1.0 units per frame)
            recovery_rate = 1.0 if self.get_bpm() > 10 else 0.5
            self.score = max(stare_penalty, self.score - recovery_rate)
            
        # Cap score
        self.score = min(self.max_score, max(0, self.score))
        
        return self.score
        
    def get_bpm(self):
        """Return the estimated blinks per minute."""
        now = time.time()
        # Ensure we only count blinks from the last 30 seconds
        recent_blinks = [t for t in self.blink_times if now - t < 30]
        return len(recent_blinks) * 2

    def get_status(self):
        """Return semantic status based on score."""
        if self.score >= self.config.DROWSINESS_THRESHOLD:
            return "DROWSY"
        elif self.score >= 30:
            return "WARNING"
        else:
            return "AWAKE"
