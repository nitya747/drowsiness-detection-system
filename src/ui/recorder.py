import cv2
import os
import time

class EventRecorder:
    def __init__(self, output_dir="data/processed"):
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            
        self.recording = False
        self.writer = None
        self.last_event_time = 0
        self.cooldown = 10  # Seconds between starting new recordings
        
    def start_recording(self, frame_size):
        """Start a new video recording event."""
        if self.recording or time.time() - self.last_event_time < self.cooldown:
            return
            
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        filename = os.path.join(self.output_dir, f"event_{timestamp}.avi")
        
        # Use XVID codec
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        self.writer = cv2.VideoWriter(filename, fourcc, 15.0, frame_size)
        
        self.recording = True
        self.frames_recorded = 0
        self.max_frames = 150  # 10 seconds at 15 FPS
        print(f"[REPORTER] Started recording event to {filename}")

    def write_frame(self, frame):
        """Write a frame to the current recording."""
        if self.recording and self.writer is not None:
            self.writer.write(frame)
            self.frames_recorded += 1
            
            # Stop if we hit the limit
            if self.frames_recorded >= self.max_frames:
                self.stop_recording()
                
    def stop_recording(self):
        """Stop the current recording."""
        if self.recording and self.writer is not None:
            self.writer.release()
            self.writer = None
            self.recording = False
            self.last_event_time = time.time()
            print("[REPORTER] Stopped event recording.")
