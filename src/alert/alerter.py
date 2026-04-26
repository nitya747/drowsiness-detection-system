import threading
import time

try:
    import winsound
    HAS_WINSOUND = True
except ImportError:
    HAS_WINSOUND = False

class AlertSystem:
    def __init__(self, config):
        self.config = config
        self.is_alarming = False
        self.alarm_thread = None
        self.current_level = None

    def trigger_alarm(self, level="DROWSY"):
        """Trigger an asynchronous audio alarm based on severity level."""
        # If we are already alarming at the same level, do nothing
        if self.is_alarming and self.current_level == level:
            return
            
        # If the level changed, stop the current alarm first
        self.stop_alarm()
        
        self.is_alarming = True
        self.current_level = level
        self.alarm_thread = threading.Thread(target=self._play_alarm)
        self.alarm_thread.daemon = True
        self.alarm_thread.start()

    def _play_alarm(self):
        """Play sound until alarm is stopped."""
        print(f"[ALERT] {self.current_level} Detected!")
        
        # Check if custom WAV file exists
        import os
        use_wav = os.path.exists(self.config.ALARM_SOUND_PATH)
        
        while self.is_alarming:
            if HAS_WINSOUND:
                if use_wav and self.current_level == "DROWSY":
                    # Play the WAV file (SND_FILENAME = 0x00020000, SND_ASYNC = 0x0001)
                    # We play it synchronously in this thread because the thread itself is async
                    winsound.PlaySound(self.config.ALARM_SOUND_PATH, winsound.SND_FILENAME)
                else:
                    if self.current_level == "DROWSY":
                        # Severe continuous high-pitch beep
                        winsound.Beep(1000, 500) 
                        time.sleep(0.1)
                    elif self.current_level == "WARNING":
                        # Short double-beep warning
                        winsound.Beep(600, 150)
                        time.sleep(0.1)
                        if not self.is_alarming: break
                        winsound.Beep(600, 150)
                        time.sleep(1.0)
            else:
                print("\a", end="\r") # Terminal bell
                time.sleep(0.5 if self.current_level == "DROWSY" else 1.5)

    def stop_alarm(self):
        """Stop the audio alarm."""
        self.is_alarming = False
        self.current_level = None
        if self.alarm_thread is not None:
            self.alarm_thread.join(timeout=1.0)
            self.alarm_thread = None
