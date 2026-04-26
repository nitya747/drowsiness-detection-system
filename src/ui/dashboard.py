import cv2
import numpy as np

class Dashboard:
    def __init__(self, config):
        self.config = config
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.display_score = 0.0
        self.alpha = 0.8
        self.frame_count = 0
        
        # Colors (BGR)
        self.colors = {
            'bg': (25, 25, 25),
            'text': (240, 240, 240),
            'label': (160, 160, 160),
            'AWAKE': (80, 200, 80),    # Soft Green
            'WARNING': (50, 215, 255),  # Soft Yellow
            'DROWSY': (80, 80, 255),    # Soft Red
        }

    def _required_canvas_height(self, state_info):
        return 480  # Match standard camera height

    def draw_progress_bar(self, frame, x, y, w, h, percentage, color):
        """Draws a horizontal progress bar."""
        try:
            val = float(percentage)
            if np.isnan(val): val = 0.0
        except:
            val = 0.0
            
        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 40), -1)
        # Fill
        fill_width = int(w * (max(0, min(100, val)) / 100))
        if fill_width > 0:
            cv2.rectangle(frame, (x, y), (x + fill_width, y + h), color, -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (60, 60, 60), 1)

    def draw(self, frame, state_info):
        """Draw the professional 3-panel Dashboard."""
        self.frame_count += 1
        camera_h, camera_w = frame.shape[:2]
        
        left_w = 240
        right_w = 160
        canvas_h = max(480, camera_h)
        canvas_w = left_w + camera_w + right_w

        # 1. Background
        canvas = np.full((canvas_h, canvas_w, 3), self.colors['bg'], dtype=frame.dtype)
        
        # 2. Placement
        video_y_offset = (canvas_h - camera_h) // 2
        canvas[video_y_offset:video_y_offset + camera_h, left_w:left_w + camera_w] = frame
        frame = canvas

        # Subpack State
        status = state_info.get('status', 'AWAKE')
        raw_score = state_info.get('score', 0)
        face_detected = state_info.get('face_detected', False)
        recording = state_info.get('recording', False)
        is_eye_closed = state_info.get('is_eye_closed', False)
        head_pose = state_info.get('head_pose', 'N/A')
        
        y_conf = state_info.get('yawn_confidence', "0.0")
        e_conf = state_info.get('eye_confidence', "0.0")
        
        # Color Logic
        theme_color = self.colors.get(status, self.colors['AWAKE'])
        if not face_detected: theme_color = (100, 100, 100)
            
        self.display_score = self.alpha * self.display_score + (1 - self.alpha) * raw_score
        
        # --- LEFT PANEL: Primary Info ---
        # Vertical Separator
        cv2.line(frame, (left_w, 0), (left_w, canvas_h), (40, 40, 40), 1)
        
        tx, ty = 20, 50
        cv2.putText(frame, "DRIVER INFO", (tx, ty), self.font, 0.45, self.colors['label'], 1)
        
        ty += 60
        cv2.putText(frame, "Condition", (tx, ty), self.font, 0.4, self.colors['label'], 1)
        ty += 30
        status_map = {"AWAKE": "Awake", "WARNING": "Warning", "DROWSY": "Drowsy"}
        cv2.putText(frame, status_map.get(status, "Awake"), (tx, ty), self.font, 0.7, theme_color, 2)
        
        ty += 60
        cv2.putText(frame, "Fatigue Level", (tx, ty), self.font, 0.4, self.colors['label'], 1)
        
        f_label, f_col = "Low", self.colors['AWAKE']
        if self.display_score > 60: f_label, f_col = "High", self.colors['DROWSY']
        elif self.display_score > 30: f_label, f_col = "Medium", self.colors['WARNING']
        cv2.putText(frame, f_label, (left_w - 60, ty), self.font, 0.4, f_col, 1)
        
        ty += 20
        self.draw_progress_bar(frame, tx, ty, left_w - 40, 10, self.display_score, f_col)
        
        ty += 70
        cv2.putText(frame, "Eye Status", (tx, ty), self.font, 0.4, self.colors['label'], 1)
        eye_text = "Closed" if is_eye_closed else "Open"
        cv2.putText(frame, eye_text, (tx + 110, ty), self.font, 0.45, (f_col if is_eye_closed else self.colors['AWAKE']), 2)
        
        ty += 40
        cv2.putText(frame, "Head Dir", (tx, ty), self.font, 0.4, self.colors['label'], 1)
        cv2.putText(frame, head_pose.capitalize(), (tx + 110, ty), self.font, 0.4, theme_color, 1)

        # --- RIGHT PANEL: Supporting Intelligence ---
        cv2.line(frame, (left_w + camera_w, 0), (left_w + camera_w, canvas_h), (40, 40, 40), 1)
        
        rx, ry = left_w + camera_w + 15, 50
        cv2.putText(frame, "METRICS", (rx, ry), self.font, 0.45, self.colors['label'], 1)
        
        def render_conf_bar(label, val_str, y_pos):
            try: v = float(val_str)
            except: v = 0.0
            cv2.putText(frame, label, (rx, y_pos), self.font, 0.35, self.colors['label'], 1)
            cv2.putText(frame, f"{v:.2f}", (rx + right_w - 55, y_pos), self.font, 0.35, self.colors['text'], 1)
            self.draw_progress_bar(frame, rx, y_pos + 12, right_w - 30, 6, v * 100, (200, 200, 200))

        ry += 60
        render_conf_bar("Yawn Conf", y_conf, ry)
        ry += 60
        render_conf_bar("Blink Conf", e_conf, ry)
        
        ry += 80
        cv2.putText(frame, "Blink Rate", (rx, ry), self.font, 0.35, self.colors['label'], 1)
        cv2.putText(frame, f"{state_info.get('bpm', 0):.1f} bpm", (rx, ry + 25), self.font, 0.45, self.colors['text'], 1)

        # --- OVERLAYS ---
        if recording:
            rec_x, rec_y = left_w + camera_w - 50, video_y_offset + 30
            if self.frame_count % 20 < 10:
                cv2.circle(frame, (rec_x, rec_y), 5, (80, 80, 255), -1)
                cv2.putText(frame, "REC", (rec_x + 12, rec_y + 5), self.font, 0.4, (80, 80, 255), 1)

        if status == "DROWSY" and face_detected:
            if self.frame_count % 15 < 10:
                overlay_text = "DROWSINESS DETECTED"
                t_size = cv2.getTextSize(overlay_text, self.font, 0.8, 2)[0]
                tx = left_w + (camera_w - t_size[0]) // 2
                ty = video_y_offset + camera_h // 2
                cv2.putText(frame, overlay_text, (tx+1, ty+1), self.font, 0.8, (0,0,0), 2)
                cv2.putText(frame, overlay_text, (tx, ty), self.font, 0.8, (80, 80, 255), 2)

        head_line = state_info.get('head_line')
        if head_line:
            start_x, start_y = head_line["start"]
            end_x, end_y = head_line["end"]
            start_x += left_w
            start_y += video_y_offset
            end_x += left_w
            end_y += video_y_offset
            cv2.line(frame, (start_x, start_y), (end_x, end_y), theme_color, 2)
                
        return frame
