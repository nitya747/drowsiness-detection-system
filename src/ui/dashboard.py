import cv2
import numpy as np

class Dashboard:
    def __init__(self, config):
        self.config = config
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.display_score = 0.0
        self.alpha = 0.8
        self.frame_count = 0
        
        # Colors
        self.colors = {
            'bg': (30, 30, 30),
            'text': (200, 200, 200),
            'AWAKE': (0, 255, 0),
            'WARNING': (0, 255, 255),
            'DROWSY': (0, 0, 255),
        }

    def _required_canvas_height(self, state_info):
        """Estimate HUD height and extend the output canvas when debug text would overflow."""
        metric_rows = 9  # EAR, MAR, eye conf, yawn conf, blink count, blink rate, FPS, horiz, vert
        debug_rows = 6 if state_info.get('head_pose_debug') else 0
        base_height = 355
        return base_height + (metric_rows + debug_rows) * 25 + 40

    def create_transparent_overlay(self, frame, x, y, w, h, color, alpha=0.6):
        """Creates a semi-transparent rectangle over the frame (Optimized)."""
        # Ensure coordinates are within frame
        H, W = frame.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x + w), min(H, y + h)
        
        # Only copy and process the ROI area for much better performance
        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2-x1, y2-y1), color, -1)
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)
        return frame
        
    def draw_progress_bar(self, frame, x, y, w, h, percentage, color):
        """Draws a horizontal progress bar."""
        # Background
        cv2.rectangle(frame, (x, y), (x + w, y + h), (50, 50, 50), -1)
        
        # Fill
        fill_width = int(w * (percentage / 100))
        if fill_width > 0:
            cv2.rectangle(frame, (x, y), (x + fill_width, y + h), color, -1)
            
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)

    def draw(self, frame, state_info):
        """Draw the detailed HUD overlay according to the specification."""
        self.frame_count += 1
        camera_h, camera_w = frame.shape[:2]
        required_h = self._required_canvas_height(state_info)
        panel_w = 360
        canvas_h = max(camera_h, required_h)
        canvas_w = camera_w + panel_w

        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=frame.dtype)
        canvas[:camera_h, panel_w:panel_w + camera_w] = frame
        frame = canvas

        H = frame.shape[0]
        W = frame.shape[1]
        video_x_offset = panel_w
        
        # Unpack state info
        status = state_info.get('status', 'AWAKE')
        raw_score = state_info.get('score', 0)
        face_detected = state_info.get('face_detected', False)
        recording = state_info.get('recording', False)
        is_eye_closed = state_info.get('is_eye_closed', False)
        head_pose = state_info.get('head_pose', 'N/A')
        horizontal_head_pose = state_info.get('horizontal_head_pose', 'N/A')
        vertical_head_pose = state_info.get('vertical_head_pose', 'N/A')
        head_pose_debug = state_info.get('head_pose_debug')
        fps = state_info.get('fps', 0.0)
        
        # Determine theme color
        theme_color = self.colors.get(status, self.colors['AWAKE'])
        if not face_detected:
            theme_color = (150, 150, 150)
            
        # Score Smoothing
        self.display_score = self.alpha * self.display_score + (1 - self.alpha) * raw_score
        
        # 1. Left Panel Background
        frame = self.create_transparent_overlay(frame, 0, 0, panel_w, H, self.colors['bg'], alpha=0.7)
        cv2.rectangle(frame, (panel_w, 0), (panel_w, H), (100, 100, 100), 2)
        
        # --- 4.1 System Title ---
        cv2.putText(frame, "DRIVER MONITORING", (10, 30), self.font, 0.6, self.colors['text'], 2)
        cv2.putText(frame, "SYSTEM", (10, 55), self.font, 0.6, self.colors['text'], 2)
        cv2.line(frame, (10, 70), (panel_w - 10, 70), (100, 100, 100), 1)
        
        # --- 4.2 Primary Status ---
        text_y = 110
        cv2.putText(frame, "CONDITION", (10, text_y), self.font, 0.5, self.colors['text'], 1)
        text_y += 35
        
        if not face_detected:
            cv2.putText(frame, "NO FACE", (10, text_y), self.font, 1.0, (150, 150, 150), 3)
        else:
            cv2.putText(frame, status, (10, text_y), self.font, 1.0, theme_color, 3)
            
        # --- 4.3 Fatigue Score ---
        text_y += 40
        cv2.putText(frame, "FATIGUE LEVEL", (10, text_y), self.font, 0.5, self.colors['text'], 1)
        cv2.putText(frame, f"{int(self.display_score)}", (panel_w - 50, text_y), self.font, 0.6, theme_color, 2)
        text_y += 10
        self.draw_progress_bar(frame, 10, text_y, panel_w - 20, 12, self.display_score, theme_color)
        
        # --- 4.4 Key Indicators ---
        text_y += 50
        cv2.putText(frame, "EYE STATUS :", (10, text_y), self.font, 0.5, self.colors['text'], 1)
        eye_text = "CLOSED" if is_eye_closed else "OPEN"
        eye_color = (0, 0, 255) if is_eye_closed else (0, 255, 0)
        cv2.putText(frame, eye_text, (130, text_y), self.font, 0.5, eye_color, 2)
        
        text_y += 30
        cv2.putText(frame, "HEAD DIR   :", (10, text_y), self.font, 0.5, self.colors['text'], 1)
        cv2.putText(frame, head_pose.upper(), (130, text_y), self.font, 0.5, theme_color, 2)
        
        # --- 4.5 Detailed Metrics ---
        text_y += 50
        cv2.line(frame, (10, text_y - 20), (panel_w - 10, text_y - 20), (100, 100, 100), 1)
        
        def render_metric(label, value):
            nonlocal text_y
            cv2.putText(frame, label, (10, text_y), self.font, 0.45, self.colors['text'], 1)
            cv2.putText(frame, str(value), (130, text_y), self.font, 0.45, (255, 255, 255), 1)
            text_y += 25
            
        render_metric("EAR INDEX :", f"{state_info.get('ear', 0):.2f}")
        render_metric("MAR INDEX :", f"{state_info.get('mar', 0):.2f}")
        render_metric("EYE CONF  :", state_info.get('eye_confidence', "n/a"))
        render_metric("YAWN CONF :", state_info.get('yawn_confidence', "n/a"))
        render_metric("BLINK CNT :", state_info.get('blinks', 0))
        render_metric("BLINK RATE:", f"{state_info.get('bpm', 0):.1f} bpm")
        render_metric("FPS       :", f"{fps:.1f}")
        render_metric("HORIZONTAL:", horizontal_head_pose)
        render_metric("VERTICAL  :", vertical_head_pose)

        if head_pose_debug:
            text_y += 10
            cv2.line(frame, (10, text_y - 10), (panel_w - 10, text_y - 10), (100, 100, 100), 1)

            def fmt_triplet(values):
                if not values:
                    return "n/a"
                return f"{values[0]:.1f},{values[1]:.1f},{values[2]:.1f}"

            def fmt_scalar(value):
                if value is None:
                    return "n/a"
                return f"{value:.2f}"

            render_metric("RAW P/Y/R :", fmt_triplet(head_pose_debug.get('raw')))
            render_metric("SMTH P/Y/R:", fmt_triplet(head_pose_debug.get('smoothed')))
            render_metric("BASE P/Y/R:", fmt_triplet(head_pose_debug.get('baseline')))
            render_metric("CORR P/Y/R:", fmt_triplet(head_pose_debug.get('corrected')))
            render_metric("HORIZ TURN:", fmt_scalar(head_pose_debug.get('horizontal_score')))
            render_metric(
                "CALIBRATE :",
                f"{head_pose_debug.get('calibration_frames', 0)}/{head_pose_debug.get('calibration_target', 0)}",
            )
        
        # --- 4.6 System Status Indicators ---
        text_y += 20
        cv2.line(frame, (10, text_y - 15), (panel_w - 10, text_y - 15), (100, 100, 100), 1)
        if face_detected:
            cv2.putText(frame, "STATUS: FACE DETECTED", (10, text_y), self.font, 0.45, (0, 255, 0), 1)
        else:
            cv2.putText(frame, "STATUS: NO FACE DETECTED", (10, text_y), self.font, 0.45, (0, 0, 255), 1)
            
        # Optional Recording Indicator
        if recording:
            # Blink REC
            if self.frame_count % 20 < 10:
                cv2.circle(frame, (video_x_offset + 30, 30), 8, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (video_x_offset + 45, 36), self.font, 0.6, (0, 0, 255), 2)
                
        # Optional Alert Flashing Overlay Center Screen
        if status == "DROWSY" and face_detected:
            if self.frame_count % 15 < 10:
                alert_text1 = "DROWSINESS DETECTED"
                alert_text2 = "PLEASE WAKE UP"
                
                # Available width in the camera panel
                available_w = W - panel_w - 20
                
                # Compute optimal font scale for text1
                font_scale = 1.0
                thickness = 2
                t_size1 = cv2.getTextSize(alert_text1, self.font, font_scale, thickness)[0]
                if t_size1[0] > available_w:
                    font_scale = available_w / float(t_size1[0]) * font_scale
                    t_size1 = cv2.getTextSize(alert_text1, self.font, font_scale, thickness)[0]
                    
                t_size2 = cv2.getTextSize(alert_text2, self.font, font_scale, thickness)[0]
                
                center_x = video_x_offset + camera_w // 2
                
                # Draw text with 1px black outline for better contrast
                x1 = center_x - t_size1[0]//2
                y1 = camera_h//2 - 20
                x2 = center_x - t_size2[0]//2
                y2 = camera_h//2 + 30
                
                # Outline (Shadow)
                cv2.putText(frame, alert_text1, (x1+1, y1+1), self.font, font_scale, (0, 0, 0), thickness+1)
                cv2.putText(frame, alert_text2, (x2+1, y2+1), self.font, font_scale, (0, 0, 0), thickness+1)
                
                # Main text
                cv2.putText(frame, alert_text1, (x1, y1), self.font, font_scale, (0, 0, 255), thickness)
                cv2.putText(frame, alert_text2, (x2, y2), self.font, font_scale, (0, 0, 255), thickness)

        head_line = state_info.get('head_line')
        if head_line:
            start_x, start_y = head_line["start"]
            end_x, end_y = head_line["end"]
            start_x += video_x_offset
            end_x += video_x_offset
            color = head_line.get("color", (255, 0, 255))
            cv2.line(frame, (start_x, start_y), (end_x, end_y), color, 2)
            cv2.circle(frame, (end_x, end_y), 4, color, -1)
                
        return frame
