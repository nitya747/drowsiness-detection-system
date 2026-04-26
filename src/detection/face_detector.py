import cv2

class FaceDetector:
    def __init__(self, cascade_path=cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'):
        """Initialize the face detector using OpenCV Haar Cascade."""
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        
    def detect(self, frame):
        """Detect faces in a frame.
        
        Args:
            frame: BGR image from OpenCV
            
        Returns:
            faces: Array of bounding boxes (x, y, w, h)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return faces
    
    def draw_faces(self, frame, faces):
        """Draw bounding boxes around detected faces."""
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        return frame
