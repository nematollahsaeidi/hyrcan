"""
Facial Expression Recognition using CNN model
This module handles facial expression recognition using a pre-trained model
"""
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
import os

class ExpressionRecognizer:
    def __init__(self):
        # Define emotion labels
        self.emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
        
        # Try to load a pre-trained model or create a simple one
        self.model = self._load_or_create_model()
    
    def _load_or_create_model(self):
        """Load pre-trained model or create a basic one if not available"""
        try:
            # Check if we have a pre-trained model
            model_path = "emotion_model.h5"
            if os.path.exists(model_path):
                return load_model(model_path)
            else:
                # Create a basic model (this would need to be trained)
                # For now, we'll return None and use a fallback method
                return None
        except:
            return None
    
    def detect_expression(self, face_image):
        """
        Detect facial expression from a face image
        Args:
            face_image: Image containing a face
        Returns:
            emotion: Detected emotion string
        """
        if self.model is not None:
            # Preprocess the face image
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            face_resized = cv2.resize(gray, (48, 48))
            face = face_resized / 255.0
            face = img_to_array(face)
            face = np.expand_dims(face, axis=0)
            
            # Predict emotion
            emotion_prediction = self.model.predict(face)
            emotion_index = np.argmax(emotion_prediction)
            return self.emotion_labels[emotion_index]
        else:
            # Fallback: simple method based on facial features
            return self._simple_expression_detection(face_image)
    
    def _simple_expression_detection(self, face_image):
        """
        Simple expression detection based on facial landmarks
        This is a simplified approach when no trained model is available
        """
        # Convert to grayscale
        gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        
        # Use OpenCV's Haar cascades to detect facial features
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')
        
        # Detect eyes and smile to estimate expression
        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)
        smile = smile_cascade.detectMultiScale(gray, 1.8, 20)
        
        # Simple heuristic to determine emotion
        if len(smile) > 0:
            return 'Happy'
        elif len(eyes) >= 2:
            return 'Neutral'
        else:
            return 'Neutral'  # Default

# Alternative implementation using MediaPipe for more accurate facial landmark detection
class MediaPipeExpressionRecognizer:
    def __init__(self):
        import mediapipe as mp
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    
    def detect_expression(self, face_image):
        """
        Detect facial expression using MediaPipe landmarks
        """
        rgb_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_image)
        
        if results.multi_face_landmarks:
            # Extract facial landmarks to determine expression
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Simple heuristic based on eye and mouth positions
            # This is a basic approach - a full implementation would use more sophisticated analysis
            return self._analyze_landmarks(landmarks, face_image)
        else:
            return 'Neutral'
    
    def _analyze_landmarks(self, landmarks, image):
        """
        Analyze facial landmarks to determine expression
        """
        h, w, _ = image.shape
        
        # Get key landmarks
        # Eyes (landmarks 33 and 133 for left eye, 362 and 263 for right eye)
        left_eye_top = landmarks[386]
        left_eye_bottom = landmarks[374]
        right_eye_top = landmarks[159]
        right_eye_bottom = landmarks[145]
        
        # Mouth landmarks (13 and 14 are inner mouth points)
        mouth_top = landmarks[0]
        mouth_bottom = landmarks[17]
        
        # Calculate distances to determine expression
        left_eye_height = abs(left_eye_top.y - left_eye_bottom.y) * h
        right_eye_height = abs(right_eye_top.y - right_eye_bottom.y) * h
        mouth_open = abs(mouth_top.y - mouth_bottom.y) * h
        
        # Simple heuristic to determine emotion
        if mouth_open > 15:  # Mouth is open wide
            return 'Surprise'
        elif mouth_open > 8:  # Smile
            return 'Happy'
        else:
            return 'Neutral'