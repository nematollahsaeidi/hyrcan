import cv2
import face_recognition
import numpy as np
import os
import pickle
from datetime import datetime
import requests
import json
import streamlit as st
from PIL import Image
import mediapipe as mp
from deepface import DeepFace
import base64

# Initialize MediaPipe for face mesh and pose estimation
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Initialize face recognition data
class AdvancedFaceRecognitionRobot:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.encodings_file = "face_encodings.pkl"
        self.names_file = "face_names.pkl"
        self.load_known_faces()
        
    def load_known_faces(self):
        """Load known face encodings and names from files"""
        if os.path.exists(self.encodings_file) and os.path.exists(self.names_file):
            with open(self.encodings_file, 'rb') as f:
                self.known_face_encodings = pickle.load(f)
            with open(self.names_file, 'rb') as f:
                self.known_face_names = pickle.load(f)
    
    def save_known_faces(self):
        """Save known face encodings and names to files"""
        with open(self.encodings_file, 'wb') as f:
            pickle.dump(self.known_face_encodings, f)
        with open(self.names_file, 'wb') as f:
            pickle.dump(self.known_face_names, f)
    
    def add_new_face(self, image, name):
        """Add a new face to known faces"""
        # Find face in the image and encode it
        face_locations = face_recognition.face_locations(image)
        if face_locations:
            face_encodings = face_recognition.face_encodings(image, face_locations)
            if face_encodings:
                self.known_face_encodings.append(face_encodings[0])
                self.known_face_names.append(name)
                self.save_known_faces()
                return True
        return False
    
    def recognize_face(self, image):
        """Recognize faces in an image"""
        # Convert image from BGR to RGB (OpenCV uses BGR, face_recognition uses RGB)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Find all face locations and encodings in the image
        face_locations = face_recognition.face_locations(rgb_image)
        face_encodings = face_recognition.face_encodings(rgb_image, face_locations)
        
        recognized_faces = []
        
        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            # Compare face with known faces
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown"
            
            # Calculate face distances to find the best match
            face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
            
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = self.known_face_names[best_match_index]
            
            recognized_faces.append({
                'name': name,
                'location': (top, right, bottom, left),
                'encoding': face_encoding
            })
        
        return recognized_faces
    
    def detect_emotion_mediapipe(self, image):
        """Enhanced emotion detection using MediaPipe face mesh"""
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        face_mesh = mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=10,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        results = face_mesh.process(rgb_image)
        emotions = []
        
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Analyze facial landmarks to estimate emotional state
                # This is a simplified approach - in a real implementation, 
                # we would use more sophisticated analysis
                emotions.append("Neutral")  # Placeholder
        
        face_mesh.close()
        return emotions if emotions else ["Unknown"]
    
    def detect_emotion_deepface(self, image_path):
        """Emotion detection using DeepFace"""
        try:
            # Analyze emotions using DeepFace
            result = DeepFace.analyze(img_path=image_path, actions=['emotion'], enforce_detection=False)
            return result[0]['dominant_emotion']
        except:
            return "unknown"

# Function to interact with a free LLM (using Ollama as an example)
def get_llm_response(prompt):
    """Get response from a local Ollama model or fallback to a simple response"""
    try:
        # Try to connect to a local Ollama instance
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama2",
                "prompt": prompt,
                "stream": False
            },
            timeout=10
        )
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "I couldn't generate a response.")
        else:
            return "Hello there! It's nice to meet you!"
    except:
        # Fallback response if Ollama is not available
        return f"Hello! Great to see you!"

# Function to convert image to base64 for DeepFace
def image_to_base64(image):
    _, buffer = cv2.imencode('.jpg', image)
    base64_str = base64.b64encode(buffer).decode('utf-8')
    return base64_str

# Streamlit interface
def main():
    st.set_page_config(page_title="Advanced Face Recognition Robot", layout="wide")
    st.title("🤖 Advanced Intelligent Face Recognition Robot")
    st.write("This robot detects and recognizes faces, identifies emotions, and responds intelligently.")
    
    # Initialize robot
    robot = AdvancedFaceRecognitionRobot()
    
    # Create tabs for different functionalities
    tab1, tab2, tab3 = st.tabs(["Detection & Recognition", "Register New Face", "Statistics"])
    
    with tab1:
        st.header("Face Detection and Recognition")
        
        # Camera input
        img_file_buffer = st.camera_input("Take a picture")
        
        if img_file_buffer is not None:
            # Convert image file buffer to OpenCV format
            bytes_data = img_file_buffer.getvalue()
            cv2_img = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
            
            # Save image temporarily for DeepFace analysis
            temp_img_path = "temp_img.jpg"
            cv2.imwrite(temp_img_path, cv2_img)
            
            # Recognize faces
            recognized_faces = robot.recognize_face(cv2_img)
            
            # Detect emotions using DeepFace
            try:
                emotion = robot.detect_emotion_deepface(temp_img_path)
            except:
                emotion = "unknown"
            
            # Draw rectangles around faces and add labels
            display_img = cv2_img.copy()
            for face in recognized_faces:
                top, right, bottom, left = face['location']
                name = face['name']
                
                # Draw rectangle around face
                cv2.rectangle(display_img, (left, top), (right, bottom), (0, 255, 0), 2)
                
                # Add label with name and emotion
                label = f"{name} ({emotion})"
                cv2.putText(display_img, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Generate response based on recognition
                if name == "Unknown":
                    prompt = f"Someone new with {emotion} emotion is in front of the camera. Please greet them warmly and ask how they are feeling."
                    response = get_llm_response(prompt)
                    st.success(f"🤖 New Person Detected! Emotion: {emotion}. Response: {response}")
                else:
                    prompt = f"Greet {name} who appears to be feeling {emotion}. Welcome them back and ask how they are doing."
                    response = get_llm_response(prompt)
                    st.success(f"🤖 Welcome back, {name}! Emotion: {emotion}. Response: {response}")
            
            # Convert back to RGB for Streamlit display
            display_img_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
            st.image(display_img_rgb, caption="Processed Image", use_column_width=True)
            
            # Clean up temp file
            if os.path.exists(temp_img_path):
                os.remove(temp_img_path)
    
    with tab2:
        st.header("Register New Face")
        
        new_name = st.text_input("Enter person's name:")
        new_face_image = st.file_uploader("Upload an image of the person", type=["jpg", "jpeg", "png"])
        
        if st.button("Register Face") and new_face_image and new_name:
            # Process the uploaded image
            image = Image.open(new_face_image)
            opencv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
            if robot.add_new_face(opencv_image, new_name):
                st.success(f"Successfully registered {new_name}!")
            else:
                st.error("No face detected in the image. Please try again with a clear face image.")
    
    with tab3:
        st.header("Statistics")
        st.write(f"Number of known faces: {len(robot.known_face_names)}")
        st.write("Known faces:", ", ".join(robot.known_face_names) if robot.known_face_names else "None")
        
        # Show last recognized faces
        if 'recognized_faces' in locals():
            st.write(f"Last recognition session detected {len(recognized_faces)} faces")
            st.write(f"Last detected emotion: {emotion}")

if __name__ == "__main__":
    main()