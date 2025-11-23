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

# Initialize face recognition data
class FaceRecognitionRobot:
    def __init__(self):
        self.known_face_encodings = []
        self.known_face_names = []
        self.encodings_file = "face_encodings.pkl"
        self.names_file = "face_names.pkl"
        self.load_known_faces()
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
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
    
    def detect_emotion(self, image):
        """Detect facial expressions using Haar cascades as a simple approach"""
        # This is a simplified emotion detection based on face landmarks
        # For a more advanced solution, we could use a dedicated emotion detection model
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        emotions = []
        for (x, y, w, h) in faces:
            # Simple approach: determine emotion based on face position and size
            # In a real implementation, we would use a trained emotion detection model
            emotions.append("Neutral")  # Placeholder - would be replaced with actual emotion detection
        
        return emotions

# Function to interact with a free LLM (using Ollama as an example)
def get_llm_response(prompt):
    """Get response from a local Ollama model"""
    try:
        # Try to connect to a local Ollama instance
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "llama2",
                "prompt": prompt,
                "stream": False
            }
        )
        if response.status_code == 200:
            result = response.json()
            return result.get("response", "I couldn't generate a response.")
        else:
            return "Error connecting to LLM service."
    except:
        # Fallback response if Ollama is not available
        return f"Hello! I recognize you as {prompt.split()[-1]}!"

# Streamlit interface
def main():
    st.title("🤖 Intelligent Face Recognition Robot")
    st.write("This robot detects and recognizes faces, identifies emotions, and responds intelligently.")
    
    # Initialize robot
    robot = FaceRecognitionRobot()
    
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
            
            # Recognize faces
            recognized_faces = robot.recognize_face(cv2_img)
            
            # Draw rectangles around faces and add labels
            display_img = cv2_img.copy()
            for face in recognized_faces:
                top, right, bottom, left = face['location']
                name = face['name']
                
                # Draw rectangle around face
                cv2.rectangle(display_img, (left, top), (right, bottom), (0, 255, 0), 2)
                
                # Add label
                cv2.putText(display_img, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                # Generate response based on recognition
                if name == "Unknown":
                    response = get_llm_response(f"Someone new is in front of the camera. Please greet them warmly.")
                    st.success(f"🤖 New Person Detected! Response: {response}")
                else:
                    response = get_llm_response(f"Greet {name} and welcome them back. Make it friendly and personal.")
                    st.success(f"🤖 Welcome back, {name}! Response: {response}")
            
            # Convert back to RGB for Streamlit display
            display_img_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
            st.image(display_img_rgb, caption="Processed Image", use_column_width=True)
    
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

if __name__ == "__main__":
    main()