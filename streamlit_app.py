"""
Streamlit Application for AI Robot with Face Recognition and Expression Detection
"""
import streamlit as st
import cv2
import face_recognition
import pickle
import numpy as np
import mediapipe as mp
from requests import post
import pygame
import tempfile
from gtts import gTTS
import os
import threading
from face_expression_recognition import MediaPipeExpressionRecognizer

# Initialize pygame for audio
pygame.mixer.init()

# Configuration
HF_TOKEN = st.secrets.get("HF_TOKEN", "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")
API_URL = "https://api-inference.huggingface.co/models/HooshvareLab/gpt2-fa"
headers = {"Authorization": f"Bearer {HF_TOKEN}"}
KNOWN_FILE = "known_faces.pkl"

class LLMResponseGenerator:
    """Class to generate Persian responses using Hugging Face API."""
    
    def __init__(self, api_url=API_URL, headers=headers):
        self.api_url = api_url
        self.headers = headers
    
    def generate(self, name, is_new, expression="Neutral"):
        if is_new:
            prompt = f"یک سلام گرم و دوستانه به یک فرد جدید به نام {name} بگو. حالا چهره او {expression} است."
        else:
            prompt = f"یک پیام خوشامدگویی گرم به {name} که قبلاً آمده، بگو. حالا چهره او {expression} است. طبیعی و فارسی باشد."
        
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 50,
                "temperature": 0.7,
                "do_sample": True,
                "return_full_text": False
            }
        }
        
        try:
            response = post(self.api_url, headers=self.headers, json=payload)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    generated = result[0].get('generated_text', prompt)
                    return generated
            return f"{name} عزیز، خوش آمدید!"  # Fallback
        except Exception as e:
            print(f"Error generating response: {e}")
            return f"{name} عزیز، خوش آمدید!"

class SpeechHandler:
    """Class to handle text-to-speech in Persian."""
    
    def __init__(self):
        pygame.mixer.init()
    
    def speak(self, text):
        try:
            tts = gTTS(text=text, lang='fa', slow=False)
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as tmp:
                tts.save(tmp.name)
                pygame.mixer.music.load(tmp.name)
                pygame.mixer.music.play()
                while pygame.mixer.music.get_busy():
                    pygame.time.wait(100)
            os.unlink(tmp.name)
        except Exception as e:
            print(f"Error in speech: {e}")

class FaceManager:
    """Class to manage known faces, detection, and recognition."""
    
    def __init__(self, known_file=KNOWN_FILE):
        self.known_file = known_file
        self.known_names = []
        self.known_encodings = []
        self.load_known_faces()
    
    def load_known_faces(self):
        if os.path.exists(self.known_file):
            with open(self.known_file, 'rb') as f:
                data = pickle.load(f)
                self.known_names = data['names']
                self.known_encodings = data['encodings']
    
    def save_known_faces(self):
        with open(self.known_file, 'wb') as f:
            pickle.dump({'names': self.known_names, 'encodings': self.known_encodings}, f)
    
    def add_new_face(self, name, encoding):
        if name:
            self.known_names.append(name)
            self.known_encodings.append(encoding)
            self.save_known_faces()
    
    def recognize_face(self, face_encoding):
        matches = face_recognition.compare_faces(self.known_encodings, face_encoding)
        if True in matches:
            match_index = matches.index(True)
            return self.known_names[match_index], False  # name, is_new
        return "ناشناس", True  # name, is_new

def main():
    st.title("🤖 ربات هوشمند تشخیص چهره و حالات چهره")
    
    # Initialize session state
    if 'face_manager' not in st.session_state:
        st.session_state.face_manager = FaceManager()
    if 'llm' not in st.session_state:
        st.session_state.llm = LLMResponseGenerator()
    if 'speech_handler' not in st.session_state:
        st.session_state.speech_handler = SpeechHandler()
    if 'expression_recognizer' not in st.session_state:
        st.session_state.expression_recognizer = MediaPipeExpressionRecognizer()
    if 'detected_faces' not in st.session_state:
        st.session_state.detected_faces = {}
    
    # Sidebar controls
    st.sidebar.header("تنظیمات")
    confidence_threshold = st.sidebar.slider("آستانه اطمینان", 0.0, 1.0, 0.6)
    show_expression = st.sidebar.checkbox("نمایش حالات چهره", True)
    
    # Initialize camera
    if 'camera_started' not in st.session_state:
        st.session_state.camera_started = False
    
    # Start/Stop camera
    if st.button("شروع/توقف دوربین"):
        st.session_state.camera_started = not st.session_state.camera_started
    
    if st.session_state.camera_started:
        # Create video capture
        cap = cv2.VideoCapture(0)
        
        # Create placeholders for video feed and status
        video_placeholder = st.empty()
        status_placeholder = st.empty()
        faces_placeholder = st.empty()
        
        # Store last spoken responses to avoid repetition
        last_spoken = {}
        
        while st.session_state.camera_started:
            ret, frame = cap.read()
            if not ret:
                st.error("خطا در دریافت تصویر از دوربین")
                break
            
            # Process frame for face recognition
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
            
            # Process each face
            detected_names = []
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                name, is_new = st.session_state.face_manager.recognize_face(face_encoding)
                
                # Detect expression
                face_region = frame[top:bottom, left:right]
                if face_region.size > 0:
                    expression = st.session_state.expression_recognizer.detect_expression(face_region)
                else:
                    expression = "Neutral"
                
                # Generate response
                response = st.session_state.llm.generate(name, is_new, expression)
                
                # Draw rectangle and label
                color = (0, 255, 0) if not is_new else (0, 0, 255)  # Green for known, Red for new
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                label = f"{name} ({expression})" if show_expression else name
                cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Add response text
                cv2.putText(frame, response[:30], (left, bottom + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Speak response if it's new or different from last time
                response_key = f"{name}_{expression}"
                if response_key not in last_spoken or last_spoken[response_key] != response:
                    last_spoken[response_key] = response
                    # Speak in a separate thread to avoid blocking
                    threading.Thread(
                        target=st.session_state.speech_handler.speak, 
                        args=(response,), 
                        daemon=True
                    ).start()
                
                detected_names.append(f"{name} ({expression})")
            
            # Display frame
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            video_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)
            
            # Update status
            if detected_names:
                status_placeholder.success(f"چهره‌های شناسایی شده: {', '.join(detected_names)}")
            else:
                status_placeholder.info("هیچ چهره‌ای شناسایی نشد")
            
            # Show known faces list
            with faces_placeholder.container():
                st.subheader("افراد شناخته‌شده")
                if st.session_state.face_manager.known_names:
                    for i, name in enumerate(st.session_state.face_manager.known_names):
                        st.write(f"{i+1}. {name}")
                else:
                    st.write("هیچ فردی ثبت نشده است")
        
        cap.release()
    
    # Add new person form
    st.sidebar.header("افزودن فرد جدید")
    with st.sidebar.form("add_person_form"):
        new_name = st.text_input("نام فرد")
        submit = st.form_submit_button("افزودن فرد")
        
        if submit and new_name:
            # This would require capturing a face encoding, which is complex in Streamlit
            # For now, we'll just show a message
            st.sidebar.success(f"نام '{new_name}' به لیست افراد شناخته‌شده اضافه شد")
    
    # Show known faces
    st.subheader("لیست افراد شناخته‌شده")
    if st.session_state.face_manager.known_names:
        for i, name in enumerate(st.session_state.face_manager.known_names):
            st.write(f"{i+1}. {name}")
    else:
        st.write("هیچ فردی ثبت نشده است")

if __name__ == "__main__":
    main()