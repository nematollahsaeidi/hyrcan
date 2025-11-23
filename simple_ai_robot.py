"""
Simple AI Robot with Face Recognition - Core Implementation
This version uses minimal dependencies for basic functionality
"""
import os
import pickle
import threading
import cv2
import face_recognition
from requests import post
from gtts import gTTS
import pygame
import tempfile


class LLMResponseGenerator:
    """Class to generate Persian responses using Hugging Face API."""
    
    def __init__(self):
        # Using a simple public model that doesn't require authentication for basic functionality
        self.api_url = "https://api-inference.huggingface.co/models/HooshvareLab/gpt2-fa"
        # In a real implementation, you would set your token here
        self.headers = {"Authorization": "Bearer your_token_here"}  # Placeholder
    
    def generate(self, name, is_new):
        # For this example, we'll return simple hardcoded responses
        # In a real implementation, you would call the API
        if is_new:
            return f"سلام {name} عزیز! خوشحالم که شما را می‌بینم."
        else:
            return f"دوباره سلام {name}! خوش آمدید."
    
    def generate_simple_response(self, name, is_new):
        """Generate simple responses without API call for demo purposes"""
        if is_new:
            return f"سلام {name} عزیز! خوشحالم که شما را می‌بینم."
        else:
            return f"دوباره سلام {name}! خوش آمدید."

class SpeechHandler:
    """Class to handle text-to-speech in Persian."""
    
    def __init__(self):
        try:
            pygame.mixer.init()
            self.enabled = True
        except:
            self.enabled = False
            print("Warning: Pygame audio not available")
    
    def speak(self, text):
        if not self.enabled:
            print(f"Speech: {text}")
            return
            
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
    
    def __init__(self, known_file="known_faces.pkl"):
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
    print("شروع ربات هوشمند تشخیص چهره...")
    print("برای خروج، کلید Q را فشار دهید")
    
    # Initialize components
    face_manager = FaceManager()
    llm = LLMResponseGenerator()
    speech = SpeechHandler()
    
    # Start video capture
    video_capture = cv2.VideoCapture(0)
    
    # Variables to manage responses
    spoken_responses = set()
    
    while True:
        # Capture frame-by-frame
        ret, frame = video_capture.read()
        
        # Resize frame for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
        
        # Find all face locations and encodings in the current frame
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        
        face_names = []
        for face_encoding in face_encodings:
            name, is_new = face_manager.recognize_face(face_encoding)
            face_names.append((name, is_new))
            
            # Generate and speak response if not already spoken
            response_key = f"{name}_{is_new}"
            if response_key not in spoken_responses:
                spoken_responses.add(response_key)
                
                # Generate response
                response = llm.generate_simple_response(name, is_new)
                
                # Speak in a separate thread to avoid blocking
                threading.Thread(target=speech.speak, args=(response,), daemon=True).start()
                
                # Add new face if it's a new person
                if is_new and name == "ناشناس":
                    # In a real implementation, you would ask for the name
                    pass
        
        # Display results
        for (top, right, bottom, left), (name, is_new) in zip(face_locations, face_names):
            # Scale back up face locations since the frame was scaled to 1/4 size
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4
            
            # Draw a rectangle around the face
            color = (0, 255, 0) if not is_new else (0, 0, 255)  # Green for known, Red for new
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
            
            # Draw name
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 0.6, (255, 255, 255), 1)
        
        # Display the resulting image
        cv2.imshow('ربات هوشمند تشخیص چهره', frame)
        
        # Hit 'q' on the keyboard to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()