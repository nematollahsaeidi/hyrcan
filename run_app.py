import subprocess
import sys

def install_requirements():
    """Install required packages"""
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])

def run_streamlit_app():
    """Run the Streamlit application"""
    print("Starting the Advanced Face Recognition Robot application...")
    subprocess.run(["streamlit", "run", "advanced_face_robot.py", "--server.port=8501"])

if __name__ == "__main__":
    install_requirements()
    run_streamlit_app()