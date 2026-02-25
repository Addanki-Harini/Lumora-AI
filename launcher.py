import subprocess
import webbrowser
import time

# Start Streamlit
process = subprocess.Popen(
    ["streamlit", "run", "app.py"],
    shell=True
)

# Wait for server
time.sleep(3)

# Open browser
webbrowser.open("http://localhost:8501")

process.wait()