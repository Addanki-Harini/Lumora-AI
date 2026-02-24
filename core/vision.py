import base64
import requests

OLLAMA_URL = "http://localhost:11434/api/generate"

def call_vision_model(prompt, image_path, model="llava"):

    with open(image_path, "rb") as img_file:
        image_base64 = base64.b64encode(img_file.read()).decode("utf-8")

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)
    return response.json()["response"]