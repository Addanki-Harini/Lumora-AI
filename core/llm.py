import requests
import json

def call_ollama_stream(prompt, model_name="phi3:mini", temperature=0.3):
    url = "http://localhost:11434/api/generate"

    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": temperature
        }
    }

    try:
        response = requests.post(url, json=payload, stream=True)

        if response.status_code != 200:
            yield f"\n\nError: {response.text}"
            return

        for line in response.iter_lines():
            if line:
                try:
                    data = json.loads(line.decode("utf-8"))
                    if "response" in data:
                        yield data["response"]
                except:
                    continue

    except Exception as e:
        yield f"\n\nConnection Error: {str(e)}"