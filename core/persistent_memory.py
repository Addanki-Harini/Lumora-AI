import json
import os

MEMORY_FILE = "memory/chat_history.json"
SUMMARY_FILE = "memory/chat_summary.txt"


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return []
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def save_memory(chat_history):
    os.makedirs("memory", exist_ok=True)
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(chat_history, f, indent=4)


def load_summary():
    if not os.path.exists(SUMMARY_FILE):
        return ""
    with open(SUMMARY_FILE, "r", encoding="utf-8") as f:
        return f.read()


def save_summary(summary):
    os.makedirs("memory", exist_ok=True)
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(summary)