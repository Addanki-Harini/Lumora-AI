# core/voice.py

import tempfile
import sounddevice as sd
from scipy.io.wavfile import write
from faster_whisper import WhisperModel
from gtts import gTTS


# ===============================
# WHISPER MODEL
# ===============================
model = WhisperModel(
    "base",
    device="cpu",
    compute_type="int8_float32"
)


# ===============================
# RECORD AUDIO
# ===============================
def record_audio(duration=5, samplerate=16000):
    recording = sd.rec(
        int(duration * samplerate),
        samplerate=samplerate,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
    write(temp_file.name, samplerate, recording)

    return temp_file.name


# ===============================
# TRANSCRIBE
# ===============================
def transcribe_audio(audio_path):
    segments, _ = model.transcribe(
        audio_path,
        language="en",
        beam_size=5
    )

    full_text = ""
    for segment in segments:
        full_text += segment.text + " "

    return full_text.strip()


# ===============================
# TEXT TO SPEECH (MP3)
# ===============================
def text_to_mp3(text):
    tts = gTTS(text=text, lang="en")
    temp_audio = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
    tts.save(temp_audio.name)
    return temp_audio.name