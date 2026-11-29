import subprocess
import os
from datetime import datetime

SAVE_DIR = "/home/eece490/blind_assistant/demo_audio"
os.makedirs(SAVE_DIR, exist_ok=True)

def find_headset_card():
    result = subprocess.run(['aplay', '-l'], capture_output=True, text=True)
    for line in result.stdout.split('\n'):
        if 'HyperX' in line:
            card_num = line.split('card ')[1].split(':')[0].strip()
            print(f"[SPEAK] Found headset: card {card_num}")
            return f"plughw:{card_num},0"
    print("[SPEAK] Headset not found, using default")
    return "default"

AUDIO_DEVICE = find_headset_card()

def speak(text: str):
    print(f"[ASSISTANT]: {text}")
    try:
        # Generate wav
        subprocess.run([
            "espeak-ng", "-s", "140", "-p", "50", "-a", "180",
            "-w", "/tmp/response.wav", text
        ])

        # Convert for headset playback
        subprocess.run([
            "sox", "/tmp/response.wav", "-t", "wav",
            "-r", "48000", "-c", "2", "/tmp/response_48k.wav"
        ], stderr=subprocess.DEVNULL)

        # Save a copy for demo
        timestamp = datetime.now().strftime("%H%M%S")
        save_path = f"{SAVE_DIR}/response_{timestamp}.wav"
        subprocess.run(["cp", "/tmp/response.wav", save_path])
        print(f"[SAVED]: {save_path}")

        # Play through headset
        subprocess.run([
            "aplay", "-D", AUDIO_DEVICE, "/tmp/response_48k.wav"
        ], stderr=subprocess.DEVNULL)

    except Exception as e:
        print(f"[SPEAK ERROR]: {e}")
