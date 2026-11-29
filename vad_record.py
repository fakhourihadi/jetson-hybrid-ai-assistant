import time
import math
from collections import deque

import numpy as np
import sounddevice as sd
import webrtcvad

FRAME_MS = 30
VAD_MODE = 2
PRE_ROLL_MS = 300
END_SILENCE_MS = 900
MAX_WAIT_SECONDS = 5
MAX_RECORD_SECONDS = 15


def record_with_vad(device, sample_rate):
    vad = webrtcvad.Vad(VAD_MODE)

    frame_size = int(sample_rate * FRAME_MS / 1000)
    pre_roll = deque(maxlen=PRE_ROLL_MS // FRAME_MS)
    recent_speech = deque(maxlen=5)

    recorded = []
    triggered = False
    silence_frames = 0
    recorded_frames = 0

    max_wait_frames = math.ceil(
        MAX_WAIT_SECONDS * 1000 / FRAME_MS
    )
    max_record_frames = math.ceil(
        MAX_RECORD_SECONDS * 1000 / FRAME_MS
    )

    start = time.perf_counter()

    print("[VAD] Listening...", flush=True)

    with sd.RawInputStream(
        samplerate=sample_rate,
        blocksize=frame_size,
        device=device,
        channels=1,
        dtype="int16"
    ) as stream:

        waited_frames = 0

        while True:
            data, overflowed = stream.read(frame_size)
            frame = bytes(data)

            if overflowed:
                raise RuntimeError("Microphone input overflow")

            speech = vad.is_speech(frame, sample_rate)

            if not triggered:
                pre_roll.append(frame)
                recent_speech.append(speech)
                waited_frames += 1

                if speech and sum(recent_speech) >= 3:
                    triggered = True
                    recorded.extend(pre_roll)
                    print("[VAD] Speech detected")

                elif waited_frames >= max_wait_frames:
                    print("[VAD] No speech detected")
                    return None

            else:
                recorded.append(frame)
                recorded_frames += 1

                if speech:
                    silence_frames = 0
                else:
                    silence_frames += 1

                if silence_frames >= END_SILENCE_MS // FRAME_MS:
                    print("[VAD] End of speech detected")
                    break

                if recorded_frames >= max_record_frames:
                    print("[VAD] Maximum recording reached")
                    break

    audio = np.frombuffer(
        b"".join(recorded), dtype=np.int16
    ).astype(np.float32) / 32768.0

    elapsed = time.perf_counter() - start

    print(f"[VAD] Recording time: {elapsed:.3f}s")
    print(f"[VAD] Captured audio: {len(audio)/sample_rate:.3f}s")

    return audio


if __name__ == "__main__":
    for i, device in enumerate(sd.query_devices()):
        if "HyperX" in device["name"] and device["max_input_channels"] > 0:
            rate = int(device["default_samplerate"])
            print(f"[VAD] Microphone: {device['name']}")
            record_with_vad(i, rate)
            break
    else:
        print("[VAD] HyperX microphone not found")
