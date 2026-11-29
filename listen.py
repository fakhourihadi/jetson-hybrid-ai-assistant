
import whisper
import sounddevice as sd
import numpy as np
import tempfile
import warnings
import scipy.io.wavfile as wav
import scipy.signal
import time

warnings.filterwarnings("ignore", message="FP16 is not supported on CPU")

SAMPLE_RATE_WHISPER = 16000


def find_mic():
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if 'HyperX' in d['name'] and d['max_input_channels'] > 0:
            rate = int(d['default_samplerate'])
            print(f"[LISTEN] Found mic: Device {i} — {d['name']} at {rate}Hz")
            return i, rate

    print("[LISTEN] HyperX not found, using default")
    return None, 16000


print("[LISTEN] Loading Whisper small on CPU...")
_model = whisper.load_model("small", device="cpu")
MIC_DEVICE, SAMPLE_RATE_DEVICE = find_mic()
print(f"[LISTEN] Whisper ready | Device {MIC_DEVICE} at {SAMPLE_RATE_DEVICE}Hz")


def listen_for_command(duration=5, use_vad=False, metrics=None):

    start = time.perf_counter()

    if use_vad:
        from vad_record import record_with_vad

        audio = record_with_vad(
            MIC_DEVICE, SAMPLE_RATE_DEVICE
        )

    else:
        print(f"\n[LISTEN] Listening for {duration} seconds...", flush=True)

        audio = sd.rec(
            int(duration * SAMPLE_RATE_DEVICE),
            samplerate=SAMPLE_RATE_DEVICE,
            channels=1,
            dtype='float32',
            device=MIC_DEVICE
        )
        sd.wait()

    recording_time = time.perf_counter() - start

    if audio is None:
        if metrics is not None:
            metrics.update({
                "recording_time": recording_time,
                "transcription_time": 0.0,
                "total_time": time.perf_counter() - start,
                "audio_duration": 0.0,
                "whisper_called": False
            })

        return ""

    if SAMPLE_RATE_DEVICE != SAMPLE_RATE_WHISPER:
        audio_out = scipy.signal.resample_poly(
            audio.flatten(),
            SAMPLE_RATE_WHISPER,
            SAMPLE_RATE_DEVICE
        )
    else:
        audio_out = audio.flatten()

    with tempfile.NamedTemporaryFile(suffix='.wav') as f:
        wav.write(
            f.name,
            SAMPLE_RATE_WHISPER,
            (audio_out * 32767).astype(np.int16)
        )

        transcription_start = time.perf_counter()

        result = _model.transcribe(
            f.name,
            fp16=False,
            language='en'
        )

        transcription_time = time.perf_counter() - transcription_start

    text = result['text'].strip()
    total_time = time.perf_counter() - start

    if metrics is not None:
        metrics.update({
            "recording_time": recording_time,
            "transcription_time": transcription_time,
            "total_time": total_time,
            "audio_duration": len(audio.flatten()) / SAMPLE_RATE_DEVICE,
            "whisper_called": True
        })

    print(f"[LISTEN] Heard: {text}")
    return text
