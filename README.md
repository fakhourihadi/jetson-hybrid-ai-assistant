
# AI-Powered Blind Assistant — Jetson Orin Nano

EECE 490 — American University of Beirut, Fall 2026

## Project Team

- Hadi Fakhouri
- Malek El Wattar
- Elie Chakhtoura

## Overview

An offline AI-powered assistant designed to help visually
impaired users interact with their surroundings through
natural voice commands.

The system runs locally on an NVIDIA Jetson Orin Nano.
It can identify objects, describe scenes, read visible
text and answer general knowledge questions using
spoken responses.

This project extends an existing implementation with
two main improvements:

1. Hybrid intent classification.
2. Adaptive voice recording using Voice Activity Detection (VAD).

## Original Project

Our implementation builds upon the existing blind
assistant available at:

https://github.com/hac25-aub/blind-assistant-jetson

The original system architecture and functionality
were preserved and extended as part of this project.

## Hardware

- NVIDIA Jetson Orin Nano (8GB)
- USB webcam
- HyperX Cloud Alpha Wireless headset
- 128GB microSD card

## Models and Technologies

| Technology | Role | Execution |
|------------|------|-----------|
| Gemma 3 4B | Vision, OCR and text questions | GPU via Ollama |
| Whisper Small | Speech recognition | CPU |
| Multinomial Naive Bayes | Intent classification | CPU |
| TF-IDF | Text feature extraction | CPU |
| WebRTC VAD | Speech activity detection | CPU |
| OpenCV | Camera capture | CPU |
| eSpeak NG | Speech synthesis | CPU |

## System Pipeline

    Voice command
         |
    WebRTC VAD
         |
    Whisper Small
         |
    TF-IDF + Naive Bayes
         |
    Confidence-based routing
         |
         +-- Confident text intent
         |        |
         |    Gemma text response
         |
         +-- Confident vision intent
         |        |
         |    Camera + Gemma vision response
         |
         +-- Uncertain intent
                  |
              Gemma classification
                  |
              Text or vision response
         |
    eSpeak NG
         |
    Headset speaker

## Contribution 1: Hybrid Intent Classification

The original system uses Gemma to determine whether
every question requires camera input. This introduces
an additional inference call before generating an answer.

Our approach introduces a lightweight machine learning
classifier to handle sufficiently confident predictions.
Uncertain predictions are forwarded to Gemma.

### Methodology

- 96 labeled development questions.
- 32 separate test questions.
- Balanced text and vision classes.
- TF-IDF with unigrams and bigrams.
- Logistic Regression, Multinomial Naive Bayes
  and Decision Tree comparison.
- Stratified Group 4-fold cross-validation.
- Asymmetric probability threshold experiments.

### Routing Strategy

The final implementation uses Multinomial Naive Bayes
with the following vision probability thresholds:

- Probability <= 0.10: Direct text classification.
- Probability >= 0.60: Direct vision classification.
- Otherwise: Gemma classification.

The thresholds were selected to balance classification
coverage and the risk of missing visual questions.

### Classification Results

| Metric | Baseline | Hybrid |
|--------|----------|--------|
| Accuracy | 96.88% | 93.75% |
| Precision | 100.00% | 93.75% |
| Recall | 93.75% | 93.75% |
| F1-score | 96.77% | 93.75% |
| Classification latency | 1.124 s | 0.707 s |
| Gemma classification calls | 32 | 20 |

- Classification latency reduction: 37.12%.
- Gemma classification call reduction: 37.50%.
- Average direct classifier latency: 2.92 ms.
- No direct vision false negatives were observed
  on the 32-question test set.

The hybrid approach trades a small reduction in
classification accuracy for improved efficiency.

### System Processing Results

| Metric | Baseline | Hybrid |
|--------|----------|--------|
| Average processing time | 28.340 s | 26.065 s |

System processing latency was reduced by 8.03%.

This experiment used four questions with two repetitions
per method. It excluded microphone recording and
Whisper transcription.

## Contribution 2: Voice Activity Detection

The original system records audio for a fixed duration
of five seconds, regardless of when the user finishes
speaking.

This can introduce unnecessary waiting for short
questions and truncate longer questions.

We integrated WebRTC VAD to detect speech activity
and dynamically determine when recording should stop.

### VAD Configuration

| Parameter | Value |
|-----------|-------|
| Microphone sample rate | 48000 Hz |
| Whisper sample rate | 16000 Hz |
| Audio format for VAD | 16-bit mono PCM |
| Frame duration | 30 ms |
| VAD aggressiveness | Mode 2 |
| Pre-roll buffer | 300 ms |
| Speech trigger | 3 of 5 recent frames |
| End-of-speech silence | 900 ms |
| Maximum initial speech wait | 5 seconds |
| Post-trigger recording limit | 15 seconds |

When no speech is detected, the system returns without
calling Whisper.

The pre-roll buffer preserves audio immediately before
speech detection to reduce the risk of losing the
beginning of a command.

### Experimental Methodology

Fixed-duration recording and VAD were compared using:

- Short speech.
- Medium-length questions.
- Long questions.
- Silence.

Two repetitions were performed for each input category
and recording method, resulting in 16 trials.

The order of the recording methods was alternated
to reduce ordering bias.

The same microphone, hardware and Whisper model
were used throughout the experiment.

### Recording Latency Results

| Input | Fixed | VAD |
|-------|-------|-----|
| Short | 5.024 s | 2.074 s |
| Medium | 5.023 s | 3.679 s |
| Long | 5.021 s | 6.398 s |
| Silence | 5.027 s | 5.030 s |
| Overall | 5.024 s | 4.295 s |

Average recording latency reduction: 14.50%.

Short-speech recording latency reduction: 58.71%.

Long questions require additional recording time,
allowing more of the spoken command to be captured.

### Speech-to-Text Latency Results

| Input | Fixed | VAD |
|-------|-------|-----|
| Short | 9.634 s | 6.487 s |
| Medium | 10.227 s | 8.925 s |
| Long | 11.982 s | 13.837 s |
| Silence | 9.686 s | 5.030 s |
| Overall | 10.382 s | 8.570 s |

- Overall speech-to-text latency reduction: 17.46%.
- Short and medium question latency reduction: 22.40%.
- Spoken-question latency reduction excluding silence: 8.15%.

The longer processing time for long questions is a
trade-off for improved transcription completeness.

### Transcription Accuracy

Word Error Rate (WER) was calculated using the minimum
number of word substitutions, deletions and insertions
relative to the reference sentence.

| Input | Fixed WER | VAD WER |
|-------|-----------|---------|
| Short | 0.00% | 0.00% |
| Medium | 0.00% | 0.00% |
| Long | 50.00% | 5.56% |
| Mean utterance WER | 16.67% | 1.85% |
| Corpus-level WER | 36.00% | 4.00% |

The relative reduction in long-question WER was 88.89%.

### Silence Detection

| Metric | Fixed | VAD |
|--------|-------|-----|
| Whisper calls during silence | 2/2 | 0/2 |
| Nonempty transcriptions during silence | 1/2 | 0/2 |
| Average processing time | 9.686 s | 5.030 s |

Whisper invocations decreased from eight to six across
the complete benchmark, corresponding to a 25% reduction
for this experimental workload.

## Setup

### Tested Environment

- NVIDIA Jetson Orin Nano 8GB
- L4T R36.4.7
- CUDA 12.6
- Python 3.10.12
- ARM64 architecture

### Clone the Repository

    git clone https://github.com/fakhourihadi/jetson-hybrid-ai-assistant.git
    cd jetson-hybrid-ai-assistant

Access to the private repository is required.

### Install Ollama and Gemma

    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull gemma3:4b

### Python Environment

    python3 -m venv blind_assistant_env
    source blind_assistant_env/bin/activate

The requirements.txt file documents dependencies from
the existing project and our extensions.

A clean installation of the entire dependency list
has not been validated. Jetson-specific dependencies
may require separate configuration.

Our additional dependencies are:

    scikit-learn==1.7.2
    joblib==1.6.0
    webrtcvad-wheels==2.0.14.post1

### System Dependencies

    sudo apt install -y espeak-ng sox tesseract-ocr

## Running the Assistant

Activate the configured environment:

    source ~/blind_assistant_env/bin/activate

### Original Baseline

    python main.py

Uses fixed-duration recording and Gemma classification.

### Final Proposed System

    python main_hybrid.py

Uses adaptive VAD recording and hybrid intent
classification.

### Pre-VAD Version

The hybrid classifier implementation before adding VAD
is preserved under the Git tag:

    v1.0-pre-vad

## Running the Experiments

### Classification Benchmark

    cd intent_classifier
    python benchmark.py
    cd ..

### System Processing Benchmark

    python benchmark_system.py

### VAD Benchmark

    python benchmark_vad.py

The VAD benchmark saves its results to vad_results.csv.
An existing results file must be moved or renamed
before repeating the experiment.

Preserve the original benchmark CSV files before
rerunning any experiments.

## File Structure

| File | Description |
|------|-------------|
| main.py | Original baseline assistant |
| main_hybrid.py | Proposed assistant |
| listen.py | Recording and Whisper transcription |
| vad_record.py | Adaptive voice activity detection |
| vision.py | Gemma visual response generation |
| think.py | Gemma text response generation |
| ocr.py | Camera capture |
| speak.py | Speech synthesis |
| config.py | Shared configuration |
| requirements.txt | Python dependencies |
| benchmark_system.py | System processing experiment |
| benchmark_vad.py | VAD comparison experiment |
| vad_results.csv | VAD experimental results |
| intent_classifier/dataset.csv | Development dataset |
| intent_classifier/test_dataset.csv | Held-out test dataset |
| intent_classifier/train.py | Classifier experiments |
| intent_classifier/confidence_test.py | Threshold experiments |
| intent_classifier/classifier.joblib | Trained classifier |
| intent_classifier/benchmark.py | Classification benchmark |
| intent_classifier/benchmark_results.csv | Classification results |
| intent_classifier/system_results.csv | System processing results |

## Known Limitations

- The intent dataset is small and was constructed
  with AI assistance.
- Classification probabilities are not calibrated.
- Gemma and the lightweight classifier can produce
  incorrect routing decisions.
- The VAD experiment involved one speaker, one
  microphone and 16 trials.
- Live speaking speed varied between trials.
- Performance under noisy conditions has not been
  systematically evaluated.
- Energy consumption was not measured.
- The separate latency improvements cannot be added
  together to claim a combined end-to-end improvement.
- Gemma occasionally exceeds the startup warmup timeout.

### Dependency Compatibility

The tested environment contains:

    numpy==1.26.4
    opencv-python==4.13.0.92

OpenCV declares a requirement for NumPy 2 or newer.

Despite this dependency conflict, the essential
libraries imported successfully, and camera capture
and the experimental benchmarks worked in the
existing environment.

The environment was preserved to avoid introducing
instability before the project demonstration.

## Future Work

- Larger and more diverse intent datasets.
- Probability calibration.
- Evaluation with multiple speakers.
- VAD testing under different noise conditions.
- Multilingual speech recognition.
- Further end-to-end latency measurements.
- Energy consumption and memory profiling.
- Accessibility evaluation with real users.

## Disclaimer

This system is an academic research prototype.
It is not intended for safety-critical navigation
or as a replacement for established assistive tools.
