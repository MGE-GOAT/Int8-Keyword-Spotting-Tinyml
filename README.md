# tinyml-kws

A tiny keyword-spotting CNN, INT8-quantized for edge inference. It trains, quantizes, and benchmarks entirely on a laptop CPU using the same model and quantization workflow you would ship to a microcontroller, with an optional ESP32 sketch included for real hardware.

![ci](https://github.com/MGE-GOAT/Int8-Keyword-Spotting-Tinyml/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.11-blue) ![license](https://img.shields.io/badge/license-MIT-green)

## What it does

Spots a small set of spoken keywords (8 words) with a compact CNN small enough to fit in tens of KB of flash. The model is INT8-quantized so it can run on a microcontroller with no OS and no FPU, but everything here runs on a host CPU, so no hardware is required to train, quantize, or benchmark.

## How it works

The pipeline goes from raw audio to a deployable C array, all on the CPU:

```
train_kws.py    -- WAV -> log-mel -> tiny CNN -> INT8 TFLite -> C array
benchmark.py    -- run the INT8 model on the host CPU: size, accuracy, latency
tflite_to_c.py  -- .tflite -> C array (so it can be flashed)  [tested in CI]
firmware/       -- optional ESP32 sketch (only needed if you have an MCU)
```

`train_kws.py` loads WAV clips, converts each to a log-mel spectrogram, trains a small CNN, applies post-training INT8 quantization, and exports a `.tflite` model plus a C array. `benchmark.py` runs that INT8 model through the TFLite interpreter on the host CPU and reports size, held-out accuracy, and latency. `tflite_to_c.py` converts a `.tflite` model into a C array for flashing. `firmware/` contains an optional ESP32 Arduino sketch for running the model on a microcontroller.

## Install

```bash
pip install -r requirements.txt
# one-time data download (Google mini speech commands, 8 words):
python3 -c "import tensorflow as tf; tf.keras.utils.get_file('mini_speech_commands.zip','https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip',extract=True,cache_dir='.',cache_subdir='data')"
```

## Usage

```bash
python3 train_kws.py --data data/mini_speech_commands --epochs 15
python3 benchmark.py --data data/mini_speech_commands       # size / accuracy / latency on CPU
pytest -q tests/                                            # pure converter tests
```

## Results

Numbers below come from running the repo's own `train_kws.py` and `benchmark.py` end to end on the Google mini-speech-commands dataset (15 epochs). All figures are measured on a host CPU. Converter tests: 3/3 pass.

| Metric | Value |
|---|---|
| Classes / keywords | 8 (down, go, left, no, right, stop, up, yes) |
| Clips / split | 8000 total → 6400 train / 1600 held-out test |
| **Test accuracy (INT8, held-out)** | **0.777** (chance = 0.125) |
| **Model size (INT8)** | **97.9 KB** (100,232 bytes) |
| Host latency p50 / p95 | **0.06 ms / 0.06 ms** (single-thread CPU) |
| Training | 15 epochs, ~1s/epoch on CPU |

### Notes

Two correctness bugs were fixed to make the accuracy number trustworthy:

1. `build_dataset` loaded files class-by-class, so Keras's `validation_split=0.2` (which takes the last 20% without shuffling) carved off whole unseen classes and validation accuracy collapsed to ~16% (chance). A deterministic shuffle was added.
2. `benchmark.py` previously measured accuracy on the entire dataset, including training data, which leaked and inflated the result. It now evaluates on the same held-out 20% test split.

As a result, **0.777 is a genuine, leakage-free held-out number** produced by the repo's own scripts, and INT8 quantization keeps the model at ~98 KB.
