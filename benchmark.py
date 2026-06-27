"""Benchmark the INT8 keyword-spotting model on the HOST CPU -- no microcontroller needed.

Same INT8 .tflite you'd flash to an MCU, run here through the TFLite interpreter
(with the XNNPACK delegate) on your laptop. Reports model size, accuracy, and
single-inference latency -- the "edge inference" story, laptop-only.

Run:  python3 benchmark.py --model model_int8.tflite --data data/mini_speech_commands
"""
from __future__ import annotations

import argparse
import pathlib
import time

import numpy as np
import tensorflow as tf

from train_kws import build_dataset, TEST_FRACTION  # reuse the exact feature pipeline + split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model_int8.tflite")
    ap.add_argument("--data", required=True)
    args = ap.parse_args()

    X, y, labels = build_dataset(args.data)
    # Evaluate ONLY on the held-out test split (same deterministic split train_kws used),
    # so this accuracy is leakage-free and not measured on training data.
    cut = int((1.0 - TEST_FRACTION) * len(X))
    X, y = X[cut:], y[cut:]

    interp = tf.lite.Interpreter(model_path=args.model)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    scale, zero_point = inp["quantization"]  # how floats map to int8 for this model

    correct, latencies = 0, []
    for i in range(len(X)):
        # Quantize the float feature to int8 the way the MCU would.
        q = np.clip(np.round(X[i:i + 1] / scale + zero_point), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q)
        t0 = time.perf_counter()
        interp.invoke()
        latencies.append((time.perf_counter() - t0) * 1e3)
        pred = int(np.argmax(interp.get_tensor(out["index"])[0]))
        correct += int(pred == y[i])

    size_kb = pathlib.Path(args.model).stat().st_size / 1024
    print(f"model size : {size_kb:.1f} KB")
    print(f"accuracy   : {correct / len(X):.3f}")
    print(f"latency    : p50={np.percentile(latencies, 50):.2f} ms  "
          f"p95={np.percentile(latencies, 95):.2f} ms  (host CPU, single-thread)")
    print("-> Report size + accuracy + latency in the README. Numbers are YOURS.")


if __name__ == "__main__":
    main()
