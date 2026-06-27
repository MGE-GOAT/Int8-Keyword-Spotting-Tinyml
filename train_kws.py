"""Train a tiny keyword-spotting CNN and export an INT8 TFLite model for an MCU.

Pipeline: WAV -> log-mel spectrogram -> small CNN -> post-training INT8 quantization
-> .tflite -> C array (via tflite_to_c). The whole point of TinyML: the model must fit
in tens of KB of flash and run on a microcontroller with no OS and no FPU to spare,
so INT8 quantization isn't optional -- it's what makes it fit and run.

Data: Google "mini speech commands" (8 words). Download once:
    import tensorflow as tf
    tf.keras.utils.get_file("mini_speech_commands.zip",
        "https://storage.googleapis.com/download.tensorflow.org/data/mini_speech_commands.zip",
        extract=True, cache_dir=".", cache_subdir="data")

Run:  python3 train_kws.py --data data/mini_speech_commands --epochs 15
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import tensorflow as tf

from tflite_to_c import bytes_to_c_array

SAMPLE_RATE = 16000
N_MELS = 40
CLIP_LEN = 16000  # 1 second
TEST_FRACTION = 0.2  # held-out fraction; build_dataset shuffles deterministically so
                     # benchmark.py reconstructs the SAME test set -> no train/test leakage


def load_wav(path: str) -> tf.Tensor:
    audio = tf.audio.decode_wav(tf.io.read_file(path), desired_channels=1).audio
    audio = tf.squeeze(audio, axis=-1)
    return audio[:CLIP_LEN]


def log_mel(audio: tf.Tensor) -> tf.Tensor:
    """1s audio -> [time, N_MELS] log-mel spectrogram (the CNN's input image)."""
    audio = tf.pad(audio, [[0, max(0, CLIP_LEN - tf.shape(audio)[0])]])
    stft = tf.signal.stft(audio, frame_length=400, frame_step=160, fft_length=512)
    mag = tf.abs(stft)
    mel_w = tf.signal.linear_to_mel_weight_matrix(N_MELS, mag.shape[-1], SAMPLE_RATE, 20, 4000)
    mel = tf.tensordot(mag, mel_w, 1)
    return tf.math.log(mel + 1e-6)


def build_dataset(data_dir: str):
    root = pathlib.Path(data_dir)
    labels = sorted(p.name for p in root.iterdir() if p.is_dir())
    xs, ys = [], []
    for i, label in enumerate(labels):
        for wav in (root / label).glob("*.wav"):
            xs.append(log_mel(load_wav(str(wav))).numpy())
            ys.append(i)
    X = np.array(xs)[..., np.newaxis].astype(np.float32)  # [N, T, M, 1]
    y = np.array(ys, dtype=np.int64)
    # Deterministic shuffle: files are loaded class-by-class, so without this the
    # 20% Keras carves off for `validation_split` would be whole unseen classes
    # (val accuracy collapses to chance). Shuffling makes the split representative.
    perm = np.random.default_rng(0).permutation(len(X))
    return X[perm], y[perm], labels


def build_model(input_shape, n_classes):
    # Deliberately tiny -- this has to fit on a microcontroller.
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=input_shape),
        tf.keras.layers.Conv2D(8, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(16, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(n_classes),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dir with one subfolder of .wav per keyword")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="model_int8.tflite")
    args = ap.parse_args()

    X, y, labels = build_dataset(args.data)
    print(f"[*] {len(X)} clips, {len(labels)} classes: {labels}")

    # Held-out test split. build_dataset() shuffles deterministically, so benchmark.py
    # reconstructs the SAME test set with the same fraction -> honest, leakage-free eval.
    cut = int((1.0 - TEST_FRACTION) * len(X))
    X_train, y_train, X_test, y_test = X[:cut], y[:cut], X[cut:], y[cut:]
    print(f"[*] train={len(X_train)}  held-out test={len(X_test)}")

    model = build_model(X_train.shape[1:], len(labels))
    model.compile(optimizer="adam",
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    model.fit(X_train, y_train, epochs=args.epochs,
              validation_data=(X_test, y_test), batch_size=64)

    # --- INT8 post-training quantization (what makes it fit on the MCU) ---
    def rep_data():
        for i in range(min(200, len(X_train))):
            yield [X_train[i:i + 1]]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = rep_data
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    tflite = conv.convert()

    pathlib.Path(args.out).write_bytes(tflite)
    pathlib.Path("firmware/model_data.h").write_text(bytes_to_c_array(tflite, "g_model"))
    print(f"[*] {args.out}: {len(tflite)} bytes  ->  firmware/model_data.h")
    print("    Report this size + on-device latency/accuracy after flashing. Numbers are YOURS.")


if __name__ == "__main__":
    main()
