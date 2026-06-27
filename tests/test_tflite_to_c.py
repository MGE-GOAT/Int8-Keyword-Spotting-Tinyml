"""Tests for the .tflite -> C array converter (pure Python -> runs in CI)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tflite_to_c import bytes_to_c_array


def test_emits_length_and_bytes():
    c = bytes_to_c_array(bytes([0x00, 0x01, 0xff]), var_name="m")
    assert "const unsigned char m[]" in c
    assert "m_len = 3" in c
    assert "0x00" in c and "0x01" in c and "0xff" in c


def test_empty_model():
    c = bytes_to_c_array(b"", var_name="g_model")
    assert "g_model_len = 0" in c


def test_rows_wrap_at_12():
    c = bytes_to_c_array(bytes(range(25)), var_name="m")
    body = [ln for ln in c.splitlines() if ln.strip().startswith("0x")]
    # 25 bytes / 12 per row -> 3 rows (12, 12, 1)
    assert len(body) == 3
