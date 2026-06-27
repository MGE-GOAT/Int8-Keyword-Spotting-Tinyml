"""Convert a .tflite model into a C source array for embedding in MCU firmware.

A microcontroller has no filesystem -- the model has to be compiled into the binary
as a byte array in flash. This is the same thing `xxd -i model.tflite` does, but in
pure Python so it's scriptable and testable. (MCU firmware can't read a file at
runtime; the weights ship inside the .elf.)
"""
from __future__ import annotations

import argparse


def bytes_to_c_array(data: bytes, var_name: str = "g_model") -> str:
    """Render `data` as a C `const unsigned char[]` plus a length constant."""
    out = [f"// Auto-generated from a .tflite model ({len(data)} bytes). Do not edit by hand.",
           "#include <cstdint>",
           f"alignas(16) const unsigned char {var_name}[] = {{"]
    for i in range(0, len(data), 12):
        row = ", ".join(f"0x{b:02x}" for b in data[i:i + 12])
        out.append(f"  {row},")
    out.append("};")
    out.append(f"const unsigned int {var_name}_len = {len(data)};")
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tflite", help="path to the .tflite model")
    ap.add_argument("--out", default="firmware/model_data.h")
    ap.add_argument("--name", default="g_model")
    args = ap.parse_args()
    with open(args.tflite, "rb") as f:
        data = f.read()
    with open(args.out, "w") as f:
        f.write(bytes_to_c_array(data, args.name))
    print(f"[*] wrote {args.out}  ({len(data)} bytes -> C array '{args.name}')")


if __name__ == "__main__":
    main()
