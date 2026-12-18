from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import cast

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_LLAMA_DIR = PROJECT_ROOT / "runs" / "llama_cpp"


def _find_converter(llama_dir: Path) -> Path:
    candidates = (
        llama_dir / "converter" / "convert_hf_to_gguf.py",
        llama_dir / "convert_hf_to_gguf.py",
    )
    for path in candidates:
        if path.exists():
            return path
    raise SystemExit(
        f"convert_hf_to_gguf.py not found under {llama_dir}. "
        + "Pass --llama-dir pointing to your llama.cpp folder."
    )


def _find_quantize_bin(llama_dir: Path) -> Path:
    for path in sorted(llama_dir.rglob("llama-quantize")):
        if path.is_file():
            return path
    raise SystemExit(
        f"llama-quantize binary not found under {llama_dir}. "
        + "Pass --llama-dir pointing to your llama.cpp folder."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a merged HF edge BMO checkpoint to quantized GGUF."
    )
    _ = parser.add_argument(
        "model_dir",
        type=Path,
        help="Path to merged HuggingFace checkpoint directory.",
    )
    _ = parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination .gguf path (default: <model_dir.parent>/<name>.<quant>.gguf).",
    )
    _ = parser.add_argument(
        "--quant",
        type=str,
        default="Q4_K_M",
        help="Quantization type for llama-quantize (default: Q4_K_M).",
    )
    _ = parser.add_argument(
        "--llama-dir",
        type=Path,
        default=DEFAULT_LLAMA_DIR,
        help=f"Directory containing llama.cpp binaries and converter (default: {DEFAULT_LLAMA_DIR}).",
    )
    _ = parser.add_argument(
        "--keep-f16",
        action="store_true",
        help="Keep intermediate F16 GGUF file after quantization.",
    )
    ns = parser.parse_args()

    model_dir = cast(Path, ns.model_dir).resolve()
    quant = cast(str, ns.quant).upper()
    llama_dir = cast(Path, ns.llama_dir).resolve()
    keep_f16 = cast(bool, ns.keep_f16)
    explicit_out = cast(Path | None, ns.output)

    if not model_dir.is_dir():
        raise SystemExit(f"Model directory not found: {model_dir}")

    converter = _find_converter(llama_dir)
    quant_bin = _find_quantize_bin(llama_dir)

    out_path = (
        explicit_out.resolve()
        if explicit_out is not None
        else model_dir.parent / f"{model_dir.parent.name}.{quant}.gguf"
    )
    f16_path = out_path.with_name(out_path.stem + ".f16.tmp.gguf")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/2] Converting {model_dir} -> {f16_path.name} (f16)...")
    _ = subprocess.run(
        [
            sys.executable,
            str(converter),
            str(model_dir),
            "--outfile",
            str(f16_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )

    print(f"[2/2] Quantizing -> {out_path} ({quant})...")
    env = dict(os.environ)
    lib_dir = str(quant_bin.parent)
    prev_ld = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib_dir}:{prev_ld}" if prev_ld else lib_dir
    _ = subprocess.run(
        [str(quant_bin), str(f16_path), str(out_path), quant],
        env=env,
        check=True,
    )

    if not keep_f16 and f16_path.exists():
        f16_path.unlink()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nDone: {out_path} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
