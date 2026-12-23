"""Command-line interface for cuTEA (zero-PyTorch CUDA + multi-threaded CPU TEA converter)."""

from __future__ import annotations

import argparse
import sys
import time

from . import Converter, __version__, cpu_thread_count, cuda_device_count, download_weights


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cutea",
        description="Zero-PyTorch TEA protein sequence converter (CUDA GPU + multi-threaded SIMD CPU fallback).",
    )
    parser.add_argument("--version", action="version", version=f"cutea {__version__}")
    parser.add_argument(
        "--weights",
        default=None,
        help="Path to cuTEA weights (.bin). Auto-downloads from PickyBinders/cutea on HuggingFace if not cached.",
    )
    parser.add_argument("-f", "--fasta", required=True, help="Input amino-acid FASTA file.")
    parser.add_argument("-o", "--output", required=True, help="Output TEA FASTA file.")
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Execution backend (default: auto -> CUDA if GPU available, else multi-threaded CPU).",
    )
    parser.add_argument("--gpus", default="0", help="CUDA GPU list: 0, all, or 0,1,... (default: 0).")
    parser.add_argument("--threads", type=int, default=0, help="CPU OpenMP threads (default: 0 = auto).")
    parser.add_argument("--budget", type=int, default=0, help="Packed token budget per batch (default: 0 = auto).")
    parser.add_argument("--no-confidence-headers", action="store_true", help="Omit |TH=...|TL=... FASTA headers.")
    parser.add_argument("--no-autotune", action="store_true", help="Skip cuBLASLt empirical autotuning (CUDA only).")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output file.")
    parser.add_argument(
        "--download-weights",
        action="store_true",
        help="Download and cache pre-exported cuTEA weights from HuggingFace and exit.",
    )
    parser.add_argument("--info", action="store_true", help="Print detected GPU/CPU capabilities and exit.")

    if argv is None:
        argv = sys.argv[1:]
    if "--info" in argv:
        print(f"cutea {__version__}")
        print(f"  CUDA GPUs detected: {cuda_device_count()}")
        print(f"  CPU OpenMP threads: {cpu_thread_count()}")
        return 0
    if "--download-weights" in argv:
        dest = None
        for i, tok in enumerate(argv):
            if tok.startswith("--weights="):
                dest = tok.split("=", 1)[1]
            elif tok == "--weights" and i + 1 < len(argv):
                dest = argv[i + 1]
        path = download_weights(dest=dest)
        print(path)
        return 0

    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    with Converter(
        weights=args.weights,
        device=args.device,
        gpus=args.gpus,
        budget=args.budget,
        threads=args.threads,
        autotune=not args.no_autotune,
    ) as conv:
        load_s = time.perf_counter() - t0
        print(f"cutea: {conv.backend_info}, load={load_s:.2f}s", file=sys.stderr)
        stats = conv.convert_fasta(
            args.fasta,
            args.output,
            confidence_headers=not args.no_confidence_headers,
            overwrite=args.overwrite,
        )

    print(
        f"Converted {stats['num_sequences']} sequences ({stats['num_residues']} residues) "
        f"in {stats['seconds']:.3f}s, excluding model load. ({stats['residues_per_sec']:.0f} res/s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
