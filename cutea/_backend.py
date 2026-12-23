"""Pure-stdlib ctypes interface to libcutea_cuda.so (GPU) and libcutea_cpu.so (CPU)."""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path

_LIB_DIR = Path(__file__).resolve().parent / "_lib"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"
_DEFAULT_WEIGHT_NAME = "cutea_esm2_650m_fp4.bin"

_LOADED: dict[str, ctypes.CDLL | None] = {}


def _configure_signatures(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.cutea_device_count.argtypes = []
    lib.cutea_device_count.restype = ctypes.c_int

    lib.cutea_create.argtypes = [
        ctypes.c_char_p,  # weights_path
        ctypes.c_char_p,  # device_spec
        ctypes.c_int,     # budget
        ctypes.c_int,     # num_threads
        ctypes.c_int,     # autotune
        ctypes.c_char_p,  # err_buf
        ctypes.c_int,     # err_buf_len
    ]
    lib.cutea_create.restype = ctypes.c_void_p

    lib.cutea_backend_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
    lib.cutea_backend_info.restype = None

    lib.cutea_convert_batch.argtypes = [
        ctypes.c_void_p,                  # handle
        ctypes.c_int,                     # n_seqs
        ctypes.POINTER(ctypes.c_char_p),  # seqs
        ctypes.POINTER(ctypes.c_int),     # lens
        ctypes.c_char_p,                  # out_buf
        ctypes.POINTER(ctypes.c_double),  # out_th
        ctypes.POINTER(ctypes.c_double),  # out_tl
        ctypes.c_char_p,                  # err_buf
        ctypes.c_int,                     # err_buf_len
    ]
    lib.cutea_convert_batch.restype = ctypes.c_int

    lib.cutea_convert_fasta.argtypes = [
        ctypes.c_void_p,                     # handle
        ctypes.c_char_p,                     # fasta_path
        ctypes.c_char_p,                     # output_path
        ctypes.c_int,                        # confidence_headers
        ctypes.c_int,                        # overwrite
        ctypes.POINTER(ctypes.c_int),        # out_n_seqs
        ctypes.POINTER(ctypes.c_longlong),   # out_n_residues
        ctypes.POINTER(ctypes.c_double),     # out_seconds
        ctypes.c_char_p,                     # err_buf
        ctypes.c_int,                        # err_buf_len
    ]
    lib.cutea_convert_fasta.restype = ctypes.c_int

    lib.cutea_destroy.argtypes = [ctypes.c_void_p]
    lib.cutea_destroy.restype = None
    return lib


def load_backend(kind: str) -> ctypes.CDLL:
    """Load 'cuda' or 'cpu' native shared library."""
    if kind not in ("cuda", "cpu"):
        raise ValueError(f"Unknown backend kind: {kind!r} (expected 'cuda' or 'cpu')")
    if kind in _LOADED:
        lib = _LOADED[kind]
        if lib is None:
            raise RuntimeError(f"cutea {kind} native library is not available")
        return lib

    so_path = _LIB_DIR / f"libcutea_{kind}{_EXT}"
    if not so_path.is_file():
        _LOADED[kind] = None
        raise RuntimeError(f"cutea {kind} library not found at {so_path}")
    try:
        lib = _configure_signatures(ctypes.CDLL(str(so_path)))
    except OSError as exc:
        _LOADED[kind] = None
        raise RuntimeError(f"Failed to load cutea {kind} library ({so_path}): {exc}") from exc
    _LOADED[kind] = lib
    return lib


def cuda_device_count() -> int:
    """Return number of usable CUDA GPUs, or 0 if CUDA library/driver/GPUs are unavailable."""
    try:
        lib = load_backend("cuda")
        return max(0, int(lib.cutea_device_count()))
    except RuntimeError:
        return 0


def has_cuda() -> bool:
    """Return True iff the CUDA backend is compiled AND at least one CUDA GPU is accessible."""
    return cuda_device_count() > 0


def cpu_thread_count() -> int:
    """Return maximum OpenMP threads available to the CPU backend."""
    try:
        lib = load_backend("cpu")
        return max(1, int(lib.cutea_device_count()))
    except RuntimeError:
        return os.cpu_count() or 1


def resolve_weights(weights: str | os.PathLike[str] | None = None) -> str:
    """Resolve exported cuTEA binary weights path."""
    if weights is not None:
        p = Path(weights).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"cuTEA weights file not found: {p}")
        return str(p)

    env_path = os.environ.get("CUTEA_WEIGHTS")
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return str(p)
        raise FileNotFoundError(f"CUTEA_WEIGHTS points to missing file: {p}")

    candidates = [
        Path.cwd() / "weights" / _DEFAULT_WEIGHT_NAME,
        Path.cwd() / _DEFAULT_WEIGHT_NAME,
        Path.home() / ".cache" / "cutea" / _DEFAULT_WEIGHT_NAME,
        Path(__file__).resolve().parent.parent / "weights" / _DEFAULT_WEIGHT_NAME,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        "Could not find cuTEA binary weights (.bin). Pass weights=/path/to/cutea_esm2_650m_fp4.bin, "
        "set CUTEA_WEIGHTS, or place the file at ~/.cache/cutea/cutea_esm2_650m_fp4.bin."
    )
