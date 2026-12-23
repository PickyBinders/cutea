"""cuTEA: Zero-PyTorch pure CUDA & multi-threaded SIMD CPU inference for TEA protein sequences."""

from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import Sequence

from ._backend import (
    DEFAULT_WEIGHT_REPO,
    DEFAULT_WEIGHT_URL,
    cpu_thread_count,
    cuda_device_count,
    download_weights,
    has_cuda,
    load_backend,
    resolve_weights,
)

__version__ = "0.1.0"
__all__ = [
    "__version__",
    "DEFAULT_WEIGHT_REPO",
    "DEFAULT_WEIGHT_URL",
    "Converter",
    "TeaResult",
    "has_cuda",
    "cuda_device_count",
    "cpu_thread_count",
    "download_weights",
    "resolve_weights",
    "convert_sequences",
    "convert_fasta",
]


@dataclass(frozen=True)
class TeaResult:
    """TEA conversion output for one amino-acid sequence."""

    sequence: str
    entropy: float | None = None
    likelihood: float | None = None


class Converter:
    """Persistent TEA sequence converter backed by pure CUDA or multi-threaded SIMD CPU.

    Loads weights once on creation and reuses them across repeated ``convert_sequences``
    and ``convert_fasta`` calls. Requires zero PyTorch or NumPy runtime dependencies.
    """

    def __init__(
        self,
        weights: str | os.PathLike[str] | None = None,
        *,
        device: str = "auto",
        gpus: str = "0",
        budget: int = 0,
        threads: int = 0,
        autotune: bool = True,
    ) -> None:
        self._handle: int | None = None
        self._lib: ctypes.CDLL | None = None

        dev = device.strip().lower()
        if dev == "auto":
            chosen = "cuda" if has_cuda() else "cpu"
        elif dev in ("cuda", "gpu"):
            chosen = "cuda"
        elif dev == "cpu":
            chosen = "cpu"
        else:
            raise ValueError(f"Unsupported device={device!r}; expected 'auto', 'cuda', or 'cpu'.")

        weights_path = resolve_weights(weights)
        lib = load_backend(chosen)

        err = ctypes.create_string_buffer(1024)
        handle = lib.cutea_create(
            weights_path.encode("utf-8"),
            gpus.encode("utf-8"),
            int(budget),
            int(threads),
            1 if autotune else 0,
            err,
            len(err),
        )
        if not handle:
            msg = err.value.decode("utf-8", errors="replace") or "cutea_create failed"
            raise RuntimeError(msg)

        self._backend = chosen
        self._lib = lib
        self._handle = int(handle)
        self._weights_path = weights_path

    @property
    def backend(self) -> str:
        """Active backend: ``'cuda'`` or ``'cpu'``."""
        return self._backend

    @property
    def weights_path(self) -> str:
        return self._weights_path

    @property
    def backend_info(self) -> str:
        """Human-readable summary of active hardware, SIMD/SM tier, and batch budget."""
        self._check_open()
        buf = ctypes.create_string_buffer(256)
        assert self._lib is not None
        self._lib.cutea_backend_info(ctypes.c_void_p(self._handle), buf, len(buf))
        return buf.value.decode("utf-8", errors="replace")

    def _check_open(self) -> None:
        if not self._handle or self._lib is None:
            raise RuntimeError("Converter has been closed.")

    def convert_sequences(
        self,
        sequences: Sequence[str],
        *,
        compute_confidence: bool = True,
    ) -> list[TeaResult]:
        """Convert an in-memory sequence list to TEA strings (and optional TH/TL confidence scores)."""
        self._check_open()
        n = len(sequences)
        if n == 0:
            return []

        encoded = [s.strip().encode("ascii") for s in sequences]
        lens_list = [len(b) for b in encoded]
        if any(L <= 0 for L in lens_list):
            raise ValueError("All input amino-acid sequences must be nonempty.")
        total_res = sum(lens_list)

        seq_arr = (ctypes.c_char_p * n)(*encoded)
        len_arr = (ctypes.c_int * n)(*lens_list)
        out_buf = ctypes.create_string_buffer(total_res + 1)

        if compute_confidence:
            th_arr = (ctypes.c_double * n)()
            tl_arr = (ctypes.c_double * n)()
            th_ptr: ctypes.POINTER(ctypes.c_double) | None = th_arr
            tl_ptr: ctypes.POINTER(ctypes.c_double) | None = tl_arr
        else:
            th_arr = tl_arr = None
            th_ptr = tl_ptr = None

        err = ctypes.create_string_buffer(1024)
        assert self._lib is not None
        rc = self._lib.cutea_convert_batch(
            ctypes.c_void_p(self._handle),
            n,
            seq_arr,
            len_arr,
            out_buf,
            th_ptr,
            tl_ptr,
            err,
            len(err),
        )
        if rc != 0:
            msg = err.value.decode("utf-8", errors="replace") or "cutea_convert_batch failed"
            raise RuntimeError(msg)

        raw = out_buf.raw[:total_res].decode("ascii")
        results: list[TeaResult] = []
        off = 0
        for i, L in enumerate(lens_list):
            tea_seq = raw[off : off + L]
            off += L
            if compute_confidence and th_arr is not None and tl_arr is not None:
                results.append(TeaResult(tea_seq, float(th_arr[i]), float(tl_arr[i])))
            else:
                results.append(TeaResult(tea_seq, None, None))
        return results

    def convert_fasta(
        self,
        fasta_path: str | os.PathLike[str],
        output_path: str | os.PathLike[str],
        *,
        confidence_headers: bool = True,
        overwrite: bool = False,
    ) -> dict[str, int | float | str]:
        """Convert an amino-acid FASTA file to a TEA FASTA file atomically."""
        self._check_open()
        n_seqs = ctypes.c_int(0)
        n_res = ctypes.c_longlong(0)
        seconds = ctypes.c_double(0.0)
        err = ctypes.create_string_buffer(1024)

        assert self._lib is not None
        rc = self._lib.cutea_convert_fasta(
            ctypes.c_void_p(self._handle),
            os.fspath(fasta_path).encode("utf-8"),
            os.fspath(output_path).encode("utf-8"),
            1 if confidence_headers else 0,
            1 if overwrite else 0,
            ctypes.byref(n_seqs),
            ctypes.byref(n_res),
            ctypes.byref(seconds),
            err,
            len(err),
        )
        if rc != 0:
            msg = err.value.decode("utf-8", errors="replace") or "cutea_convert_fasta failed"
            raise RuntimeError(msg)

        sec = float(seconds.value)
        res = int(n_res.value)
        return {
            "backend": self._backend,
            "num_sequences": int(n_seqs.value),
            "num_residues": res,
            "seconds": sec,
            "residues_per_sec": (res / sec) if sec > 0.0 else 0.0,
        }

    def close(self) -> None:
        if self._handle and self._lib is not None:
            self._lib.cutea_destroy(ctypes.c_void_p(self._handle))
            self._handle = None
            self._lib = None

    def __enter__(self) -> Converter:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def convert_sequences(
    sequences: Sequence[str],
    *,
    weights: str | os.PathLike[str] | None = None,
    device: str = "auto",
    gpus: str = "0",
    budget: int = 0,
    threads: int = 0,
    autotune: bool = True,
    compute_confidence: bool = True,
) -> list[TeaResult]:
    """One-shot helper to convert amino-acid sequences without manually managing a Converter."""
    with Converter(
        weights=weights,
        device=device,
        gpus=gpus,
        budget=budget,
        threads=threads,
        autotune=autotune,
    ) as conv:
        return conv.convert_sequences(sequences, compute_confidence=compute_confidence)


def convert_fasta(
    fasta_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    weights: str | os.PathLike[str] | None = None,
    device: str = "auto",
    gpus: str = "0",
    budget: int = 0,
    threads: int = 0,
    autotune: bool = True,
    confidence_headers: bool = True,
    overwrite: bool = False,
) -> dict[str, int | float | str]:
    """One-shot helper to convert a FASTA file to TEA FASTA."""
    with Converter(
        weights=weights,
        device=device,
        gpus=gpus,
        budget=budget,
        threads=threads,
        autotune=autotune,
    ) as conv:
        return conv.convert_fasta(
            fasta_path,
            output_path,
            confidence_headers=confidence_headers,
            overwrite=overwrite,
        )
