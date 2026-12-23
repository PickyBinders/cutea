"""Pure-stdlib ctypes interface and HuggingFace weight auto-downloader for cuTEA."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

_LIB_DIR = Path(__file__).resolve().parent / "_lib"
_EXT = ".dylib" if platform.system() == "Darwin" else ".so"

DEFAULT_WEIGHT_NAME = "cutea_esm2_650m_fp4.bin"
DEFAULT_WEIGHT_REPO = "PickyBinders/cutea"
DEFAULT_WEIGHT_URL = (
    f"https://huggingface.co/{DEFAULT_WEIGHT_REPO}/resolve/main/{DEFAULT_WEIGHT_NAME}"
)
DEFAULT_WEIGHT_SHA256 = (
    "70fd1012ce42c87e4387b3b111fa5b23da9e66493c57ddcf76b84244f6bfa134"
)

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


def cache_dir() -> Path:
    """Return the cuTEA cache directory (respects CUTEA_CACHE_DIR / XDG_CACHE_HOME)."""
    custom = os.environ.get("CUTEA_CACHE_DIR")
    if custom:
        return Path(custom).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg).expanduser() / "cutea"
    return Path.home() / ".cache" / "cutea"


def download_weights(
    dest: str | os.PathLike[str] | None = None,
    *,
    url: str | None = None,
    sha256: str | None = None,
    force: bool = False,
    quiet: bool = False,
) -> str:
    """Download pre-exported cuTEA weights from HuggingFace using only Python stdlib.

    Streams atomically to a temporary file, verifies SHA-256 integrity, and renames
    into place so partial downloads are never left behind.
    """
    target = Path(dest).expanduser() if dest is not None else (cache_dir() / DEFAULT_WEIGHT_NAME)
    if target.is_file() and not force:
        return str(target)

    env_url = os.environ.get("CUTEA_WEIGHTS_URL")
    download_url = url or env_url or DEFAULT_WEIGHT_URL
    expected_sha = sha256 if sha256 is not None else (
        DEFAULT_WEIGHT_SHA256 if download_url == DEFAULT_WEIGHT_URL else None
    )

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.part.{os.getpid()}")

    headers = {"User-Agent": "cutea/0.1.0"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token and "huggingface.co" in download_url:
        headers["Authorization"] = f"Bearer {hf_token.strip()}"

    if not quiet:
        print(f"cutea: downloading weights from {download_url}", file=sys.stderr, flush=True)

    req = urllib.request.Request(download_url, headers=headers)
    hasher = hashlib.sha256()
    downloaded = 0
    t0 = time.monotonic()
    last_report = t0
    is_tty = sys.stderr.isatty()

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            total_hdr = resp.headers.get("Content-Length")
            total_bytes = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
            with tmp_path.open("wb") as fh:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if not quiet and (now - last_report >= 0.5):
                        elapsed = max(now - t0, 1e-6)
                        mb_s = downloaded / (1024 * 1024) / elapsed
                        if total_bytes > 0:
                            pct = 100.0 * downloaded / total_bytes
                            msg = (
                                f"cutea: {pct:5.1f}% "
                                f"({downloaded / (1024**2):.0f}/{total_bytes / (1024**2):.0f} MiB, "
                                f"{mb_s:.1f} MiB/s)"
                            )
                        else:
                            msg = f"cutea: {downloaded / (1024**2):.0f} MiB ({mb_s:.1f} MiB/s)"
                        end = "\r" if is_tty else "\n"
                        print(msg, end=end, file=sys.stderr, flush=True)
                        last_report = now

        digest = hasher.hexdigest()
        if expected_sha and digest.lower() != expected_sha.lower():
            raise RuntimeError(
                f"SHA-256 mismatch for downloaded weights ({download_url}): "
                f"expected {expected_sha}, got {digest}"
            )

        os.replace(tmp_path, target)
        if not quiet:
            elapsed = max(time.monotonic() - t0, 1e-6)
            mb = downloaded / (1024 * 1024)
            prefix = "\n" if is_tty and last_report > t0 else ""
            print(
                f"{prefix}cutea: saved {target} ({mb:.1f} MiB in {elapsed:.1f}s, sha256={digest[:12]}...)",
                file=sys.stderr,
                flush=True,
            )
        return str(target)
    except Exception as exc:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        if isinstance(exc, urllib.error.URLError):
            raise RuntimeError(
                f"Failed to download cuTEA weights from {download_url}: {exc}. "
                "If running on an offline compute node, run `cutea --download-weights` on a node "
                "with internet access or pass --weights / CUTEA_WEIGHTS."
            ) from exc
        raise


def resolve_weights(
    weights: str | os.PathLike[str] | None = None,
    *,
    auto_download: bool = True,
) -> str:
    """Resolve exported cuTEA binary weights path, auto-downloading from HuggingFace if missing."""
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
        Path.cwd() / "weights" / DEFAULT_WEIGHT_NAME,
        Path.cwd() / DEFAULT_WEIGHT_NAME,
        cache_dir() / DEFAULT_WEIGHT_NAME,
        Path(__file__).resolve().parent.parent / "weights" / DEFAULT_WEIGHT_NAME,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)

    offline = os.environ.get("CUTEA_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    if auto_download and not offline:
        return download_weights()

    raise FileNotFoundError(
        f"Could not find {DEFAULT_WEIGHT_NAME}. Run `cutea --download-weights`, pass "
        f"weights=/path/to/{DEFAULT_WEIGHT_NAME}, or set CUTEA_WEIGHTS."
    )
