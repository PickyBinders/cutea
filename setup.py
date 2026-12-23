"""Build script for cutea: compiles libcutea_cpu.so (always) and libcutea_cuda.so (when nvcc is available)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, find_packages, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel  # type: ignore[no-redef]
    except ImportError:
        _bdist_wheel = None

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
PKG_LIB_DIR = ROOT / "cutea" / "_lib"

CUDA_SEARCH_DIRS = (
    "/scicore/soft/easybuild/apps/CUDA/12.8.0",
    "/scicore/soft/easybuild/apps/CUDA/12.6.0",
    "/scicore/soft/easybuild/apps/CUDA/12.4.0",
    "/usr/local/cuda",
)


def _find_nvcc() -> Path | None:
    if os.environ.get("CUTEA_NO_CUDA", "").strip().lower() in ("1", "true", "yes"):
        return None
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        cand = Path(cuda_home) / "bin" / "nvcc"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    for d in CUDA_SEARCH_DIRS:
        cand = Path(d) / "bin" / "nvcc"
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _shared_ext() -> str:
    return ".dylib" if platform.system() == "Darwin" else ".so"


def _find_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx:
        return env_cxx
    for cand in ("/usr/bin/g++", "g++", "clang++", "c++"):
        path = shutil.which(cand) if "/" not in cand else (cand if os.access(cand, os.X_OK) else None)
        if path:
            return path
    raise RuntimeError("No C++17 compiler (g++/clang++) found to build cutea CPU backend.")


def _compile_cpu(out_dir: Path) -> Path:
    cxx = _find_cxx()
    ext = _shared_ext()
    out_path = out_dir / f"libcutea_cpu{ext}"
    tmp_path = out_dir / f"libcutea_cpu{ext}.building"
    shared_flag = "-dynamiclib" if platform.system() == "Darwin" else "-shared"

    base_cmd = [
        cxx,
        "-O3",
        "-std=c++17",
        "-fPIC",
        shared_flag,
        f"-I{SRC_DIR}",
        str(SRC_DIR / "cutea_cpu.cpp"),
        "-lm",
        "-o",
        str(tmp_path),
    ]
    # Prefer OpenMP for multi-core CPU inference; fall back cleanly if compiler lacks OpenMP (e.g. Apple Clang).
    omp_cmd = base_cmd[:5] + ["-fopenmp"] + base_cmd[5:]
    try:
        print(f"[cutea] Building CPU backend: {' '.join(omp_cmd)}")
        subprocess.run(omp_cmd, check=True)
    except subprocess.CalledProcessError:
        print("[cutea] OpenMP compilation failed; retrying without -fopenmp (single-threaded fallback).")
        subprocess.run(base_cmd, check=True)
    tmp_path.replace(out_path)
    return out_path


def _compile_cuda(out_dir: Path) -> Path | None:
    nvcc = _find_nvcc()
    if nvcc is None:
        print("[cutea] nvcc not found (or CUTEA_NO_CUDA=1) — building CPU-only package.")
        return None
    if platform.system() == "Darwin":
        return None

    out_path = out_dir / "libcutea_cuda.so"
    tmp_path = out_dir / "libcutea_cuda.so.building"

    archs = os.environ.get("CUTEA_CUDA_ARCHS", "80 89 90").split()
    arch_flags: list[str] = []
    for a in archs:
        arch_flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
    if archs:
        arch_flags += ["-gencode", f"arch=compute_{archs[-1]},code=compute_{archs[-1]}"]

    cmd = [str(nvcc), "-DCUTEA_BUILD_SHARED", "-O3", "-std=c++17"]
    if Path("/usr/bin/g++").is_file():
        cmd += ["-ccbin", "/usr/bin/g++"]
    cmd += arch_flags
    cmd += ["-Xcompiler", "-fPIC", "-Xcompiler", "-pthread", "--shared", "--default-stream", "per-thread"]

    cuda_lib = nvcc.parent.parent / "lib64"
    if cuda_lib.is_dir():
        cmd += ["-Xlinker", f"-rpath,{cuda_lib}"]

    cmd += [f"-I{SRC_DIR}", str(SRC_DIR / "cutea.cu"), "-lcublasLt", "-o", str(tmp_path)]
    print(f"[cutea] Building CUDA backend: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    tmp_path.replace(out_path)
    return out_path


class BinaryDistribution(Distribution):
    """Ensure built wheels are marked platform-specific (since we bundle native .so libraries)."""

    def has_ext_modules(self) -> bool:
        return True


class BuildPyWithNative(_build_py):
    def run(self) -> None:
        PKG_LIB_DIR.mkdir(parents=True, exist_ok=True)
        cpu_so = _compile_cpu(PKG_LIB_DIR)
        cuda_so = _compile_cuda(PKG_LIB_DIR)

        super().run()

        if self.build_lib:
            build_lib_dir = Path(self.build_lib) / "cutea" / "_lib"
            build_lib_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cpu_so, build_lib_dir / cpu_so.name)
            if cuda_so is not None and cuda_so.is_file():
                shutil.copy2(cuda_so, build_lib_dir / cuda_so.name)


_cmdclass: dict[str, type] = {"build_py": BuildPyWithNative}
if _bdist_wheel is not None:

    class BdistWheelPy3None(_bdist_wheel):
        """Native libs use ctypes C ABI, so one wheel supports every Python 3.9+ interpreter."""

        def get_tag(self) -> tuple[str, str, str]:
            _, _, plat = super().get_tag()
            return ("py3", "none", plat)

    _cmdclass["bdist_wheel"] = BdistWheelPy3None


setup(
    packages=find_packages(include=["cutea", "cutea.*"]),
    package_data={"cutea": ["_lib/*.so", "_lib/*.dylib"]},
    include_package_data=True,
    cmdclass=_cmdclass,
    distclass=BinaryDistribution,
)
