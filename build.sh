#!/usr/bin/env bash
# Build standalone cutea-bin (pure CUDA TEA converter).
# Usage:
#   bash build.sh                    # build for current GPU via nvidia-smi
#   bash build.sh --archs="80 89 90" # portable multi-arch build (A100, L40S/4090, H100/H200)
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
archs=""
out_bin="$here/cutea-bin"
for a in "$@"; do
  case "$a" in
    --archs=?*) archs="${a#--archs=}" ;;
    --out=?*) out_bin="${a#--out=}" ;;
    *) echo "unknown flag: $a" >&2; exit 1 ;;
  esac
done

# Locate nvcc if not on PATH (e.g. sciCORE EasyBuild CUDA modules)
if ! command -v nvcc >/dev/null 2>&1; then
  for d in /scicore/soft/easybuild/apps/CUDA/12.8.0 /scicore/soft/easybuild/apps/CUDA/12.6.0 /scicore/soft/easybuild/apps/CUDA/12.4.0 /usr/local/cuda; do
    if [ -x "$d/bin/nvcc" ]; then
      export PATH="$d/bin:$PATH"
      export LD_LIBRARY_PATH="$d/lib64:${LD_LIBRARY_PATH:-}"
      break
    fi
  done
fi
command -v nvcc >/dev/null 2>&1 || { echo "nvcc not found" >&2; exit 1; }

if [ -n "$archs" ]; then
  archflags=""
  last=""
  for a in $archs; do
    archflags+=" -gencode arch=compute_${a},code=sm_${a}"
    last="$a"
  done
  archflags+=" -gencode arch=compute_${last},code=compute_${last}"
else
  cc="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d '. ')"
  [ -n "$cc" ] || { echo "no GPU detected; pass --archs=\"80 89 90\"" >&2; exit 1; }
  archflags="-arch=sm_${cc}"
fi

ccbin=()
if [ -x /usr/bin/g++ ]; then
  ccbin=(-ccbin /usr/bin/g++)
fi

cuda_lib="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)/lib64"
rpath_flags=()
if [ -d "$cuda_lib" ]; then
  rpath_flags=(-Xlinker "-rpath,$cuda_lib")
fi

echo "Building $out_bin with $(nvcc --version | tail -n 1) ($archflags)..."
nvcc -O3 -std=c++17 "${ccbin[@]}" $archflags \
  -Xcompiler -pthread \
  "${rpath_flags[@]}" \
  --default-stream per-thread \
  --ptxas-options=-v \
  -I"$here/src" \
  "$here/src/cutea.cu" \
  -lcublasLt \
  -o "${out_bin}.building"
mv "${out_bin}.building" "$out_bin"
echo "Built $out_bin"
