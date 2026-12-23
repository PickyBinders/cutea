# cuTEA (`cutea`)

Zero-PyTorch, `pip`-installable pure CUDA + multi-threaded SIMD CPU inference for [TEA](https://github.com/PickyBinders/tea) (`tea_convert`) protein sequence conversion.

- **Zero runtime dependencies** (`dependencies = []` — pure Python stdlib + `ctypes`; no `torch`, `numpy`, `transformers`, `bitsandbytes`, or `biotite` required to install or run inference).
- **Automatic GPU / CPU fallback** (`device="auto"`): uses pure CUDA when a GPU is available and seamlessly falls back to the multi-threaded SIMD CPU backend when no GPU or CUDA driver is present.
- **CPU-only builds supported**: `pip install .` compiles `libcutea_cpu.so` always, and automatically compiles `libcutea_cuda.so` when `nvcc` is available (skip CUDA build with `CUTEA_NO_CUDA=1`).
- **One unified zero-flag precision mode** across GPU and CPU (`~99.0%` overall / `99.99–100%` confident-residue exact match vs PyTorch GPU).

## Installation

```bash
# Standard install (compiles CPU backend always + CUDA backend if nvcc is found)
pip install /path/to/cutea

# Offline / cluster install (no PyPI access)
pip install --no-build-isolation --no-deps /path/to/cutea

# Force CPU-only build (no nvcc required)
CUTEA_NO_CUDA=1 pip install /path/to/cutea

# Custom CUDA architectures (default: "80 89 90" for A100, L40S/4090, H100/H200 + PTX)
CUTEA_CUDA_ARCHS="80 89 90" pip install /path/to/cutea
```

### Exporting Weights (one-time, requires GPU + `[export]` deps)

```bash
python export_weights.py \
  --out weights/cutea_esm2_650m_fp4.bin \
  --calib-fasta /path/to/calibration.aa.fasta.gz --calib-n 64
```

You can point `cutea` to the weights via `--weights` / `weights=...`, `CUTEA_WEIGHTS=/path/to/cutea_esm2_650m_fp4.bin`, or `~/.cache/cutea/cutea_esm2_650m_fp4.bin`.

## Quick Start

### Python API (zero PyTorch required)

```python
import cutea

print("CUDA available:", cutea.has_cuda(), "CPU threads:", cutea.cpu_thread_count())

# Persistent converter (loads weights once; auto-selects CUDA if available, else multi-threaded CPU)
with cutea.Converter(weights="weights/cutea_esm2_650m_fp4.bin", device="auto") as conv:
    print(conv.backend_info)

    # In-memory sequence batch
    results = conv.convert_sequences(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ", "ACDEFGHIKLMNPQRSTVWY"])
    for r in results:
        print(r.sequence, f"TH={r.entropy:.3f}", f"TL={r.likelihood:.3f}")

    # FASTA-to-FASTA (mmap reader + atomic writer)
    stats = conv.convert_fasta("input.aa.fa", "output.tea.fa", overwrite=True)
    print(f"{stats['num_residues']:,} res in {stats['seconds']:.3f}s ({stats['residues_per_sec']:,.0f} res/s)")

# Explicit multi-threaded CPU execution
results = cutea.convert_sequences(
    ["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"],
    weights="weights/cutea_esm2_650m_fp4.bin",
    device="cpu",
    threads=16,
)
```

### Command-Line Interface (`cutea`)

```bash
# Auto-selects CUDA GPU if available, otherwise falls back to multi-threaded CPU
cutea --weights=weights/cutea_esm2_650m_fp4.bin -f input.aa.fa -o out.tea.fa

# Multi-GPU (length-balanced snake sharding across all visible GPUs)
cutea --weights=weights/cutea_esm2_650m_fp4.bin -f input.aa.fa -o out.tea.fa --gpus=all

# Force multi-threaded CPU (e.g. 16 threads)
cutea --weights=weights/cutea_esm2_650m_fp4.bin -f input.aa.fa -o out.tea.fa --device=cpu --threads=16

# Inspect detected hardware backends
cutea --info
```

## Architecture

`cutea` executes the exact `tea_convert` model (`facebook/esm2_t33_650M_UR50D` + `PickyBinders/tea` head + exact `tea_likelihood` Markov table) behind a shared C ABI (`src/cutea_api.h`):

- **CUDA Backend (`libcutea_cuda.so` / `src/cutea.cu`)**:
  - **Ampere & Ada (SM 8.0–8.9: A100, L40S, RTX 4090)**: Pure-PTX 4-stage W8A8 INT8 Tensor Core GEMM (`src/gemm_w8a8.cuh`) + warp-shuffle randomized-sign Walsh-Hadamard (**`DH256`**) + calibrated SmoothQuant (`α=0.50`, `CUTEA001` v2) + exact **FP32-score Varlen FlashAttention-2** (`src/flash_varlen.cuh`, `BK=48`, 120 regs, 0 spills, 4 blocks/SM).
  - **Hopper+ (SM ≥ 9.0: H100, H200, Blackwell)**: `cuBLASLt` WGMMA FP16 (FP32 acc) + exact `erff` GELU + exact **FP32-score Varlen FlashAttention-2**.
  - **Multi-GPU**: Snake-assigned length-balanced sharding (`--gpus=all` or `--gpus=0,1,...`), `mmap` + async double-buffered pinned H2D weight loader.
- **CPU Backend (`libcutea_cpu.so` / `src/cutea_cpu.cpp`)**:
  - Same `DH256` + SmoothQuant (`α=0.50`) W8A8 INT8 math (~650 MB quantized weights prepared in parallel across all cores at load time in `~0.65s`), zero external BLAS dependencies.
  - **Runtime SIMD dispatch** (portable single binary, no `-march=native` required):
    1. **AVX-512 VNNI** (`vpdpbusd`): Pre-packed `(N/64, K/4, 64, 4)` weight panels + `6×64` zero-spill outer-product microkernel (24 ZMM accumulators, 6 GPRs, zero spills, zero horizontal reductions), 16-wide exact minimax GELU, bit-exact 16-wide AVX-512 FWHT + quantizer, cache-contiguous transposed `K_T` 6-row AVX-512 FP32 attention, and persistent workspaces.
    2. **AVX2 + FMA**: Pre-packed `(N/16, K/4, 16, 4)` overflow-free `4×16` outer-product INT8 microkernel + 8-wide GELU + cache-contiguous AVX2 attention.
    3. **ARM64 NEON dotprod (`vdotq_s32`)** + portable C++17 OpenMP fallback.

## Verified Benchmarks & Parity

### GPU Benchmarks (vs PyTorch `tea_convert` eager)

Measured on **AFDB-2048** (2,048 chains, 288,619 residues) and **SCOPe40 2.08** (14,785 chains, 2,671,385 residues):

| GPU | Engine (auto) | AFDB-2048 (vs PyTorch) | SCOPe40 (vs PyTorch) | Throughput | Letter Match (AFDB / SCOPe40) | `TH` MAE |
|---|---|---:|---:|---:|---:|---:|
| **1× RTX 4090 24GB** | `int8-dh256` + `fp32-fa2` | **1.329 s** | — | **217k res/s** | **98.97%** | **0.00089** |
| **1× A100-SXM4-80GB** | `int8-dh256` + `fp32-fa2` | **1.533 s** (2.86× vs 4.388 s) | **14.099 s** (2.68× vs 37.769 s) | **189k res/s** | **98.97% / 98.95%** | **0.00098 / 0.00083** |
| **1× A100-SXM4-40GB** | `int8-dh256` + `fp32-fa2` | **1.64 s** (2.87× vs 4.71 s) | **15.0 s** (2.71× vs 40.70 s) | **178k res/s** | **98.97% / 98.95%** | **0.00098 / 0.00083** |
| **4× A100-SXM4-40GB** (`--gpus=all`) | `int8-dh256` + `fp32-fa2` | — | **~3.75 s** (~10.8×) | **~710k res/s** | **98.95%** | **0.00083** |
| **1× L40S 48GB** | `int8-dh256` + `fp32-fa2` | **~1.53 s** (~3.46× vs 5.29 s) | **~14.0 s** (~3.31× vs 46.41 s) | **~190k res/s** | **98.97% / 98.95%** | **0.00098 / 0.00083** |
| **1× H200 141GB** | `fp16-exact` + `fp32-fa2` | **~0.80 s** (~2.44× vs 1.95 s) | **~7.5 s** (~3.51× vs 26.34 s) | **~355k res/s** | **99.86% / 99.88%** | **0.00019 / 0.00011** |

### Multi-Threaded CPU Benchmarks (AMD EPYC 9554, 16 threads)

Measured on AFDB sequences (official `tea_convert` refuses CPU execution because `bitsandbytes` FP4 requires CUDA; PyTorch baselines below use dequantized `bfloat16`/`float32` ESM2-650M + TEA head on the exact same 16 cores):

| Engine (16 CPU threads) | Throughput | Latency / Protein | Speedup vs PyTorch BF16 | Speedup vs PyTorch FP32 | Match vs PyTorch GPU (All / `p₁ ≥ 0.70`) |
|---|---:|---:|---:|---:|---:|
| **cuTEA CPU (`avx512-vnni`)** | **2,709–2,741 res/s** | **45.4 ms** (87.6 ms @ N=1) | **9.4–9.5×** | **20.6–20.8×** | **99.04% / 100.00%** (0/6,454 diffs) |
| **cuTEA CPU (`avx2+fma`)** | **1,037.8 res/s** | **118.6 ms** | **3.59×** | **7.89×** | **98.87% / 100.00%** (0/6,454 diffs) |
| PyTorch CPU (`bfloat16`) | 289.3 res/s | 429.3 ms | 1.00× | 2.20× | reference |
| PyTorch CPU (`float32`) | 131.5 res/s | 944.6 ms | 0.45× | 1.00× | reference |

Thread scaling (`avx512-vnni`, 16 AFDB chains / 1,987 res): **1 thread = `181.2 res/s`** → **4 threads = `731.6 res/s`** (`4.04×`) → **8 threads = `1,435.5 res/s`** (`7.92×`, 99.0% eff.) → **16 threads = `2,670.2 res/s`** (**`14.74×`**, 92.1% parallel efficiency).

### Confidence-Stratified Parity Proof (`int8-dh256` + `fp32-fa2`)

Virtually all of the ~1.0% residue differences occur on high-entropy coin-flip ties (median `p₁ − p₂ = 0.032` AFDB / `0.049` SCOPe40), where **95.3–95.6%** of differences pick PyTorch's exact #2 runner-up (**99.95% top-2 match** overall; sequence `TH` Pearson `r = 0.9990–0.9997`):

| Confidence Slice | AFDB-2048 (% of res) | AFDB Exact Match | SCOPe40 (% of res) | SCOPe40 Exact Match |
|---|---:|---:|---:|---:|
| `p₁ ≥ 0.90` | 66.3% (191k) | **99.9984%** (3 diffs) | 74.2% (1.98M) | **99.9930%** (138 diffs) |
| `p₁ ≥ 0.70` | 81.6% (235k) | **99.9873%** (30 diffs) | 87.8% (2.35M) | **99.9834%** (390 diffs) |
| `H_i < 0.20` | 72.9% (210k) | **99.9952%** | 82.0% (2.19M) | **99.9892%** |
| `p₁ ≥ 0.50` | 92.6% (267k) | **99.7360%** | 96.5% (2.58M) | **99.5748%** |
| `p₁ < 0.50` (ambiguous) | 7.4% (21k) | 89.32% (**99.36%** top-2) | 3.5% (93k) | 81.83% (**98.85%** top-2) |
| **All residues** | 100% (288.6k) | **98.97%** (**99.95%** top-2) | 100% (2.67M) | **98.95%** (**99.95%** top-2) |

## Package & Source Layout

- `pyproject.toml`, `setup.py`, `MANIFEST.in`: Zero-dependency `pip` package build (compiles `libcutea_cpu.so` always and `libcutea_cuda.so` when `nvcc` is present; tags wheel `py3-none-<plat>`).
- `cutea/__init__.py`, `cutea/_backend.py`, `cutea/cli.py`: Pure-stdlib `ctypes` Python API (`Converter`, `TeaResult`, `convert_sequences`, `convert_fasta`, `has_cuda`) and `cutea` CLI.
- `src/cutea_api.h`, `src/cutea_common.h`: Shared C ABI and C++17 host utilities (header validation, `mmap`, token tables, FASTA I/O).
- `src/cutea.cu`, `src/gemm_w8a8.cuh`, `src/flash_varlen.cuh`: Pure CUDA multi-GPU backend (also compiles as standalone binary via `build.sh`).
- `src/cutea_cpu.cpp`: Pure C++17 + OpenMP SIMD CPU backend (`AVX-512 VNNI`, `AVX2 + FMA`, `ARM64 NEON dotprod`, portable fallback).
- `src/tea_likelihood.h`: Embedded exact 20×20 `tea_likelihood` Markov table.
- `export_weights.py`: Exports ESM2-650M + TEA head + calibrated SmoothQuant scales (`v2`).
- `test_package.py`, `benchmark_and_verify.py`, `verify_confidence_parity.py`: Verification & benchmarking suites.
