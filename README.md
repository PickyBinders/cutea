# cuTEA

**Fast, zero-PyTorch CUDA & SIMD CPU inference for [TEA](https://github.com/PickyBinders/tea) protein sequence conversion.**

- **Zero runtime dependencies** — pure Python stdlib + `ctypes` (no `torch`, `numpy`, or `transformers`).
- **Automatic GPU / CPU fallback** — runs custom CUDA kernels when a GPU is available, or falls back transparently to multi-threaded SIMD CPU (`AVX-512 VNNI`, `AVX2`, `ARM NEON`).
- **Validated parity** — `~99.0%` overall exact match and `99.99–100%` exact match on confident residues (`p₁ ≥ 0.70`) vs PyTorch `tea_convert`.

---

## Performance

| GPU (1× RTX 4090) | CPU (16-core AMD EPYC 9554) |
| :---: | :---: |
| ![cuTEA GPU scaling vs PyTorch TEA](assets/benchmark_gpu.png) | ![cuTEA CPU scaling vs PyTorch CPU](assets/benchmark_cpu.png) |

*Uniform-length per-protein conversion time (log–log). Official `tea_convert` requires CUDA; CPU baselines use dequantized PyTorch ESM2-650M + TEA head on the same 16 cores. On variable-length FASTAs (where cuTEA packs sequences without padding), CPU throughput reaches **2,740 res/s** (**9.5×** vs PyTorch BF16, **20.8×** vs FP32).*

### Hardware Summary

| Hardware | Throughput | Speedup vs PyTorch | Overall / Confident Match |
|---|---:|---:|---:|
| **1× H200** (`fp16-exact`) | ~355k res/s | **2.4–3.5×** | 99.87% / **100.0%** |
| **1× RTX 4090** (`int8-dh256`) | **217k res/s** | **2.2–3.7×** | 98.97% / **99.99%** |
| **1× A100-80GB** (`int8-dh256`) | **189k res/s** | **2.7–2.9×** | 98.96% / **99.99%** |
| **4× A100-40GB** (`--gpus=all`) | **~710k res/s** | **~10.8×** | 98.95% / **99.98%** |
| **16-core EPYC 9554** (`avx512-vnni`) | **2,740 res/s** | **9.5×** BF16 / **20.8×** FP32 | 99.04% / **100.0%** |

---

## Installation

```bash
# Builds the CPU backend always, plus the CUDA backend if nvcc is available
pip install git+https://github.com/PickyBinders/cutea.git

# CPU-only build (no CUDA toolkit required)
CUTEA_NO_CUDA=1 pip install git+https://github.com/PickyBinders/cutea.git
```

Pre-exported calibrated weights (`1.25 GiB`) are downloaded automatically on first run from [PickyBinders/cutea](https://huggingface.co/PickyBinders/cutea) into `~/.cache/cutea/` (SHA-256 verified). On offline compute nodes, pre-fetch once on a login node with `cutea --download-weights`, or point `CUTEA_WEIGHTS` to a local `.bin` file.

---

## Usage

### CLI

```bash
# Auto-downloads weights on first run; uses CUDA GPU if available, else multi-threaded CPU
cutea -f input.aa.fa -o output.tea.fa

# Multi-GPU (length-balanced sharding across all visible GPUs)
cutea -f input.aa.fa -o output.tea.fa --gpus=all

# Explicit CPU execution
cutea -f input.aa.fa -o output.tea.fa --device=cpu --threads=16

# Pre-download weights or inspect detected backends
cutea --download-weights
cutea --info
```

### Python

```python
import cutea

with cutea.Converter() as conv:
    # In-memory sequences
    for r in conv.convert_sequences(["MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"]):
        print(r.sequence, f"TH={r.entropy:.3f}", f"TL={r.likelihood:.3f}")

    # FASTA-to-FASTA
    stats = conv.convert_fasta("input.aa.fa", "output.tea.fa", overwrite=True)
    print(f"{stats['residues_per_sec']:,.0f} res/s")
```

---

<details>
<summary><b>Confidence-Stratified Parity Details (AFDB-2048 &amp; SCOPe40)</b></summary>

<br>

Nearly all of the ~1.0% residue differences under `int8-dh256` occur on high-entropy coin-flip ties (median `p₁ − p₂ = 0.032–0.049`), where **95.3–95.6%** of differences pick PyTorch's exact #2 runner-up (**99.95% top-2 match** overall; sequence `TH` Pearson `r = 0.9990–0.9997`, `TH` MAE `0.0008–0.0010`).

| Confidence Slice | AFDB-2048 (% res) | AFDB Exact Match | SCOPe40 (% res) | SCOPe40 Exact Match |
|---|---:|---:|---:|---:|
| `p₁ ≥ 0.90` | 66.3% (191k) | **99.9984%** (3 diffs) | 74.2% (1.98M) | **99.9930%** (138 diffs) |
| `p₁ ≥ 0.70` | 81.6% (235k) | **99.9873%** (30 diffs) | 87.8% (2.35M) | **99.9834%** (390 diffs) |
| `H_i < 0.20` | 72.9% (210k) | **99.9952%** | 82.0% (2.19M) | **99.9892%** |
| `p₁ ≥ 0.50` | 92.6% (267k) | **99.7360%** | 96.5% (2.58M) | **99.5748%** |
| `p₁ < 0.50` | 7.4% (21k) | 89.32% (**99.36%** top-2) | 3.5% (93k) | 81.83% (**98.85%** top-2) |
| **All residues** | 100% (288.6k) | **98.97%** (**99.95%** top-2) | 100% (2.67M) | **98.95%** (**99.95%** top-2) |

</details>

<details>
<summary><b>Architecture &amp; Build Options</b></summary>

<br>

`cutea` executes `facebook/esm2_t33_650M_UR50D` + `PickyBinders/tea` + exact `tea_likelihood` Markov scoring behind a shared C ABI (`src/cutea_api.h`):

- **CUDA (`src/cutea.cu`)**:
  - **Ampere / Ada (SM 8.0–8.9)**: 4-stage pure-PTX W8A8 INT8 Tensor Core GEMM (`src/gemm_w8a8.cuh`) + randomized Walsh–Hadamard (`DH256`) + SmoothQuant (`α = 0.50`) + exact FP32-score Varlen FlashAttention-2 (`src/flash_varlen.cuh`).
  - **Hopper+ (SM ≥ 9.0)**: `cuBLASLt` FP16 WGMMA (FP32 accumulation) + exact `erff` GELU + FP32-score Varlen FlashAttention-2.
  - **Multi-GPU**: Snake length-balanced sharding, `mmap` + async double-buffered pinned H2D weight loader.
- **CPU (`src/cutea_cpu.cpp`)**:
  - Single portable binary with runtime SIMD dispatch: **AVX-512 VNNI** (`6×64` zero-spill outer-product `vpdpbusd` microkernel, `14.7×` scaling 1→16 cores), **AVX2 + FMA** (`4×16`), **ARM64 NEON dotprod**, and portable C++17 OpenMP fallback.
  - Zero external BLAS dependencies; weights unpack and pre-pack in parallel at load time (~0.65 s).
- **Build & weight environment variables**:
  - `CUTEA_NO_CUDA=1` — skip CUDA compilation.
  - `CUTEA_CUDA_ARCHS="80 89 90"` — customize target SM architectures (default: Ampere, Ada, Hopper + PTX).
  - `CUTEA_WEIGHTS` / `CUTEA_CACHE_DIR` / `CUTEA_OFFLINE=1` — override weight path, cache directory, or disable auto-download.
  - Offline / cluster install: `pip install --no-build-isolation --no-deps .`
- **Re-exporting weights from scratch** (requires PyTorch + `transformers`; `--calib-fasta` accepts any protein `.fa`/`.fasta.gz` with ≥64 diverse sequences):
  ```bash
  python export_weights.py --out weights/cutea_esm2_650m_fp4.bin \
    --calib-fasta any_proteins.fasta.gz --calib-n 64
  ```

</details>
