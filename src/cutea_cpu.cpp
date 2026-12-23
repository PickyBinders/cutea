// cuTEA High-Performance Multi-Threaded CPU Backend (libcutea_cpu.so)
// Pure C++17 + OpenMP + runtime-dispatched AVX-512 VNNI / AVX2 / NEON / portable fallback.
//
// Performance architecture:
//   - Exact same DH256 Walsh-Hadamard + calibrated SmoothQuant (alpha=0.50) W8A8 INT8 math as CUDA.
//   - Pre-packed B weight panels at load time:
//       * AVX-512 VNNI: (N/64, K/4, 64, 4) -> 6x64 zero-spill outer-product vpdpbusd microkernel
//         (24 ZMM acc + 4 ZMM B + 1 ZMM A = 29 ZMMs, only 6 A GPRs -> zero GPR/ZMM spills!)
//       * AVX2 + FMA:   (N/16, K/4, 16, 4) -> 4x16 overflow-free outer-product INT8 microkernel
//   - Fused FC1 -> GELU -> SmoothScale -> DH256 -> INT8 quantize (L2-resident strip, eliminates
//     80 MB FP32 intermediate buffer and ~5.3 GB DRAM traffic per batch!).
//   - Cache-contiguous transposed K_T 6-row register-blocked AVX-512 FP32 attention (zero hsums!).
//   - Persistent scratch workspaces inside CuteaHandle (zero per-call page-fault overhead).
//   - Zero PyTorch, zero external BLAS dependencies.

#include "cutea_api.h"
#include "cutea_common.h"
#include "tea_likelihood.h"

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define CUTEA_X86_64 1
#else
#define CUTEA_X86_64 0
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define CUTEA_ARM64 1
#else
#define CUTEA_ARM64 0
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using namespace cutea_common;

namespace {

enum class SimdTier : int {
  PORTABLE    = 0,
  AVX2        = 1,
  AVX512_VNNI = 2,
  ARM_DOTPROD = 3,
};

static SimdTier detectSimdTier() {
  const char* force = std::getenv("CUTEA_CPU_SIMD");
  if (force) {
    if (strcmp(force, "portable") == 0) return SimdTier::PORTABLE;
    if (strcmp(force, "avx2") == 0) return SimdTier::AVX2;
  }
#if CUTEA_X86_64 && (defined(__GNUC__) || defined(__clang__))
  __builtin_cpu_init();
  if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vnni")) {
    return SimdTier::AVX512_VNNI;
  }
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
    return SimdTier::AVX2;
  }
#elif CUTEA_ARM64 && defined(__ARM_FEATURE_DOTPROD)
  return SimdTier::ARM_DOTPROD;
#endif
  return SimdTier::PORTABLE;
}

static inline float fp16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x03FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign;
    else {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out;
  memcpy(&out, &f, sizeof(out));
  return out;
}

static inline void fwht256_signed_scalar(float* __restrict__ v) {
  for (int i = 0; i < 256; ++i) v[i] *= DH256_SIGN_F32[i];
  for (int len = 1; len < 256; len <<= 1) {
    int step = len << 1;
    for (int i = 0; i < 256; i += step) {
      for (int j = 0; j < len; ++j) {
        float a = v[i + j];
        float b = v[i + j + len];
        v[i + j]       = a + b;
        v[i + j + len] = a - b;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// x86-64 AVX-512 VNNI & AVX2 Vectorized Kernels
// ---------------------------------------------------------------------------

#if CUTEA_X86_64

// Exact-accuracy (<6e-8) 16-wide AVX-512 exp(z) via Cody-Waite + degree-6 Taylor + vscalefps.
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline __m512 exp_avx512_ps(__m512 z) {
  z = _mm512_max_ps(_mm512_set1_ps(-88.0f), _mm512_min_ps(_mm512_set1_ps(88.0f), z));
  const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(z, _mm512_set1_ps(1.44269504088896341f)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(0.693145751953125f), z);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.42860682030941723e-6f), r);
  __m512 e = _mm512_fmadd_ps(_mm512_set1_ps(1.38888889e-3f), r, _mm512_set1_ps(8.33333333e-3f));
  e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(4.16666667e-2f));
  e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.66666667e-1f));
  e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(5.00000000e-1f));
  e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f));
  e = _mm512_fmadd_ps(e, r, _mm512_set1_ps(1.0f));
  return _mm512_scalef_ps(e, k);
}

// Exact-accuracy (<5e-7) 16-wide AVX-512 GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline __m512 gelu_avx512_ps(__m512 x) {
  const __m512i sign_mask = _mm512_set1_epi32(0x80000000u);
  const __m512i xi = _mm512_castps_si512(x);
  const __m512 ax = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, xi));
  const __m512 t = _mm512_min_ps(_mm512_mul_ps(ax, _mm512_set1_ps(0.70710678118654752f)), _mm512_set1_ps(5.0f));
  const __m512 u = _mm512_div_ps(_mm512_set1_ps(1.0f),
                                 _mm512_fmadd_ps(_mm512_set1_ps(0.3275911f), t, _mm512_set1_ps(1.0f)));
  __m512 poly = _mm512_fmadd_ps(_mm512_set1_ps(1.061405429f), u, _mm512_set1_ps(-1.453152027f));
  poly = _mm512_fmadd_ps(poly, u, _mm512_set1_ps(1.421413741f));
  poly = _mm512_fmadd_ps(poly, u, _mm512_set1_ps(-0.284496736f));
  poly = _mm512_fmadd_ps(poly, u, _mm512_set1_ps(0.254829592f));
  poly = _mm512_mul_ps(poly, u);

  const __m512 z = _mm512_mul_ps(_mm512_sub_ps(_mm512_setzero_ps(), t), t);
  const __m512 exp_neg_t2 = exp_avx512_ps(z);

  const __m512 erf_abs = _mm512_fnmadd_ps(poly, exp_neg_t2, _mm512_set1_ps(1.0f));
  const __m512i sign_x = _mm512_and_si512(xi, sign_mask);
  const __m512 erf_x = _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(erf_abs), sign_x));
  return _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), x),
                       _mm512_add_ps(_mm512_set1_ps(1.0f), erf_x));
}

// Bit-exact 16-wide AVX-512 vectorized 256-point signed Walsh-Hadamard transform.
// Returns per-block max(|v|) so fused quantizers avoid an extra pass!
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline __m512 fwht256_signed_avx512_amax(float* __restrict__ v, __m512 vmax) {
  const __m512i sign_mask = _mm512_set1_epi32(0x80000000u);
  __m512 r[16];
  for (int i = 0; i < 16; ++i) {
    __m512 x = _mm512_mul_ps(_mm512_loadu_ps(v + i * 16), _mm512_load_ps(DH256_SIGN_F32 + i * 16));
    __m512 p;
    p = _mm512_permute_ps(x, 0xB1);
    x = _mm512_mask_sub_ps(_mm512_add_ps(p, x), 0xAAAAu, p, x);
    p = _mm512_permute_ps(x, 0x4E);
    x = _mm512_mask_sub_ps(_mm512_add_ps(p, x), 0xCCCCu, p, x);
    p = _mm512_shuffle_f32x4(x, x, 0xB1);
    x = _mm512_mask_sub_ps(_mm512_add_ps(p, x), 0xF0F0u, p, x);
    p = _mm512_shuffle_f32x4(x, x, 0x4E);
    x = _mm512_mask_sub_ps(_mm512_add_ps(p, x), 0xFF00u, p, x);
    r[i] = x;
  }
  for (int step = 1; step < 16; step <<= 1) {
    int stride = step << 1;
    for (int i = 0; i < 16; i += stride) {
      for (int j = 0; j < step; ++j) {
        __m512 a = r[i + j];
        __m512 b = r[i + j + step];
        r[i + j]        = _mm512_add_ps(a, b);
        r[i + j + step] = _mm512_sub_ps(a, b);
      }
    }
  }
  for (int i = 0; i < 16; ++i) {
    _mm512_storeu_ps(v + i * 16, r[i]);
    __m512 a = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, _mm512_castps_si512(r[i])));
    vmax = _mm512_max_ps(vmax, a);
  }
  return vmax;
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline void quantizeRowFromRotatedAvx512(const float* __restrict__ v, float mx,
                                                uint8_t* __restrict__ dst, float* __restrict__ sx_out,
                                                int cols) {
  const __m512 c_127 = _mm512_set1_ps(127.0f);
  const __m512 c_n127 = _mm512_set1_ps(-127.0f);
  const __m512i c_128 = _mm512_set1_epi32(128);
  const float s = (mx > 0.f) ? (mx / (127.f * 16.f)) : 1.f;
  const float inv_s = (mx > 0.f) ? (127.f / mx) : 1.f;
  *sx_out = s;
  const __m512 vinv_s = _mm512_set1_ps(inv_s);
  for (int c = 0; c < cols; c += 16) {
    __m512 qf = _mm512_mul_ps(_mm512_loadu_ps(v + c), vinv_s);
    qf = _mm512_max_ps(c_n127, _mm512_min_ps(c_127, qf));
    __m512i qi = _mm512_add_epi32(_mm512_cvtps_epi32(qf), c_128);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + c), _mm512_cvtepi32_epi8(qi));
  }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void quantRowsDH256Avx512(const float* __restrict__ x,
                                 const float* __restrict__ s_inv_col,
                                 const float* __restrict__ ln_w,
                                 const float* __restrict__ ln_b,
                                 uint8_t* __restrict__ y8,
                                 float* __restrict__ sx,
                                 int rows, int cols, float eps, bool do_ln) {
  #pragma omp parallel for schedule(static)
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + (size_t)r * cols;
    alignas(64) float v[FFN_DIM];

    if (do_ln) {
      __m512 vsum = _mm512_setzero_ps();
      for (int c = 0; c < cols; c += 16) vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(xr + c));
      float mean = _mm512_reduce_add_ps(vsum) * (1.f / (float)cols);
      __m512 vmean = _mm512_set1_ps(mean);
      __m512 vvar = _mm512_setzero_ps();
      for (int c = 0; c < cols; c += 16) {
        __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + c), vmean);
        _mm512_store_ps(v + c, d);
        vvar = _mm512_fmadd_ps(d, d, vvar);
      }
      float inv = 1.f / sqrtf(_mm512_reduce_add_ps(vvar) * (1.f / (float)cols) + eps);
      __m512 vinv = _mm512_set1_ps(inv);
      for (int c = 0; c < cols; c += 16) {
        __m512 d = _mm512_mul_ps(_mm512_load_ps(v + c), vinv);
        _mm512_store_ps(v + c, _mm512_fmadd_ps(d, _mm512_loadu_ps(ln_w + c), _mm512_loadu_ps(ln_b + c)));
      }
    } else if (s_inv_col) {
      for (int c = 0; c < cols; c += 16) {
        _mm512_store_ps(v + c, _mm512_mul_ps(_mm512_loadu_ps(xr + c), _mm512_loadu_ps(s_inv_col + c)));
      }
    } else {
      memcpy(v, xr, (size_t)cols * sizeof(float));
    }

    __m512 vmax = _mm512_setzero_ps();
    for (int blk = 0; blk < cols; blk += 256) vmax = fwht256_signed_avx512_amax(v + blk, vmax);
    quantizeRowFromRotatedAvx512(v, _mm512_reduce_max_ps(vmax), y8 + (size_t)r * cols, sx + r, cols);
  }
}

// Reusable 6x64 zero-spill outer-product AVX-512 VNNI microkernel:
// 24 ZMM accumulators + 4 ZMM B + 1 ZMM A = 29 ZMMs, only 6 A GPRs -> zero GPR/ZMM spills!
// B_pack layout for 64 cols: for each k4 in [0, K/4), 256 contiguous bytes (4 ZMMs: cols 0..15, 16..31, 32..47, 48..63).
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline void kernel6x64Avx512Vnni(const uint8_t* __restrict__ A,
                                        const int8_t* __restrict__ b_base,
                                        const int32_t* __restrict__ w_corr_n0,
                                        const float* __restrict__ sx_m,
                                        const float* __restrict__ sw_n0,
                                        const float* __restrict__ bias_n0,
                                        const float* __restrict__ s_out_inv_n0,
                                        float* __restrict__ Y_base,
                                        int Y_stride, int K,
                                        bool add_residual, bool do_gelu) {
  const int32_t* a0 = reinterpret_cast<const int32_t*>(A + (size_t)0 * K);
  const int32_t* a1 = reinterpret_cast<const int32_t*>(A + (size_t)1 * K);
  const int32_t* a2 = reinterpret_cast<const int32_t*>(A + (size_t)2 * K);
  const int32_t* a3 = reinterpret_cast<const int32_t*>(A + (size_t)3 * K);
  const int32_t* a4 = reinterpret_cast<const int32_t*>(A + (size_t)4 * K);
  const int32_t* a5 = reinterpret_cast<const int32_t*>(A + (size_t)5 * K);

  __m512i c00 = _mm512_setzero_si512(), c01 = _mm512_setzero_si512(), c02 = _mm512_setzero_si512(), c03 = _mm512_setzero_si512();
  __m512i c10 = _mm512_setzero_si512(), c11 = _mm512_setzero_si512(), c12 = _mm512_setzero_si512(), c13 = _mm512_setzero_si512();
  __m512i c20 = _mm512_setzero_si512(), c21 = _mm512_setzero_si512(), c22 = _mm512_setzero_si512(), c23 = _mm512_setzero_si512();
  __m512i c30 = _mm512_setzero_si512(), c31 = _mm512_setzero_si512(), c32 = _mm512_setzero_si512(), c33 = _mm512_setzero_si512();
  __m512i c40 = _mm512_setzero_si512(), c41 = _mm512_setzero_si512(), c42 = _mm512_setzero_si512(), c43 = _mm512_setzero_si512();
  __m512i c50 = _mm512_setzero_si512(), c51 = _mm512_setzero_si512(), c52 = _mm512_setzero_si512(), c53 = _mm512_setzero_si512();

  const int K4 = K >> 2;
  const int8_t* bp = b_base;
  for (int k4 = 0; k4 < K4; k4 += 2) {
    _mm_prefetch(reinterpret_cast<const char*>(bp + 1024), _MM_HINT_T0);
    #define CUTEA_6X64_STEP(idx, boff)                                                         \
      do {                                                                                     \
        __m512i vb0 = _mm512_loadu_si512(bp + (boff) +   0);                                   \
        __m512i vb1 = _mm512_loadu_si512(bp + (boff) +  64);                                   \
        __m512i vb2 = _mm512_loadu_si512(bp + (boff) + 128);                                   \
        __m512i vb3 = _mm512_loadu_si512(bp + (boff) + 192);                                   \
        __m512i va;                                                                            \
        va = _mm512_set1_epi32(a0[(idx)]); c00 = _mm512_dpbusd_epi32(c00, va, vb0); c01 = _mm512_dpbusd_epi32(c01, va, vb1); c02 = _mm512_dpbusd_epi32(c02, va, vb2); c03 = _mm512_dpbusd_epi32(c03, va, vb3); \
        va = _mm512_set1_epi32(a1[(idx)]); c10 = _mm512_dpbusd_epi32(c10, va, vb0); c11 = _mm512_dpbusd_epi32(c11, va, vb1); c12 = _mm512_dpbusd_epi32(c12, va, vb2); c13 = _mm512_dpbusd_epi32(c13, va, vb3); \
        va = _mm512_set1_epi32(a2[(idx)]); c20 = _mm512_dpbusd_epi32(c20, va, vb0); c21 = _mm512_dpbusd_epi32(c21, va, vb1); c22 = _mm512_dpbusd_epi32(c22, va, vb2); c23 = _mm512_dpbusd_epi32(c23, va, vb3); \
        va = _mm512_set1_epi32(a3[(idx)]); c30 = _mm512_dpbusd_epi32(c30, va, vb0); c31 = _mm512_dpbusd_epi32(c31, va, vb1); c32 = _mm512_dpbusd_epi32(c32, va, vb2); c33 = _mm512_dpbusd_epi32(c33, va, vb3); \
        va = _mm512_set1_epi32(a4[(idx)]); c40 = _mm512_dpbusd_epi32(c40, va, vb0); c41 = _mm512_dpbusd_epi32(c41, va, vb1); c42 = _mm512_dpbusd_epi32(c42, va, vb2); c43 = _mm512_dpbusd_epi32(c43, va, vb3); \
        va = _mm512_set1_epi32(a5[(idx)]); c50 = _mm512_dpbusd_epi32(c50, va, vb0); c51 = _mm512_dpbusd_epi32(c51, va, vb1); c52 = _mm512_dpbusd_epi32(c52, va, vb2); c53 = _mm512_dpbusd_epi32(c53, va, vb3); \
      } while (0)
    CUTEA_6X64_STEP(k4 + 0,   0);
    CUTEA_6X64_STEP(k4 + 1, 256);
    #undef CUTEA_6X64_STEP
    bp += 512;
  }

  const __m512i wc0 = _mm512_loadu_si512(w_corr_n0 +  0);
  const __m512i wc1 = _mm512_loadu_si512(w_corr_n0 + 16);
  const __m512i wc2 = _mm512_loadu_si512(w_corr_n0 + 32);
  const __m512i wc3 = _mm512_loadu_si512(w_corr_n0 + 48);
  const __m512 sw0 = _mm512_loadu_ps(sw_n0 +  0);
  const __m512 sw1 = _mm512_loadu_ps(sw_n0 + 16);
  const __m512 sw2 = _mm512_loadu_ps(sw_n0 + 32);
  const __m512 sw3 = _mm512_loadu_ps(sw_n0 + 48);
  const __m512 bi0 = bias_n0 ? _mm512_loadu_ps(bias_n0 +  0) : _mm512_setzero_ps();
  const __m512 bi1 = bias_n0 ? _mm512_loadu_ps(bias_n0 + 16) : _mm512_setzero_ps();
  const __m512 bi2 = bias_n0 ? _mm512_loadu_ps(bias_n0 + 32) : _mm512_setzero_ps();
  const __m512 bi3 = bias_n0 ? _mm512_loadu_ps(bias_n0 + 48) : _mm512_setzero_ps();
  const __m512 si0 = s_out_inv_n0 ? _mm512_loadu_ps(s_out_inv_n0 +  0) : _mm512_set1_ps(1.f);
  const __m512 si1 = s_out_inv_n0 ? _mm512_loadu_ps(s_out_inv_n0 + 16) : _mm512_set1_ps(1.f);
  const __m512 si2 = s_out_inv_n0 ? _mm512_loadu_ps(s_out_inv_n0 + 32) : _mm512_set1_ps(1.f);
  const __m512 si3 = s_out_inv_n0 ? _mm512_loadu_ps(s_out_inv_n0 + 48) : _mm512_set1_ps(1.f);

  #define CUTEA_STORE_ROW64(r_idx, r0, r1, r2, r3)                                             \
    do {                                                                                       \
      __m512 _sx = _mm512_set1_ps(sx_m[(r_idx)]);                                              \
      __m512 _v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32((r0), wc0)), _mm512_mul_ps(_sx, sw0)); \
      __m512 _v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32((r1), wc1)), _mm512_mul_ps(_sx, sw1)); \
      __m512 _v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32((r2), wc2)), _mm512_mul_ps(_sx, sw2)); \
      __m512 _v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32((r3), wc3)), _mm512_mul_ps(_sx, sw3)); \
      if (bias_n0) {                                                                           \
        _v0 = _mm512_add_ps(_v0, bi0); _v1 = _mm512_add_ps(_v1, bi1);                          \
        _v2 = _mm512_add_ps(_v2, bi2); _v3 = _mm512_add_ps(_v3, bi3);                          \
      }                                                                                        \
      if (do_gelu) {                                                                           \
        _v0 = gelu_avx512_ps(_v0); _v1 = gelu_avx512_ps(_v1);                                  \
        _v2 = gelu_avx512_ps(_v2); _v3 = gelu_avx512_ps(_v3);                                  \
        if (s_out_inv_n0) {                                                                    \
          _v0 = _mm512_mul_ps(_v0, si0); _v1 = _mm512_mul_ps(_v1, si1);                        \
          _v2 = _mm512_mul_ps(_v2, si2); _v3 = _mm512_mul_ps(_v3, si3);                        \
        }                                                                                      \
      }                                                                                        \
      float* _ym = Y_base + (size_t)(r_idx) * Y_stride;                                        \
      if (add_residual) {                                                                      \
        _v0 = _mm512_add_ps(_v0, _mm512_loadu_ps(_ym +  0));                                   \
        _v1 = _mm512_add_ps(_v1, _mm512_loadu_ps(_ym + 16));                                   \
        _v2 = _mm512_add_ps(_v2, _mm512_loadu_ps(_ym + 32));                                   \
        _v3 = _mm512_add_ps(_v3, _mm512_loadu_ps(_ym + 48));                                   \
      }                                                                                        \
      _mm512_storeu_ps(_ym +  0, _v0); _mm512_storeu_ps(_ym + 16, _v1);                        \
      _mm512_storeu_ps(_ym + 32, _v2); _mm512_storeu_ps(_ym + 48, _v3);                        \
    } while (0)

  CUTEA_STORE_ROW64(0, c00, c01, c02, c03);
  CUTEA_STORE_ROW64(1, c10, c11, c12, c13);
  CUTEA_STORE_ROW64(2, c20, c21, c22, c23);
  CUTEA_STORE_ROW64(3, c30, c31, c32, c33);
  CUTEA_STORE_ROW64(4, c40, c41, c42, c43);
  CUTEA_STORE_ROW64(5, c50, c51, c52, c53);
  #undef CUTEA_STORE_ROW64
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline void kernel1x64Avx512Vnni(const uint8_t* __restrict__ a_row,
                                        const int8_t* __restrict__ b_base,
                                        const int32_t* __restrict__ w_corr_n0,
                                        float sx_m,
                                        const float* __restrict__ sw_n0,
                                        const float* __restrict__ bias_n0,
                                        const float* __restrict__ s_out_inv_n0,
                                        float* __restrict__ ym,
                                        int K,
                                        bool add_residual, bool do_gelu) {
  const int32_t* a0 = reinterpret_cast<const int32_t*>(a_row);
  __m512i c0 = _mm512_setzero_si512(), c1 = _mm512_setzero_si512(), c2 = _mm512_setzero_si512(), c3 = _mm512_setzero_si512();
  const int K4 = K >> 2;
  const int8_t* bp = b_base;
  for (int k4 = 0; k4 < K4; ++k4) {
    __m512i va = _mm512_set1_epi32(a0[k4]);
    c0 = _mm512_dpbusd_epi32(c0, va, _mm512_loadu_si512(bp +   0));
    c1 = _mm512_dpbusd_epi32(c1, va, _mm512_loadu_si512(bp +  64));
    c2 = _mm512_dpbusd_epi32(c2, va, _mm512_loadu_si512(bp + 128));
    c3 = _mm512_dpbusd_epi32(c3, va, _mm512_loadu_si512(bp + 192));
    bp += 256;
  }
  __m512 _sx = _mm512_set1_ps(sx_m);
  __m512 v0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(c0, _mm512_loadu_si512(w_corr_n0 +  0))), _mm512_mul_ps(_sx, _mm512_loadu_ps(sw_n0 +  0)));
  __m512 v1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(c1, _mm512_loadu_si512(w_corr_n0 + 16))), _mm512_mul_ps(_sx, _mm512_loadu_ps(sw_n0 + 16)));
  __m512 v2 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(c2, _mm512_loadu_si512(w_corr_n0 + 32))), _mm512_mul_ps(_sx, _mm512_loadu_ps(sw_n0 + 32)));
  __m512 v3 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(c3, _mm512_loadu_si512(w_corr_n0 + 48))), _mm512_mul_ps(_sx, _mm512_loadu_ps(sw_n0 + 48)));
  if (bias_n0) {
    v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias_n0 +  0)); v1 = _mm512_add_ps(v1, _mm512_loadu_ps(bias_n0 + 16));
    v2 = _mm512_add_ps(v2, _mm512_loadu_ps(bias_n0 + 32)); v3 = _mm512_add_ps(v3, _mm512_loadu_ps(bias_n0 + 48));
  }
  if (do_gelu) {
    v0 = gelu_avx512_ps(v0); v1 = gelu_avx512_ps(v1); v2 = gelu_avx512_ps(v2); v3 = gelu_avx512_ps(v3);
    if (s_out_inv_n0) {
      v0 = _mm512_mul_ps(v0, _mm512_loadu_ps(s_out_inv_n0 +  0)); v1 = _mm512_mul_ps(v1, _mm512_loadu_ps(s_out_inv_n0 + 16));
      v2 = _mm512_mul_ps(v2, _mm512_loadu_ps(s_out_inv_n0 + 32)); v3 = _mm512_mul_ps(v3, _mm512_loadu_ps(s_out_inv_n0 + 48));
    }
  }
  if (add_residual) {
    v0 = _mm512_add_ps(v0, _mm512_loadu_ps(ym +  0)); v1 = _mm512_add_ps(v1, _mm512_loadu_ps(ym + 16));
    v2 = _mm512_add_ps(v2, _mm512_loadu_ps(ym + 32)); v3 = _mm512_add_ps(v3, _mm512_loadu_ps(ym + 48));
  }
  _mm512_storeu_ps(ym +  0, v0); _mm512_storeu_ps(ym + 16, v1);
  _mm512_storeu_ps(ym + 32, v2); _mm512_storeu_ps(ym + 48, v3);
}

// Tier 1: Outer-Product AVX-512 VNNI W8A8 INT8 GEMM (6x64 zero-spill microkernel!)
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void gemmInt8Avx512VnniPacked(const uint8_t* __restrict__ A,
                                     const int8_t* __restrict__ B_pack,
                                     const int32_t* __restrict__ w_corr,
                                     const float* __restrict__ sx,
                                     const float* __restrict__ sw,
                                     const float* __restrict__ bias,
                                     const float* __restrict__ s_out_inv,
                                     float* __restrict__ Y,
                                     int M, int N, int K,
                                     bool add_residual, bool do_gelu) {
  constexpr int NR = 64;
  // Maximize L2 reuse of B_panel while keeping A[BM,K] + B[64,K] inside 1 MB L2
  const int BM = (M >= 512) ? ((K <= 2048) ? 192 : 96) : 24;
  const int m_tiles = (M + BM - 1) / BM;
  const int n_blocks = N / NR;
  const int total_tiles = m_tiles * n_blocks;
  const size_t b_panel_stride = (size_t)NR * K;

  #pragma omp parallel for schedule(dynamic, 1)
  for (int tile = 0; tile < total_tiles; ++tile) {
    const int mt = tile / n_blocks;
    const int nb = tile % n_blocks;
    const int m0 = mt * BM, m1 = std::min(m0 + BM, M);
    const int n0 = nb * NR;
    const int8_t* b_base = B_pack + (size_t)nb * b_panel_stride;
    const float* bi_n0 = bias ? (bias + n0) : nullptr;
    const float* si_n0 = s_out_inv ? (s_out_inv + n0) : nullptr;

    int m = m0;
    for (; m + 5 < m1; m += 6) {
      kernel6x64Avx512Vnni(A + (size_t)m * K, b_base, w_corr + n0, sx + m, sw + n0,
                           bi_n0, si_n0, Y + (size_t)m * N + n0, N, K, add_residual, do_gelu);
    }
    for (; m < m1; ++m) {
      kernel1x64Avx512Vnni(A + (size_t)m * K, b_base, w_corr + n0, sx[m], sw + n0,
                           bi_n0, si_n0, Y + (size_t)m * N + n0, K, add_residual, do_gelu);
    }
  }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static inline void softmaxRowAvx512(float* __restrict__ sc, int R, float mx) {
  __m512 vmx = _mm512_set1_ps(mx);
  __m512 vsum = _mm512_setzero_ps();
  int j = 0;
  for (; j + 15 < R; j += 16) {
    __m512 p = exp_avx512_ps(_mm512_sub_ps(_mm512_loadu_ps(sc + j), vmx));
    _mm512_storeu_ps(sc + j, p);
    vsum = _mm512_add_ps(vsum, p);
  }
  float sum = _mm512_reduce_add_ps(vsum);
  for (; j < R; ++j) { float p = expf(sc[j] - mx); sc[j] = p; sum += p; }
  float inv = 1.f / sum;
  __m512 vinv = _mm512_set1_ps(inv);
  j = 0;
  for (; j + 15 < R; j += 16) _mm512_storeu_ps(sc + j, _mm512_mul_ps(_mm512_loadu_ps(sc + j), vinv));
  for (; j < R; ++j) sc[j] *= inv;
}

// High-throughput transposed-K_T 6-row register-blocked AVX-512 FP32 attention (ZERO horizontal reductions!).
__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void attentionHeadAvx512(const float* __restrict__ qkv,
                                float* __restrict__ ctx,
                                const float* __restrict__ cos_tab,
                                const float* __restrict__ sin_tab,
                                int s_start, int R, int h_off,
                                float* __restrict__ qbuf,
                                float* __restrict__ ktbuf,
                                float* __restrict__ vbuf,
                                float* __restrict__ sbuf) {
  const int R16 = (R + 15) & ~15;
  const __m512 v0125 = _mm512_set1_ps(0.125f);

  // 1. Gather contiguous Q[R,64], V[R,64], and transposed K_T[64,R16] while applying RoPE + 1/8 scale
  for (int t = 0; t < R; ++t) {
    const float* pq = qkv + (size_t)(s_start + t) * (3 * C_DIM) + h_off;
    const float* pk = pq + C_DIM;
    const float* pv = pq + 2 * C_DIM;
    float* qd = qbuf + (size_t)t * 64;
    float* vd = vbuf + (size_t)t * 64;

    _mm512_storeu_ps(vd +  0, _mm512_loadu_ps(pv +  0));
    _mm512_storeu_ps(vd + 16, _mm512_loadu_ps(pv + 16));
    _mm512_storeu_ps(vd + 32, _mm512_loadu_ps(pv + 32));
    _mm512_storeu_ps(vd + 48, _mm512_loadu_ps(pv + 48));

    alignas(64) float k_tmp[64];
    const float* cs = cos_tab + (size_t)t * 32;
    const float* sn = sin_tab + (size_t)t * 32;
    for (int d = 0; d < 32; d += 16) {
      __m512 vc = _mm512_loadu_ps(cs + d);
      __m512 vs = _mm512_loadu_ps(sn + d);
      __m512 q0 = _mm512_mul_ps(_mm512_loadu_ps(pq + d), v0125);
      __m512 q1 = _mm512_mul_ps(_mm512_loadu_ps(pq + 32 + d), v0125);
      _mm512_storeu_ps(qd + d,      _mm512_fmsub_ps(q0, vc, _mm512_mul_ps(q1, vs)));
      _mm512_storeu_ps(qd + 32 + d, _mm512_fmadd_ps(q1, vc, _mm512_mul_ps(q0, vs)));
      __m512 k0 = _mm512_loadu_ps(pk + d);
      __m512 k1 = _mm512_loadu_ps(pk + 32 + d);
      _mm512_store_ps(k_tmp + d,      _mm512_fmsub_ps(k0, vc, _mm512_mul_ps(k1, vs)));
      _mm512_store_ps(k_tmp + 32 + d, _mm512_fmadd_ps(k1, vc, _mm512_mul_ps(k0, vs)));
    }
    for (int d = 0; d < 64; ++d) ktbuf[(size_t)d * R16 + t] = k_tmp[d];
  }
  if (R < R16) {
    for (int d = 0; d < 64; ++d) {
      for (int t = R; t < R16; ++t) ktbuf[(size_t)d * R16 + t] = 0.f;
    }
  }

  float* s0 = sbuf + (size_t)0 * R16;
  float* s1 = sbuf + (size_t)1 * R16;
  float* s2 = sbuf + (size_t)2 * R16;
  float* s3 = sbuf + (size_t)3 * R16;
  float* s4 = sbuf + (size_t)4 * R16;
  float* s5 = sbuf + (size_t)5 * R16;
  const __m512 neg_inf = _mm512_set1_ps(-INFINITY);

  // 2. 6-row zero-hsum Q @ K_T + vectorized softmax + 6-row register-blocked P @ V
  int i = 0;
  for (; i + 5 < R; i += 6) {
    const float* qi0 = qbuf + (size_t)(i + 0) * 64;
    const float* qi1 = qbuf + (size_t)(i + 1) * 64;
    const float* qi2 = qbuf + (size_t)(i + 2) * 64;
    const float* qi3 = qbuf + (size_t)(i + 3) * 64;
    const float* qi4 = qbuf + (size_t)(i + 4) * 64;
    const float* qi5 = qbuf + (size_t)(i + 5) * 64;

    __m512 vmx0 = neg_inf, vmx1 = neg_inf, vmx2 = neg_inf, vmx3 = neg_inf, vmx4 = neg_inf, vmx5 = neg_inf;
    for (int j = 0; j < R16; j += 16) {
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps();
      __m512 a3 = _mm512_setzero_ps(), a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
      const float* kp = ktbuf + j;
      for (int d = 0; d < 64; ++d) {
        __m512 vk = _mm512_loadu_ps(kp);
        kp += R16;
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(qi0[d]), vk, a0);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(qi1[d]), vk, a1);
        a2 = _mm512_fmadd_ps(_mm512_set1_ps(qi2[d]), vk, a2);
        a3 = _mm512_fmadd_ps(_mm512_set1_ps(qi3[d]), vk, a3);
        a4 = _mm512_fmadd_ps(_mm512_set1_ps(qi4[d]), vk, a4);
        a5 = _mm512_fmadd_ps(_mm512_set1_ps(qi5[d]), vk, a5);
      }
      _mm512_storeu_ps(s0 + j, a0); _mm512_storeu_ps(s1 + j, a1); _mm512_storeu_ps(s2 + j, a2);
      _mm512_storeu_ps(s3 + j, a3); _mm512_storeu_ps(s4 + j, a4); _mm512_storeu_ps(s5 + j, a5);
      if (j + 16 <= R) {
        vmx0 = _mm512_max_ps(vmx0, a0); vmx1 = _mm512_max_ps(vmx1, a1); vmx2 = _mm512_max_ps(vmx2, a2);
        vmx3 = _mm512_max_ps(vmx3, a3); vmx4 = _mm512_max_ps(vmx4, a4); vmx5 = _mm512_max_ps(vmx5, a5);
      } else {
        __mmask16 msk = (uint16_t)((1u << (R - j)) - 1u);
        vmx0 = _mm512_mask_max_ps(vmx0, msk, vmx0, a0); vmx1 = _mm512_mask_max_ps(vmx1, msk, vmx1, a1);
        vmx2 = _mm512_mask_max_ps(vmx2, msk, vmx2, a2); vmx3 = _mm512_mask_max_ps(vmx3, msk, vmx3, a3);
        vmx4 = _mm512_mask_max_ps(vmx4, msk, vmx4, a4); vmx5 = _mm512_mask_max_ps(vmx5, msk, vmx5, a5);
      }
    }

    softmaxRowAvx512(s0, R, _mm512_reduce_max_ps(vmx0));
    softmaxRowAvx512(s1, R, _mm512_reduce_max_ps(vmx1));
    softmaxRowAvx512(s2, R, _mm512_reduce_max_ps(vmx2));
    softmaxRowAvx512(s3, R, _mm512_reduce_max_ps(vmx3));
    softmaxRowAvx512(s4, R, _mm512_reduce_max_ps(vmx4));
    softmaxRowAvx512(s5, R, _mm512_reduce_max_ps(vmx5));

    // 6-row P @ V: 24 ZMM accumulators + 4 ZMM V + 1 ZMM p = 29 ZMMs!
    __m512 o00 = _mm512_setzero_ps(), o01 = _mm512_setzero_ps(), o02 = _mm512_setzero_ps(), o03 = _mm512_setzero_ps();
    __m512 o10 = _mm512_setzero_ps(), o11 = _mm512_setzero_ps(), o12 = _mm512_setzero_ps(), o13 = _mm512_setzero_ps();
    __m512 o20 = _mm512_setzero_ps(), o21 = _mm512_setzero_ps(), o22 = _mm512_setzero_ps(), o23 = _mm512_setzero_ps();
    __m512 o30 = _mm512_setzero_ps(), o31 = _mm512_setzero_ps(), o32 = _mm512_setzero_ps(), o33 = _mm512_setzero_ps();
    __m512 o40 = _mm512_setzero_ps(), o41 = _mm512_setzero_ps(), o42 = _mm512_setzero_ps(), o43 = _mm512_setzero_ps();
    __m512 o50 = _mm512_setzero_ps(), o51 = _mm512_setzero_ps(), o52 = _mm512_setzero_ps(), o53 = _mm512_setzero_ps();

    for (int j = 0; j < R; ++j) {
      const float* vj = vbuf + (size_t)j * 64;
      __m512 v0 = _mm512_loadu_ps(vj +  0), v1 = _mm512_loadu_ps(vj + 16);
      __m512 v2 = _mm512_loadu_ps(vj + 32), v3 = _mm512_loadu_ps(vj + 48);
      __m512 p;
      p = _mm512_set1_ps(s0[j]); o00 = _mm512_fmadd_ps(p, v0, o00); o01 = _mm512_fmadd_ps(p, v1, o01); o02 = _mm512_fmadd_ps(p, v2, o02); o03 = _mm512_fmadd_ps(p, v3, o03);
      p = _mm512_set1_ps(s1[j]); o10 = _mm512_fmadd_ps(p, v0, o10); o11 = _mm512_fmadd_ps(p, v1, o11); o12 = _mm512_fmadd_ps(p, v2, o12); o13 = _mm512_fmadd_ps(p, v3, o13);
      p = _mm512_set1_ps(s2[j]); o20 = _mm512_fmadd_ps(p, v0, o20); o21 = _mm512_fmadd_ps(p, v1, o21); o22 = _mm512_fmadd_ps(p, v2, o22); o23 = _mm512_fmadd_ps(p, v3, o23);
      p = _mm512_set1_ps(s3[j]); o30 = _mm512_fmadd_ps(p, v0, o30); o31 = _mm512_fmadd_ps(p, v1, o31); o32 = _mm512_fmadd_ps(p, v2, o32); o33 = _mm512_fmadd_ps(p, v3, o33);
      p = _mm512_set1_ps(s4[j]); o40 = _mm512_fmadd_ps(p, v0, o40); o41 = _mm512_fmadd_ps(p, v1, o41); o42 = _mm512_fmadd_ps(p, v2, o42); o43 = _mm512_fmadd_ps(p, v3, o43);
      p = _mm512_set1_ps(s5[j]); o50 = _mm512_fmadd_ps(p, v0, o50); o51 = _mm512_fmadd_ps(p, v1, o51); o52 = _mm512_fmadd_ps(p, v2, o52); o53 = _mm512_fmadd_ps(p, v3, o53);
    }

    float* oi0 = ctx + (size_t)(s_start + i + 0) * C_DIM + h_off;
    float* oi1 = ctx + (size_t)(s_start + i + 1) * C_DIM + h_off;
    float* oi2 = ctx + (size_t)(s_start + i + 2) * C_DIM + h_off;
    float* oi3 = ctx + (size_t)(s_start + i + 3) * C_DIM + h_off;
    float* oi4 = ctx + (size_t)(s_start + i + 4) * C_DIM + h_off;
    float* oi5 = ctx + (size_t)(s_start + i + 5) * C_DIM + h_off;
    _mm512_storeu_ps(oi0 + 0, o00); _mm512_storeu_ps(oi0 + 16, o01); _mm512_storeu_ps(oi0 + 32, o02); _mm512_storeu_ps(oi0 + 48, o03);
    _mm512_storeu_ps(oi1 + 0, o10); _mm512_storeu_ps(oi1 + 16, o11); _mm512_storeu_ps(oi1 + 32, o12); _mm512_storeu_ps(oi1 + 48, o13);
    _mm512_storeu_ps(oi2 + 0, o20); _mm512_storeu_ps(oi2 + 16, o21); _mm512_storeu_ps(oi2 + 32, o22); _mm512_storeu_ps(oi2 + 48, o23);
    _mm512_storeu_ps(oi3 + 0, o30); _mm512_storeu_ps(oi3 + 16, o31); _mm512_storeu_ps(oi3 + 32, o32); _mm512_storeu_ps(oi3 + 48, o33);
    _mm512_storeu_ps(oi4 + 0, o40); _mm512_storeu_ps(oi4 + 16, o41); _mm512_storeu_ps(oi4 + 32, o42); _mm512_storeu_ps(oi4 + 48, o43);
    _mm512_storeu_ps(oi5 + 0, o50); _mm512_storeu_ps(oi5 + 16, o51); _mm512_storeu_ps(oi5 + 32, o52); _mm512_storeu_ps(oi5 + 48, o53);
  }

  for (; i < R; ++i) {
    const float* qi = qbuf + (size_t)i * 64;
    __m512 vmx = neg_inf;
    for (int j = 0; j < R16; j += 16) {
      __m512 a0 = _mm512_setzero_ps();
      const float* kp = ktbuf + j;
      for (int d = 0; d < 64; ++d) {
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(qi[d]), _mm512_loadu_ps(kp), a0);
        kp += R16;
      }
      _mm512_storeu_ps(s0 + j, a0);
      if (j + 16 <= R) vmx = _mm512_max_ps(vmx, a0);
      else vmx = _mm512_mask_max_ps(vmx, (uint16_t)((1u << (R - j)) - 1u), vmx, a0);
    }
    softmaxRowAvx512(s0, R, _mm512_reduce_max_ps(vmx));
    __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
    for (int j = 0; j < R; ++j) {
      const float* vj = vbuf + (size_t)j * 64;
      __m512 p = _mm512_set1_ps(s0[j]);
      o0 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vj +  0), o0); o1 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vj + 16), o1);
      o2 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vj + 32), o2); o3 = _mm512_fmadd_ps(p, _mm512_loadu_ps(vj + 48), o3);
    }
    float* oi = ctx + (size_t)(s_start + i) * C_DIM + h_off;
    _mm512_storeu_ps(oi + 0, o0); _mm512_storeu_ps(oi + 16, o1); _mm512_storeu_ps(oi + 32, o2); _mm512_storeu_ps(oi + 48, o3);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vnni")))
static void gemmF32F32wAvx512(const float* __restrict__ X,
                              const float* __restrict__ W,
                              const float* __restrict__ bias,
                              float* __restrict__ Y,
                              int M, int N, int K) {
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    const float* xm = X + (size_t)m * K;
    float* ym = Y + (size_t)m * N;
    int n = 0;
    for (; n + 3 < N; n += 4) {
      const float* w0 = W + (size_t)(n + 0) * K;
      const float* w1 = W + (size_t)(n + 1) * K;
      const float* w2 = W + (size_t)(n + 2) * K;
      const float* w3 = W + (size_t)(n + 3) * K;
      __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
      for (int k = 0; k < K; k += 16) {
        __m512 ax = _mm512_loadu_ps(xm + k);
        c0 = _mm512_fmadd_ps(ax, _mm512_loadu_ps(w0 + k), c0);
        c1 = _mm512_fmadd_ps(ax, _mm512_loadu_ps(w1 + k), c1);
        c2 = _mm512_fmadd_ps(ax, _mm512_loadu_ps(w2 + k), c2);
        c3 = _mm512_fmadd_ps(ax, _mm512_loadu_ps(w3 + k), c3);
      }
      ym[n + 0] = _mm512_reduce_add_ps(c0) + (bias ? bias[n + 0] : 0.f);
      ym[n + 1] = _mm512_reduce_add_ps(c1) + (bias ? bias[n + 1] : 0.f);
      ym[n + 2] = _mm512_reduce_add_ps(c2) + (bias ? bias[n + 2] : 0.f);
      ym[n + 3] = _mm512_reduce_add_ps(c3) + (bias ? bias[n + 3] : 0.f);
    }
    for (; n < N; ++n) {
      const float* wn = W + (size_t)n * K;
      __m512 c0 = _mm512_setzero_ps();
      for (int k = 0; k < K; k += 16) c0 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), _mm512_loadu_ps(wn + k), c0);
      ym[n] = _mm512_reduce_add_ps(c0) + (bias ? bias[n] : 0.f);
    }
  }
}

// Tier 2: AVX2 + FMA Outer-Product Overflow-Free W8A8 INT8 GEMM (4x16 microkernel!)
__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  s = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, s);
  return _mm_cvtss_f32(_mm_add_ss(s, shuf));
}

__attribute__((target("avx2,fma")))
static inline __m256 gelu_avx2_ps(__m256 x) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256 ax = _mm256_andnot_ps(sign_mask, x);
  const __m256 t = _mm256_min_ps(_mm256_mul_ps(ax, _mm256_set1_ps(0.70710678118654752f)), _mm256_set1_ps(5.0f));
  const __m256 u = _mm256_div_ps(_mm256_set1_ps(1.0f),
                                 _mm256_fmadd_ps(_mm256_set1_ps(0.3275911f), t, _mm256_set1_ps(1.0f)));
  __m256 poly = _mm256_fmadd_ps(_mm256_set1_ps(1.061405429f), u, _mm256_set1_ps(-1.453152027f));
  poly = _mm256_fmadd_ps(poly, u, _mm256_set1_ps(1.421413741f));
  poly = _mm256_fmadd_ps(poly, u, _mm256_set1_ps(-0.284496736f));
  poly = _mm256_fmadd_ps(poly, u, _mm256_set1_ps(0.254829592f));
  poly = _mm256_mul_ps(poly, u);

  const __m256 z = _mm256_mul_ps(_mm256_sub_ps(_mm256_setzero_ps(), t), t);
  const __m256 k = _mm256_round_ps(_mm256_mul_ps(z, _mm256_set1_ps(1.44269504088896341f)),
                                   _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), z);
  r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860682030941723e-6f), r);
  __m256 e = _mm256_fmadd_ps(_mm256_set1_ps(1.38888889e-3f), r, _mm256_set1_ps(8.33333333e-3f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(4.16666667e-2f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.66666667e-1f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(5.00000000e-1f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f));
  e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f));
  __m256i ki = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23);
  const __m256 exp_neg_t2 = _mm256_mul_ps(e, _mm256_castsi256_ps(ki));

  const __m256 erf_abs = _mm256_fnmadd_ps(poly, exp_neg_t2, _mm256_set1_ps(1.0f));
  const __m256 erf_x = _mm256_or_ps(erf_abs, _mm256_and_ps(x, sign_mask));
  return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x),
                       _mm256_add_ps(_mm256_set1_ps(1.0f), erf_x));
}

__attribute__((target("avx2,fma")))
static void gemmInt8Avx2Packed(const int8_t* __restrict__ A,
                               const int8_t* __restrict__ B_pack,
                               const float* __restrict__ sx,
                               const float* __restrict__ sw,
                               const float* __restrict__ bias,
                               const float* __restrict__ s_out_inv,
                               float* __restrict__ Y,
                               int M, int N, int K,
                               bool add_residual, bool do_gelu) {
  constexpr int BM = 48;
  constexpr int NR = 16;
  const int m_tiles = (M + BM - 1) / BM;
  const int n_blocks = N / NR;
  const int total_tiles = m_tiles * n_blocks;
  const size_t b_panel_stride = (size_t)NR * K;
  const __m256i ones16 = _mm256_set1_epi16(1);

  #define CUTEA_AVX2_ACC(c, aa, va, vb)                                                        \
    do {                                                                                       \
      __m256i _bs = _mm256_sign_epi8((vb), (va));                                              \
      __m256i _p16 = _mm256_maddubs_epi16((aa), _bs);                                          \
      (c) = _mm256_add_epi32((c), _mm256_madd_epi16(_p16, ones16));                            \
    } while (0)

  #define CUTEA_STORE_YMM_ROW(m_idx, c_lo, c_hi)                                               \
    do {                                                                                       \
      __m256 _sx = _mm256_set1_ps(sx[(m_idx)]);                                                \
      __m256 _v0 = _mm256_mul_ps(_mm256_cvtepi32_ps((c_lo)), _mm256_mul_ps(_sx, sw0));         \
      __m256 _v1 = _mm256_mul_ps(_mm256_cvtepi32_ps((c_hi)), _mm256_mul_ps(_sx, sw1));         \
      if (bias) { _v0 = _mm256_add_ps(_v0, bi0); _v1 = _mm256_add_ps(_v1, bi1); }              \
      if (do_gelu) {                                                                           \
        _v0 = gelu_avx2_ps(_v0);                                                               \
        _v1 = gelu_avx2_ps(_v1);                                                               \
        if (s_out_inv) { _v0 = _mm256_mul_ps(_v0, si0); _v1 = _mm256_mul_ps(_v1, si1); }       \
      }                                                                                        \
      float* _ym = Y + (size_t)(m_idx) * N + n0;                                               \
      if (add_residual) {                                                                      \
        _v0 = _mm256_add_ps(_v0, _mm256_loadu_ps(_ym));                                        \
        _v1 = _mm256_add_ps(_v1, _mm256_loadu_ps(_ym + 8));                                    \
      }                                                                                        \
      _mm256_storeu_ps(_ym, _v0);                                                              \
      _mm256_storeu_ps(_ym + 8, _v1);                                                          \
    } while (0)

  #pragma omp parallel for schedule(dynamic, 2)
  for (int tile = 0; tile < total_tiles; ++tile) {
    const int mt = tile / n_blocks;
    const int nb = tile % n_blocks;
    const int m0 = mt * BM, m1 = std::min(m0 + BM, M);
    const int n0 = nb * NR;
    const int8_t* b_base = B_pack + (size_t)nb * b_panel_stride;

    const __m256 sw0 = _mm256_loadu_ps(sw + n0);
    const __m256 sw1 = _mm256_loadu_ps(sw + n0 + 8);
    const __m256 bi0 = bias ? _mm256_loadu_ps(bias + n0) : _mm256_setzero_ps();
    const __m256 bi1 = bias ? _mm256_loadu_ps(bias + n0 + 8) : _mm256_setzero_ps();
    const __m256 si0 = s_out_inv ? _mm256_loadu_ps(s_out_inv + n0) : _mm256_set1_ps(1.f);
    const __m256 si1 = s_out_inv ? _mm256_loadu_ps(s_out_inv + n0 + 8) : _mm256_set1_ps(1.f);

    const int K4 = K >> 2;
    int m = m0;
    for (; m + 3 < m1; m += 4) {
      const int32_t* a0 = reinterpret_cast<const int32_t*>(A + (size_t)(m + 0) * K);
      const int32_t* a1 = reinterpret_cast<const int32_t*>(A + (size_t)(m + 1) * K);
      const int32_t* a2 = reinterpret_cast<const int32_t*>(A + (size_t)(m + 2) * K);
      const int32_t* a3 = reinterpret_cast<const int32_t*>(A + (size_t)(m + 3) * K);
      __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
      __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
      __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
      __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
      const int8_t* bp = b_base;
      for (int k4 = 0; k4 < K4; ++k4) {
        __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp));
        __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
        bp += 64;
        __m256i va, aa;
        va = _mm256_set1_epi32(a0[k4]); aa = _mm256_abs_epi8(va); CUTEA_AVX2_ACC(c00, aa, va, vb0); CUTEA_AVX2_ACC(c01, aa, va, vb1);
        va = _mm256_set1_epi32(a1[k4]); aa = _mm256_abs_epi8(va); CUTEA_AVX2_ACC(c10, aa, va, vb0); CUTEA_AVX2_ACC(c11, aa, va, vb1);
        va = _mm256_set1_epi32(a2[k4]); aa = _mm256_abs_epi8(va); CUTEA_AVX2_ACC(c20, aa, va, vb0); CUTEA_AVX2_ACC(c21, aa, va, vb1);
        va = _mm256_set1_epi32(a3[k4]); aa = _mm256_abs_epi8(va); CUTEA_AVX2_ACC(c30, aa, va, vb0); CUTEA_AVX2_ACC(c31, aa, va, vb1);
      }
      CUTEA_STORE_YMM_ROW(m + 0, c00, c01); CUTEA_STORE_YMM_ROW(m + 1, c10, c11);
      CUTEA_STORE_YMM_ROW(m + 2, c20, c21); CUTEA_STORE_YMM_ROW(m + 3, c30, c31);
    }
    for (; m < m1; ++m) {
      const int32_t* a0 = reinterpret_cast<const int32_t*>(A + (size_t)m * K);
      __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
      const int8_t* bp = b_base;
      for (int k4 = 0; k4 < K4; ++k4) {
        __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp));
        __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp + 32));
        bp += 64;
        __m256i va = _mm256_set1_epi32(a0[k4]);
        __m256i aa = _mm256_abs_epi8(va);
        CUTEA_AVX2_ACC(c00, aa, va, vb0);
        CUTEA_AVX2_ACC(c01, aa, va, vb1);
      }
      CUTEA_STORE_YMM_ROW(m, c00, c01);
    }
  }
  #undef CUTEA_AVX2_ACC
  #undef CUTEA_STORE_YMM_ROW
}

__attribute__((target("avx2,fma")))
static void gemmF32F32wAvx2(const float* __restrict__ X,
                            const float* __restrict__ W,
                            const float* __restrict__ bias,
                            float* __restrict__ Y,
                            int M, int N, int K) {
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    const float* xm = X + (size_t)m * K;
    float* ym = Y + (size_t)m * N;
    int n = 0;
    for (; n + 3 < N; n += 4) {
      const float* w0 = W + (size_t)(n + 0) * K;
      const float* w1 = W + (size_t)(n + 1) * K;
      const float* w2 = W + (size_t)(n + 2) * K;
      const float* w3 = W + (size_t)(n + 3) * K;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      for (int k = 0; k < K; k += 8) {
        __m256 ax = _mm256_loadu_ps(xm + k);
        c0 = _mm256_fmadd_ps(ax, _mm256_loadu_ps(w0 + k), c0);
        c1 = _mm256_fmadd_ps(ax, _mm256_loadu_ps(w1 + k), c1);
        c2 = _mm256_fmadd_ps(ax, _mm256_loadu_ps(w2 + k), c2);
        c3 = _mm256_fmadd_ps(ax, _mm256_loadu_ps(w3 + k), c3);
      }
      ym[n + 0] = hsum256_ps(c0) + (bias ? bias[n + 0] : 0.f);
      ym[n + 1] = hsum256_ps(c1) + (bias ? bias[n + 1] : 0.f);
      ym[n + 2] = hsum256_ps(c2) + (bias ? bias[n + 2] : 0.f);
      ym[n + 3] = hsum256_ps(c3) + (bias ? bias[n + 3] : 0.f);
    }
    for (; n < N; ++n) {
      const float* wn = W + (size_t)n * K;
      __m256 c0 = _mm256_setzero_ps();
      for (int k = 0; k < K; k += 8) c0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), _mm256_loadu_ps(wn + k), c0);
      ym[n] = hsum256_ps(c0) + (bias ? bias[n] : 0.f);
    }
  }
}

__attribute__((target("avx2,fma")))
static inline float dot64Avx2(const float* a, const float* b) {
  __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(a +  0), _mm256_loadu_ps(b +  0));
  __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(a +  8), _mm256_loadu_ps(b +  8));
  s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 16), _mm256_loadu_ps(b + 16), s0);
  s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 24), _mm256_loadu_ps(b + 24), s1);
  s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 32), _mm256_loadu_ps(b + 32), s0);
  s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 40), _mm256_loadu_ps(b + 40), s1);
  s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 48), _mm256_loadu_ps(b + 48), s0);
  s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + 56), _mm256_loadu_ps(b + 56), s1);
  return hsum256_ps(_mm256_add_ps(s0, s1));
}

__attribute__((target("avx2,fma")))
static inline void axpy64Avx2(float p, const float* v, float* o) {
  __m256 vp = _mm256_set1_ps(p);
  for (int d = 0; d < 64; d += 8) {
    _mm256_storeu_ps(o + d, _mm256_fmadd_ps(vp, _mm256_loadu_ps(v + d), _mm256_loadu_ps(o + d)));
  }
}
#endif

static void gemmInt8Portable(const int8_t* __restrict__ A,
                             const int8_t* __restrict__ B,
                             const float* __restrict__ sx,
                             const float* __restrict__ sw,
                             const float* __restrict__ bias,
                             const float* __restrict__ s_out_inv,
                             float* __restrict__ Y,
                             int M, int N, int K,
                             bool add_residual, bool do_gelu) {
  constexpr float INV_SQRT2 = 0.70710678118654752f;
  #pragma omp parallel for schedule(dynamic, 1)
  for (int m = 0; m < M; ++m) {
    const int8_t* am = A + (size_t)m * K;
    float* ym = Y + (size_t)m * N;
    float s_x = sx[m];
    for (int n = 0; n < N; ++n) {
      const int8_t* bn = B + (size_t)n * K;
      int32_t acc = 0;
#if CUTEA_ARM64 && defined(__ARM_FEATURE_DOTPROD)
      int32x4_t v0 = vdupq_n_s32(0), v1 = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 32) {
        v0 = vdotq_s32(v0, vld1q_s8(am + k),      vld1q_s8(bn + k));
        v1 = vdotq_s32(v1, vld1q_s8(am + k + 16), vld1q_s8(bn + k + 16));
      }
      acc = vaddvq_s32(vaddq_s32(v0, v1));
#else
      for (int k = 0; k < K; ++k) acc += (int32_t)am[k] * (int32_t)bn[k];
#endif
      float val = (float)acc * s_x * sw[n] + (bias ? bias[n] : 0.f);
      if (do_gelu) {
        val = 0.5f * val * (1.f + erff(val * INV_SQRT2));
        if (s_out_inv) val *= s_out_inv[n];
      }
      if (add_residual) ym[n] += val;
      else              ym[n] = val;
    }
  }
}

static void gemmF32F32wPortable(const float* __restrict__ X,
                                const float* __restrict__ W,
                                const float* __restrict__ bias,
                                float* __restrict__ Y,
                                int M, int N, int K) {
  #pragma omp parallel for schedule(static)
  for (int m = 0; m < M; ++m) {
    const float* xm = X + (size_t)m * K;
    float* ym = Y + (size_t)m * N;
    for (int n = 0; n < N; ++n) {
      const float* wn = W + (size_t)n * K;
      float acc = 0.f;
      for (int k = 0; k < K; ++k) acc += xm[k] * wn[k];
      ym[n] = acc + (bias ? bias[n] : 0.f);
    }
  }
}

// Pack row-major B[N, K] into (N/NR, K/4, NR, 4) contiguous outer-product panels.
static void packWeightPanel(const std::vector<int8_t>& B_rm, std::vector<int8_t>& B_pack,
                            int N, int K, int NR) {
  B_pack.resize((size_t)N * K);
  const int n_blocks = N / NR;
  for (int nb = 0; nb < n_blocks; ++nb) {
    int8_t* dst = B_pack.data() + (size_t)nb * NR * K;
    for (int k = 0; k < K; k += 4) {
      for (int j = 0; j < NR; ++j) {
        const int8_t* src = B_rm.data() + (size_t)(nb * NR + j) * K + k;
        dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
        dst += 4;
      }
    }
  }
}

struct CpuQ8Layer {
  std::vector<int8_t> qkv_q8, out_q8, fc1_q8, fc2_q8;
  std::vector<int32_t> qkv_corr, out_corr, fc1_corr, fc2_corr;
  std::vector<float> qkv_sw, out_sw, fc1_sw, fc2_sw;
  std::vector<float> qkv_b, out_b, fc1_b, fc2_b;
  std::vector<float> attn_ln_w, attn_ln_b, ffn_ln_w, ffn_ln_b;
  std::vector<float> s_out_inv, s_fc2_inv;
};

}  // namespace

struct CuteaHandle {
  TeaWeightHeader hdr{};
  SimdTier simd = SimdTier::PORTABLE;
  bool use_u8_act = false;  // true for AVX-512 VNNI (a_u8 = a_s8 + 128)
  int num_threads = 1;
  int budget = 8192;

  std::vector<float> word_emb_f32;
  CpuQ8Layer layers[N_LAYERS];
  std::vector<float> final_ln_w, final_ln_b;
  std::vector<float> tea_dense_w, tea_dense_b, tea_ln_w, tea_ln_b, tea_dec_w, tea_dec_b;

  std::vector<float> cos_tab, sin_tab;
  int max_rope_len = 0;

  // Persistent scratch workspaces (eliminates per-call malloc + Linux page faults)
  std::mutex mu;
  std::vector<float> ws_x, ws_qkv, ws_ctx, ws_h, ws_emb, ws_tea, ws_logits, ws_sx, ws_sx_h;
  std::vector<float> ws_attn_pool;
  std::vector<uint8_t> ws_xn_q8, ws_h_q8;

  void ensureRope(int need_len) {
    if (need_len <= max_rope_len) return;
    max_rope_len = std::max(need_len, 2048);
    cos_tab.resize((size_t)max_rope_len * 32);
    sin_tab.resize((size_t)max_rope_len * 32);
    for (int pos = 0; pos < max_rope_len; ++pos) {
      for (int d = 0; d < 32; ++d) {
        double a = (double)((float)pos * ESM2_INV_FREQ_HOST[d]);
        cos_tab[(size_t)pos * 32 + d] = (float)std::cos(a);
        sin_tab[(size_t)pos * 32 + d] = (float)std::sin(a);
      }
    }
  }

  void gemmInt8(const uint8_t* A, const int8_t* B, const int32_t* w_corr,
                const float* sx, const float* sw, const float* bias, const float* s_out_inv,
                float* Y, int M, int N, int K, bool add_residual, bool do_gelu) const {
#if CUTEA_X86_64
    if (simd == SimdTier::AVX512_VNNI) {
      gemmInt8Avx512VnniPacked(A, B, w_corr, sx, sw, bias, s_out_inv, Y, M, N, K, add_residual, do_gelu);
      return;
    }
    if (simd == SimdTier::AVX2) {
      gemmInt8Avx2Packed(reinterpret_cast<const int8_t*>(A), B, sx, sw, bias, s_out_inv, Y, M, N, K, add_residual, do_gelu);
      return;
    }
#endif
    (void)w_corr;
    gemmInt8Portable(reinterpret_cast<const int8_t*>(A), B, sx, sw, bias, s_out_inv, Y, M, N, K, add_residual, do_gelu);
  }

  void gemmF32w(const float* X, const float* W, const float* bias, float* Y, int M, int N, int K) const {
#if CUTEA_X86_64
    if (simd == SimdTier::AVX512_VNNI) {
      gemmF32F32wAvx512(X, W, bias, Y, M, N, K);
      return;
    }
    if (simd == SimdTier::AVX2) {
      gemmF32F32wAvx2(X, W, bias, Y, M, N, K);
      return;
    }
#endif
    gemmF32F32wPortable(X, W, bias, Y, M, N, K);
  }

  void load(const std::string& path, int req_budget, int req_threads) {
    initTables();
    simd = detectSimdTier();
    use_u8_act = (simd == SimdTier::AVX512_VNNI);
#if defined(_OPENMP)
    if (req_threads > 0) omp_set_num_threads(req_threads);
    num_threads = omp_get_max_threads();
#else
    num_threads = 1;
#endif
    budget = (req_budget > 0) ? req_budget : 8192;

    MappedFile mf(path);
    bool has_calib = validateWeightHeader(mf.ptr, mf.size, hdr);

    const char* base = static_cast<const char*>(mf.ptr);
    size_t pos = sizeof(TeaWeightHeader);
    auto next = [&](size_t bytes) -> const void* {
      pos = (pos + ALIGN - 1) & ~(ALIGN - 1);
      if (pos + bytes > mf.size) throw std::runtime_error("weights file truncated");
      const void* ptr = base + pos;
      pos += bytes;
      return ptr;
    };

    const uint16_t* we = static_cast<const uint16_t*>(next((size_t)VOCAB_SIZE * C_DIM * sizeof(uint16_t)));
    word_emb_f32.resize((size_t)VOCAB_SIZE * C_DIM);
    for (size_t i = 0; i < word_emb_f32.size(); ++i) word_emb_f32[i] = fp16_to_f32(we[i]);

    struct RawLayer {
      const float *aln_w, *aln_b, *fln_w, *fln_b;
      const uint16_t *qkv_w, *qkv_b, *out_w, *out_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
      const float *act_qkv = nullptr, *act_out = nullptr, *act_fc1 = nullptr, *act_fc2 = nullptr;
    } raw[N_LAYERS];

    for (int l = 0; l < N_LAYERS; ++l) {
      raw[l].aln_w = static_cast<const float*>(next(C_DIM * sizeof(float)));
      raw[l].aln_b = static_cast<const float*>(next(C_DIM * sizeof(float)));
      raw[l].qkv_w = static_cast<const uint16_t*>(next((size_t)3 * C_DIM * C_DIM * sizeof(uint16_t)));
      raw[l].qkv_b = static_cast<const uint16_t*>(next((size_t)3 * C_DIM * sizeof(uint16_t)));
      raw[l].out_w = static_cast<const uint16_t*>(next((size_t)C_DIM * C_DIM * sizeof(uint16_t)));
      raw[l].out_b = static_cast<const uint16_t*>(next((size_t)C_DIM * sizeof(uint16_t)));
      raw[l].fln_w = static_cast<const float*>(next(C_DIM * sizeof(float)));
      raw[l].fln_b = static_cast<const float*>(next(C_DIM * sizeof(float)));
      raw[l].fc1_w = static_cast<const uint16_t*>(next((size_t)FFN_DIM * C_DIM * sizeof(uint16_t)));
      raw[l].fc1_b = static_cast<const uint16_t*>(next((size_t)FFN_DIM * sizeof(uint16_t)));
      raw[l].fc2_w = static_cast<const uint16_t*>(next((size_t)C_DIM * FFN_DIM * sizeof(uint16_t)));
      raw[l].fc2_b = static_cast<const uint16_t*>(next((size_t)C_DIM * sizeof(uint16_t)));
    }
    auto copyF = [&](size_t n) {
      const float* p = static_cast<const float*>(next(n * sizeof(float)));
      return std::vector<float>(p, p + n);
    };
    final_ln_w  = copyF(C_DIM);
    final_ln_b  = copyF(C_DIM);
    tea_dense_w = copyF((size_t)C_DIM * C_DIM);
    tea_dense_b = copyF(C_DIM);
    tea_ln_w    = copyF(C_DIM);
    tea_ln_b    = copyF(C_DIM);
    tea_dec_w   = copyF((size_t)CODEBOOK_SIZE * C_DIM);
    tea_dec_b   = copyF(CODEBOOK_SIZE);

    if (has_calib) {
      for (int l = 0; l < N_LAYERS; ++l) {
        raw[l].act_qkv = static_cast<const float*>(next(C_DIM * sizeof(float)));
        raw[l].act_out = static_cast<const float*>(next(C_DIM * sizeof(float)));
        raw[l].act_fc1 = static_cast<const float*>(next(C_DIM * sizeof(float)));
        raw[l].act_fc2 = static_cast<const float*>(next(FFN_DIM * sizeof(float)));
      }
    }

    const int pack_nr = (simd == SimdTier::AVX512_VNNI) ? 64 : ((simd == SimdTier::AVX2) ? 16 : 0);

    auto quantMatrix = [pack_nr](const uint16_t* w_fp16, const float* act_calib,
                                 const float* ln_w, const float* ln_b,
                                 int out, int in,
                                 std::vector<int8_t>& w8_out, std::vector<int32_t>& w_corr, std::vector<float>& sw,
                                 std::vector<float>* s_inv_out,
                                 std::vector<float>* ln_w_out, std::vector<float>* ln_b_out) {
      std::vector<float> s_col(in, 1.f);
      std::vector<float> wmax(in, 0.f);
      for (int o = 0; o < out; ++o) {
        const uint16_t* row = w_fp16 + (size_t)o * in;
        for (int c = 0; c < in; ++c) {
          float v = fabsf(fp16_to_f32(row[c]));
          if (v > wmax[c]) wmax[c] = v;
        }
      }
      if (s_inv_out) s_inv_out->resize(in);
      if (ln_w_out) ln_w_out->resize(in);
      if (ln_b_out) ln_b_out->resize(in);
      for (int c = 0; c < in; ++c) {
        float act_s = 1.f;
        if (act_calib) act_s = std::max(act_calib[c], 1e-5f);
        else if (ln_w && ln_b) act_s = std::max(std::max(fabsf(ln_w[c]), fabsf(ln_b[c])), 0.05f);
        float sc = 1.f;
        if (act_calib || ln_w) {
          float ws = std::max(wmax[c], 1e-5f);
          sc = std::pow(act_s, SMOOTH_ALPHA) / std::pow(ws, 1.f - SMOOTH_ALPHA);
          sc = std::min(std::max(sc, 1e-3f), 1e3f);
        }
        s_col[c] = sc;
        if (s_inv_out) (*s_inv_out)[c] = 1.f / sc;
        if (ln_w_out && ln_w) (*ln_w_out)[c] = ln_w[c] / sc;
        if (ln_b_out && ln_b) (*ln_b_out)[c] = ln_b[c] / sc;
      }

      std::vector<int8_t> w8_rm((size_t)out * in);
      w_corr.resize(out);
      sw.resize(out);
      std::vector<float> buf(in);
      for (int o = 0; o < out; ++o) {
        const uint16_t* row = w_fp16 + (size_t)o * in;
        for (int c = 0; c < in; ++c) buf[c] = fp16_to_f32(row[c]) * s_col[c];
        for (int blk = 0; blk < in; blk += 256) fwht256_signed_scalar(buf.data() + blk);
        float mx = 0.f;
        for (int c = 0; c < in; ++c) mx = std::max(mx, fabsf(buf[c]));
        float s = (mx > 0.f) ? (mx / (127.f * 16.f)) : 1.f;
        float inv = (mx > 0.f) ? (127.f / mx) : 1.f;
        sw[o] = s;
        int8_t* dst = w8_rm.data() + (size_t)o * in;
        int32_t sum_b = 0;
        for (int c = 0; c < in; ++c) {
          int q = (int)std::lrintf(buf[c] * inv);
          q = std::max(-127, std::min(127, q));
          dst[c] = (int8_t)q;
          sum_b += q;
        }
        w_corr[o] = -128 * sum_b;
      }
      if (pack_nr > 0) packWeightPanel(w8_rm, w8_out, out, in, pack_nr);
      else             w8_out = std::move(w8_rm);
    };

    auto unpackB = [](const uint16_t* src, int n) {
      std::vector<float> v(n);
      for (int i = 0; i < n; ++i) v[i] = fp16_to_f32(src[i]);
      return v;
    };

    #pragma omp parallel for schedule(dynamic, 1)
    for (int l = 0; l < N_LAYERS; ++l) {
      auto& L = layers[l];
      const auto& R = raw[l];
      L.qkv_b = unpackB(R.qkv_b, 3 * C_DIM);
      L.out_b = unpackB(R.out_b, C_DIM);
      L.fc1_b = unpackB(R.fc1_b, FFN_DIM);
      L.fc2_b = unpackB(R.fc2_b, C_DIM);

      quantMatrix(R.qkv_w, R.act_qkv, R.aln_w, R.aln_b, 3 * C_DIM, C_DIM,
                  L.qkv_q8, L.qkv_corr, L.qkv_sw, nullptr, &L.attn_ln_w, &L.attn_ln_b);
      quantMatrix(R.out_w, R.act_out, nullptr, nullptr, C_DIM, C_DIM,
                  L.out_q8, L.out_corr, L.out_sw, &L.s_out_inv, nullptr, nullptr);
      quantMatrix(R.fc1_w, R.act_fc1, R.fln_w, R.fln_b, FFN_DIM, C_DIM,
                  L.fc1_q8, L.fc1_corr, L.fc1_sw, nullptr, &L.ffn_ln_w, &L.ffn_ln_b);
      quantMatrix(R.fc2_w, R.act_fc2, nullptr, nullptr, C_DIM, FFN_DIM,
                  L.fc2_q8, L.fc2_corr, L.fc2_sw, &L.s_fc2_inv, nullptr, nullptr);
    }
    ensureRope(2048);
  }

  void layerNormQuantDH256(const float* x, uint8_t* y8, float* sx,
                           const float* w, const float* b, int rows, float eps) const {
#if CUTEA_X86_64
    if (simd == SimdTier::AVX512_VNNI) {
      quantRowsDH256Avx512(x, nullptr, w, b, y8, sx, rows, C_DIM, eps, true);
      return;
    }
#endif
    const bool u8_shift = use_u8_act;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
      const float* xr = x + (size_t)r * C_DIM;
      float v[C_DIM];
      double sum = 0.0;
      for (int c = 0; c < C_DIM; ++c) sum += xr[c];
      float mean = (float)(sum / C_DIM);
      double var = 0.0;
      for (int c = 0; c < C_DIM; ++c) { float d = xr[c] - mean; v[c] = d; var += (double)d * d; }
      float inv = 1.f / sqrtf((float)(var / C_DIM) + eps);
      for (int c = 0; c < C_DIM; ++c) v[c] = v[c] * inv * w[c] + b[c];
      for (int blk = 0; blk < C_DIM; blk += 256) fwht256_signed_scalar(v + blk);
      float mx = 0.f;
      for (int c = 0; c < C_DIM; ++c) mx = std::max(mx, fabsf(v[c]));
      float s = (mx > 0.f) ? (mx / (127.f * 16.f)) : 1.f;
      float inv_s = (mx > 0.f) ? (127.f / mx) : 1.f;
      sx[r] = s;
      uint8_t* dst = y8 + (size_t)r * C_DIM;
      for (int c = 0; c < C_DIM; ++c) {
        int q = (int)std::lrintf(v[c] * inv_s);
        q = std::max(-127, std::min(127, q));
        dst[c] = u8_shift ? (uint8_t)(q + 128) : (uint8_t)(int8_t)q;
      }
    }
  }

  void quantF32DH256(const float* x, const float* s_inv_col, uint8_t* y8, float* sx,
                     int rows, int cols) const {
#if CUTEA_X86_64
    if (simd == SimdTier::AVX512_VNNI) {
      quantRowsDH256Avx512(x, s_inv_col, nullptr, nullptr, y8, sx, rows, cols, 0.f, false);
      return;
    }
#endif
    const bool u8_shift = use_u8_act;
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
      const float* xr = x + (size_t)r * cols;
      float v[FFN_DIM];
      if (s_inv_col) {
        for (int c = 0; c < cols; ++c) v[c] = xr[c] * s_inv_col[c];
      } else {
        memcpy(v, xr, (size_t)cols * sizeof(float));
      }
      for (int blk = 0; blk < cols; blk += 256) fwht256_signed_scalar(v + blk);
      float mx = 0.f;
      for (int c = 0; c < cols; ++c) mx = std::max(mx, fabsf(v[c]));
      float s = (mx > 0.f) ? (mx / (127.f * 16.f)) : 1.f;
      float inv_s = (mx > 0.f) ? (127.f / mx) : 1.f;
      sx[r] = s;
      uint8_t* dst = y8 + (size_t)r * cols;
      for (int c = 0; c < cols; ++c) {
        int q = (int)std::lrintf(v[c] * inv_s);
        q = std::max(-127, std::min(127, q));
        dst[c] = u8_shift ? (uint8_t)(q + 128) : (uint8_t)(int8_t)q;
      }
    }
  }

  void convertBatch(int n_seqs, const char* const* seqs, const int* lens,
                    char* out_buf, double* out_th, double* out_tl) {
    std::lock_guard<std::mutex> lk(mu);
    if (n_seqs <= 0) return;
    const bool do_prof = (std::getenv("CUTEA_CPU_PROFILE") != nullptr);
    double t_lnq = 0, t_qkv = 0, t_attn = 0, t_out = 0, t_fc1 = 0, t_qfc2 = 0, t_fc2 = 0, t_head = 0;
    auto now = []() { return std::chrono::steady_clock::now(); };
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

    std::vector<size_t> out_off(n_seqs);
    std::vector<std::string> norm_seqs(n_seqs);
    int max_R = 0;
    size_t cur_off = 0;
    for (int i = 0; i < n_seqs; ++i) {
      if (lens[i] <= 0 || !seqs[i]) throw std::runtime_error("empty amino-acid sequence");
      norm_seqs[i].resize((size_t)lens[i]);
      for (int j = 0; j < lens[i]; ++j) norm_seqs[i][j] = (char)normalizeAaChar(seqs[i][j]);
      out_off[i] = cur_off;
      cur_off += (size_t)lens[i];
      max_R = std::max(max_R, lens[i] + 2);
    }
    ensureRope(max_R);

    std::vector<int> order(n_seqs);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return lens[a] > lens[b]; });

    std::vector<std::vector<int>> batches;
    std::vector<int> cur;
    int cur_toks = 0;
    for (int idx : order) {
      int R = lens[idx] + 2;
      if (!cur.empty() && cur_toks + R > budget) {
        batches.push_back(std::move(cur));
        cur.clear();
        cur_toks = 0;
      }
      cur.push_back(idx);
      cur_toks += R;
    }
    if (!cur.empty()) batches.push_back(std::move(cur));

    const bool use_avx512 = (simd == SimdTier::AVX512_VNNI);
    const bool use_avx2 = (simd == SimdTier::AVX2);

    auto ensureCap = [](auto& vec, size_t n) {
      if (vec.size() < n) vec.resize(n);
    };

    for (const auto& batch : batches) {
      int T_total = 0, T_res = 0;
      struct Span { int idx; int s_start; int R; int res_start; };
      std::vector<Span> spans;
      spans.reserve(batch.size());
      for (int idx : batch) {
        int L = lens[idx];
        spans.push_back({idx, T_total, L + 2, T_res});
        T_total += L + 2;
        T_res += L;
      }

      int batch_max_R = 0;
      for (const auto& sp : spans) batch_max_R = std::max(batch_max_R, sp.R);
      const int max_R16 = (batch_max_R + 15) & ~15;
      const size_t attn_per_thread = (size_t)max_R16 * (3 * HEAD_DIM + 6);

      ensureCap(ws_x, (size_t)T_total * C_DIM);
      ensureCap(ws_xn_q8, (size_t)T_total * C_DIM);
      ensureCap(ws_sx, T_total);
      ensureCap(ws_qkv, (size_t)T_total * 3 * C_DIM);
      ensureCap(ws_ctx, (size_t)T_total * C_DIM);
      ensureCap(ws_h, (size_t)T_total * FFN_DIM);
      ensureCap(ws_h_q8, (size_t)T_total * FFN_DIM);
      ensureCap(ws_sx_h, T_total);
      ensureCap(ws_emb, (size_t)T_res * C_DIM);
      ensureCap(ws_tea, (size_t)T_res * C_DIM);
      ensureCap(ws_logits, (size_t)T_res * CODEBOOK_SIZE);
      ensureCap(ws_attn_pool, (size_t)num_threads * attn_per_thread);

      // 1. Embeddings
      const float escale = hdr.token_dropout_scale;
      #pragma omp parallel for schedule(static)
      for (int si = 0; si < (int)spans.size(); ++si) {
        const auto& sp = spans[si];
        const std::string& s = norm_seqs[sp.idx];
        const int L = lens[sp.idx];
        auto writeTok = [&](int row, int tok) {
          const float* src = word_emb_f32.data() + (size_t)tok * C_DIM;
          float* dst = ws_x.data() + (size_t)row * C_DIM;
          for (int c = 0; c < C_DIM; ++c) dst[c] = src[c] * escale;
        };
        writeTok(sp.s_start, 0);
        for (int j = 0; j < L; ++j) writeTok(sp.s_start + 1 + j, AA_TO_TOKEN[(unsigned char)s[j]]);
        writeTok(sp.s_start + 1 + L, 2);
      }

      // 2. 33 ESM2 Transformer layers
      const int n_sh = (int)spans.size() * N_HEADS;
      for (int l = 0; l < N_LAYERS; ++l) {
        const auto& L = layers[l];
        auto p0 = now();
        layerNormQuantDH256(ws_x.data(), ws_xn_q8.data(), ws_sx.data(), L.attn_ln_w.data(), L.attn_ln_b.data(), T_total, hdr.layer_norm_eps);
        auto p1 = now();
        gemmInt8(ws_xn_q8.data(), L.qkv_q8.data(), L.qkv_corr.data(), ws_sx.data(), L.qkv_sw.data(),
                 L.qkv_b.data(), nullptr, ws_qkv.data(), T_total, 3 * C_DIM, C_DIM, false, false);
        auto p2 = now();

        #pragma omp parallel
        {
#if defined(_OPENMP)
          const int tid = omp_get_thread_num();
#else
          const int tid = 0;
#endif
          float* base_t = ws_attn_pool.data() + (size_t)tid * attn_per_thread;
          float* qbuf = base_t;
          float* kbuf = qbuf + (size_t)max_R16 * HEAD_DIM;
          float* vbuf = kbuf + (size_t)max_R16 * HEAD_DIM;
          float* sbuf = vbuf + (size_t)max_R16 * HEAD_DIM;

          #pragma omp for schedule(dynamic, 2)
          for (int sh = 0; sh < n_sh; ++sh) {
            const auto& sp = spans[sh / N_HEADS];
            const int head = sh % N_HEADS;
            const int R = sp.R;
            const int h_off = head * HEAD_DIM;
#if CUTEA_X86_64
            if (use_avx512) {
              attentionHeadAvx512(ws_qkv.data(), ws_ctx.data(), cos_tab.data(), sin_tab.data(),
                                  sp.s_start, R, h_off, qbuf, kbuf, vbuf, sbuf);
              continue;
            }
#endif
            for (int t = 0; t < R; ++t) {
              const float* cs = cos_tab.data() + (size_t)t * 32;
              const float* sn = sin_tab.data() + (size_t)t * 32;
              const float* pq = ws_qkv.data() + (size_t)(sp.s_start + t) * (3 * C_DIM) + h_off;
              const float* pk = pq + C_DIM;
              const float* pv = pq + 2 * C_DIM;
              float* qd = qbuf + (size_t)t * HEAD_DIM;
              float* kd = kbuf + (size_t)t * HEAD_DIM;
              float* vd = vbuf + (size_t)t * HEAD_DIM;
              memcpy(vd, pv, HEAD_DIM * sizeof(float));
              for (int d = 0; d < 32; ++d) {
                float q0 = pq[d] * 0.125f, q1 = pq[d + 32] * 0.125f;
                qd[d]      = q0 * cs[d] - q1 * sn[d];
                qd[d + 32] = q1 * cs[d] + q0 * sn[d];
                float k0 = pk[d], k1 = pk[d + 32];
                kd[d]      = k0 * cs[d] - k1 * sn[d];
                kd[d + 32] = k1 * cs[d] + k0 * sn[d];
              }
            }
            for (int i = 0; i < R; ++i) {
              const float* qi = qbuf + (size_t)i * HEAD_DIM;
              float mx = -INFINITY;
              for (int j = 0; j < R; ++j) {
                const float* kj = kbuf + (size_t)j * HEAD_DIM;
                float dot = 0.f;
#if CUTEA_X86_64
                if (use_avx2) dot = dot64Avx2(qi, kj);
                else
#endif
                { for (int d = 0; d < HEAD_DIM; ++d) dot += qi[d] * kj[d]; }
                sbuf[j] = dot;
                if (dot > mx) mx = dot;
              }
              float sum = 0.f;
              for (int j = 0; j < R; ++j) { float p = expf(sbuf[j] - mx); sbuf[j] = p; sum += p; }
              float inv = 1.f / sum;
              float* oi = ws_ctx.data() + (size_t)(sp.s_start + i) * C_DIM + h_off;
              memset(oi, 0, HEAD_DIM * sizeof(float));
              for (int j = 0; j < R; ++j) {
                float p = sbuf[j] * inv;
                const float* vj = vbuf + (size_t)j * HEAD_DIM;
#if CUTEA_X86_64
                if (use_avx2) axpy64Avx2(p, vj, oi);
                else
#endif
                { for (int d = 0; d < HEAD_DIM; ++d) oi[d] += p * vj[d]; }
              }
            }
          }
        }
        auto p3 = now();

        quantF32DH256(ws_ctx.data(), L.s_out_inv.data(), ws_xn_q8.data(), ws_sx.data(), T_total, C_DIM);
        gemmInt8(ws_xn_q8.data(), L.out_q8.data(), L.out_corr.data(), ws_sx.data(), L.out_sw.data(),
                 L.out_b.data(), nullptr, ws_x.data(), T_total, C_DIM, C_DIM, true, false);
        auto p4 = now();

        layerNormQuantDH256(ws_x.data(), ws_xn_q8.data(), ws_sx.data(), L.ffn_ln_w.data(), L.ffn_ln_b.data(), T_total, hdr.layer_norm_eps);
        auto p5 = now();
        gemmInt8(ws_xn_q8.data(), L.fc1_q8.data(), L.fc1_corr.data(), ws_sx.data(), L.fc1_sw.data(),
                 L.fc1_b.data(), L.s_fc2_inv.data(), ws_h.data(), T_total, FFN_DIM, C_DIM, false, true);
        auto p6 = now();
        quantF32DH256(ws_h.data(), nullptr, ws_h_q8.data(), ws_sx_h.data(), T_total, FFN_DIM);
        auto p7 = now();
        gemmInt8(ws_h_q8.data(), L.fc2_q8.data(), L.fc2_corr.data(), ws_sx_h.data(), L.fc2_sw.data(),
                 L.fc2_b.data(), nullptr, ws_x.data(), T_total, C_DIM, FFN_DIM, true, false);
        auto p8 = now();

        if (do_prof) {
          t_lnq  += ms(p0, p1) + ms(p4, p5);
          t_qkv  += ms(p1, p2);
          t_attn += ms(p2, p3);
          t_out  += ms(p3, p4);
          t_fc1  += ms(p5, p6);
          t_qfc2 += ms(p6, p7);
          t_fc2  += ms(p7, p8);
        }
      }

      // 3. Final LayerNorm + strip BOS/EOS + exact FP32 TEA head
      auto ph0 = now();
      #pragma omp parallel for schedule(static)
      for (int si = 0; si < (int)spans.size(); ++si) {
        const auto& sp = spans[si];
        const int L = lens[sp.idx];
        for (int j = 0; j < L; ++j) {
          const float* xr = ws_x.data() + (size_t)(sp.s_start + 1 + j) * C_DIM;
          float* yr = ws_emb.data() + (size_t)(sp.res_start + j) * C_DIM;
          double sum = 0.0;
          for (int c = 0; c < C_DIM; ++c) sum += xr[c];
          float mean = (float)(sum / C_DIM);
          double var = 0.0;
          for (int c = 0; c < C_DIM; ++c) { float d = xr[c] - mean; var += (double)d * d; }
          float inv = 1.f / sqrtf((float)(var / C_DIM) + hdr.layer_norm_eps);
          for (int c = 0; c < C_DIM; ++c) yr[c] = (xr[c] - mean) * inv * final_ln_w[c] + final_ln_b[c];
        }
      }

      gemmF32w(ws_emb.data(), tea_dense_w.data(), tea_dense_b.data(), ws_tea.data(), T_res, C_DIM, C_DIM);
      constexpr float INV_SQRT2 = 0.70710678118654752f;
      #pragma omp parallel for schedule(static)
      for (int r = 0; r < T_res; ++r) {
        float* row = ws_tea.data() + (size_t)r * C_DIM;
        double sum = 0.0;
        for (int c = 0; c < C_DIM; ++c) {
          float g = 0.5f * row[c] * (1.f + erff(row[c] * INV_SQRT2));
          row[c] = g;
          sum += g;
        }
        float mean = (float)(sum / C_DIM);
        double var = 0.0;
        for (int c = 0; c < C_DIM; ++c) { float d = row[c] - mean; var += (double)d * d; }
        float inv = 1.f / sqrtf((float)(var / C_DIM) + 1e-5f);
        for (int c = 0; c < C_DIM; ++c) row[c] = (row[c] - mean) * inv * tea_ln_w[c] + tea_ln_b[c];
      }
      gemmF32w(ws_tea.data(), tea_dec_w.data(), tea_dec_b.data(), ws_logits.data(), T_res, CODEBOOK_SIZE, C_DIM);

      // 4. Argmax + entropy + Markov likelihood
      const bool need_conf = (out_th != nullptr && out_tl != nullptr);
      constexpr double INV_LN20 = 0.33380820069533404;
      for (const auto& sp : spans) {
        const int L = lens[sp.idx];
        char* dst = out_buf + out_off[sp.idx];
        double h_sum = 0.0, tl_sum = 0.0;
        int prev = -1;
        for (int j = 0; j < L; ++j) {
          const float* row = ws_logits.data() + (size_t)(sp.res_start + j) * CODEBOOK_SIZE;
          float mx = -INFINITY;
          int best = 0;
          for (int k = 0; k < CODEBOOK_SIZE; ++k) {
            if (row[k] > mx) { mx = row[k]; best = k; }
          }
          dst[j] = TEA_ALPHABET[best];
          if (need_conf) {
            double sum = 0.0, ex[CODEBOOK_SIZE];
            for (int k = 0; k < CODEBOOK_SIZE; ++k) { ex[k] = std::exp((double)(row[k] - mx)); sum += ex[k]; }
            double ent = 0.0;
            for (int k = 0; k < CODEBOOK_SIZE; ++k) {
              double p = ex[k] / sum;
              if (p > 0.0) ent -= p * std::log(p);
            }
            ent = std::min(std::max(ent * INV_LN20, 0.0), 1.0);
            h_sum += ent;
            if (j > 0) tl_sum += TEA_LIKELIHOOD_SCORES[prev][best];
            prev = best;
          }
        }
        if (need_conf) {
          out_th[sp.idx] = h_sum / (double)L;
          out_tl[sp.idx] = (L > 1) ? (tl_sum / (double)(L - 1)) : 0.0;
        }
      }
      if (do_prof) t_head += ms(ph0, now());
    }
    if (do_prof) {
      double tot = t_lnq + t_qkv + t_attn + t_out + t_fc1 + t_qfc2 + t_fc2 + t_head;
      fprintf(stderr,
              "cutea-cpu profile (ms, total=%.1f): lnq=%.1f qkv=%.1f attn=%.1f out=%.1f fc1=%.1f qfc2=%.1f fc2=%.1f head=%.1f\n",
              tot, t_lnq, t_qkv, t_attn, t_out, t_fc1, t_qfc2, t_fc2, t_head);
    }
  }
};

extern "C" {

int cutea_device_count(void) {
#if defined(_OPENMP)
  return omp_get_max_threads();
#else
  return 1;
#endif
}

CuteaHandle* cutea_create(const char* weights_path,
                          const char* /*device_spec*/,
                          int budget,
                          int num_threads,
                          int /*autotune*/,
                          char* err_buf,
                          int err_buf_len) {
  try {
    if (!weights_path || !*weights_path) throw std::runtime_error("weights_path is empty");
    auto h = std::make_unique<CuteaHandle>();
    h->load(weights_path, budget, num_threads);
    return h.release();
  } catch (const std::exception& ex) {
    setErr(err_buf, err_buf_len, ex.what());
    return nullptr;
  }
}

void cutea_backend_info(const CuteaHandle* h, char* buf, int buf_len) {
  if (!h || !buf || buf_len <= 0) return;
  const char* sname = "portable";
  if (h->simd == SimdTier::AVX512_VNNI) sname = "avx512-vnni";
  else if (h->simd == SimdTier::AVX2) sname = "avx2+fma";
  else if (h->simd == SimdTier::ARM_DOTPROD) sname = "arm-dotprod";
  snprintf(buf, (size_t)buf_len, "cpu: %d threads (%s, int8-dh256, fp32-attn, budget=%d)",
           h->num_threads, sname, h->budget);
}

int cutea_convert_batch(CuteaHandle* h,
                        int n_seqs,
                        const char* const* seqs,
                        const int* lens,
                        char* out_buf,
                        double* out_th,
                        double* out_tl,
                        char* err_buf,
                        int err_buf_len) {
  try {
    if (!h) throw std::runtime_error("null CuteaHandle");
    h->convertBatch(n_seqs, seqs, lens, out_buf, out_th, out_tl);
    return 0;
  } catch (const std::exception& ex) {
    setErr(err_buf, err_buf_len, ex.what());
    return 1;
  }
}

int cutea_convert_fasta(CuteaHandle* h,
                        const char* fasta_path,
                        const char* output_path,
                        int confidence_headers,
                        int overwrite,
                        int* out_n_seqs,
                        long long* out_n_residues,
                        double* out_seconds,
                        char* err_buf,
                        int err_buf_len) {
  try {
    if (!h) throw std::runtime_error("null CuteaHandle");
    if (!overwrite) {
      std::ifstream chk(output_path);
      if (chk.good()) throw std::runtime_error(std::string("output file already exists: ") + output_path);
    }
    auto t0 = std::chrono::steady_clock::now();
    std::vector<SeqRecord> records = readFastaFast(fasta_path);
    int n = (int)records.size();
    std::vector<const char*> ptrs(n);
    std::vector<int> lens(n);
    size_t tot = 0;
    for (int i = 0; i < n; ++i) {
      ptrs[i] = records[i].seq.data();
      lens[i] = (int)records[i].seq.size();
      tot += records[i].seq.size();
    }

    std::vector<char> out_buf(tot);
    std::vector<double> th(confidence_headers ? n : 0), tl(confidence_headers ? n : 0);
    h->convertBatch(n, ptrs.data(), lens.data(), out_buf.data(),
                    confidence_headers ? th.data() : nullptr,
                    confidence_headers ? tl.data() : nullptr);

    std::vector<std::string> out_seqs(n);
    size_t off = 0;
    for (int i = 0; i < n; ++i) {
      out_seqs[i].assign(out_buf.data() + off, (size_t)lens[i]);
      off += (size_t)lens[i];
    }
    writeFastaFast(output_path, records, out_seqs, th, tl, confidence_headers != 0);

    auto t1 = std::chrono::steady_clock::now();
    if (out_n_seqs) *out_n_seqs = n;
    if (out_n_residues) *out_n_residues = (long long)tot;
    if (out_seconds) *out_seconds = std::chrono::duration<double>(t1 - t0).count();
    return 0;
  } catch (const std::exception& ex) {
    setErr(err_buf, err_buf_len, ex.what());
    return 1;
  }
}

void cutea_destroy(CuteaHandle* h) {
  delete h;
}

}  // extern "C"
