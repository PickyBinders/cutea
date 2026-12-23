// cuTEA: Ultra-Fast Pure CUDA/C++ TEA Sequence Converter
// Architecture: ESM2-650M (33 layers, C=1280, H=20, D=64, FFN=5120)
//               + TEA Head (Linear 1280->1280, exact GELU, LayerNorm, Linear 1280->20)
//
// Single Unified Mode (zero precision flags):
//   - SM 8.0 / 8.9 (Ampere / Ada): Pure-PTX W8A8 INT8 Tensor Core GEMM with warp-shuffle
//     DH256 Walsh-Hadamard rotation + calibrated SmoothQuant (alpha=0.50) + FP32-score FA2
//     (~99.0% exact letter match, ~2.7-3.5x faster than PyTorch; auto budget 16384 A100 / 6144 L40S)
//   - SM >= 9.0 (Hopper / Blackwell): cuBLASLt WGMMA FP16 + exact erff GELU + FP32-score FA2
//     (~99.86-99.88% exact letter match, ~2.5-3.6x faster than PyTorch)
//   - Native multi-GPU length-balanced sharding (--gpus=all or --gpus=0,1,...)

#include "cutea_api.h"
#include "cutea_common.h"
#include "flash_varlen.cuh"
#include "gemm_w8a8.cuh"
#include "tea_likelihood.h"

#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using namespace cutea_common;

#define CK(call)                                                                          \
  do {                                                                                    \
    cudaError_t _e = (call);                                                              \
    if (_e != cudaSuccess) {                                                              \
      throw std::runtime_error(std::string("cutea CUDA error ") + __FILE__ + ":" +        \
                               std::to_string(__LINE__) + ": " +                          \
                               cudaGetErrorString(_e));                                   \
    }                                                                                     \
  } while (0)

#define CB(call)                                                                          \
  do {                                                                                    \
    cublasStatus_t _s = (call);                                                           \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                                    \
      throw std::runtime_error(std::string("cutea cuBLAS error ") + __FILE__ + ":" +      \
                               std::to_string(__LINE__) + ": status " +                   \
                               std::to_string((int)_s));                                  \
    }                                                                                     \
  } while (0)

struct LayerWeights {
  const float* attn_ln_w = nullptr;
  const float* attn_ln_b = nullptr;
  const __half* qkv_w = nullptr;
  const __half* qkv_b = nullptr;
  const __half* out_w = nullptr;
  const __half* out_b = nullptr;
  const float* ffn_ln_w = nullptr;
  const float* ffn_ln_b = nullptr;
  const __half* fc1_w = nullptr;
  const __half* fc1_b = nullptr;
  const __half* fc2_w = nullptr;
  const __half* fc2_b = nullptr;

  // Calibrated activation channel absmaxes (CUTEA001 v2)
  const float* act_qkv = nullptr;
  const float* act_out = nullptr;
  const float* act_fc1 = nullptr;
  const float* act_fc2 = nullptr;

  // DH256-rotated SmoothQuant INT8 weights + scales (used on SM 8.0 / 8.9)
  uint8_t* qkv_q8 = nullptr;   float* qkv_sw = nullptr;
  uint8_t* out_q8 = nullptr;   float* out_sw = nullptr;
  uint8_t* fc1_q8 = nullptr;   float* fc1_sw = nullptr;
  uint8_t* fc2_q8 = nullptr;   float* fc2_sw = nullptr;
  float* attn_ln_w_q = nullptr; float* attn_ln_b_q = nullptr;
  float* ffn_ln_w_q  = nullptr; float* ffn_ln_b_q  = nullptr;
  float* s_out_inv   = nullptr;
  float* s_fc2_inv   = nullptr;
};

// ---------------------------------------------------------------------------
// Warp-Shuffle Randomized-Sign Walsh-Hadamard (DH256) & Weight Load Kernels
// ---------------------------------------------------------------------------

__device__ __constant__ uint32_t DH256_SIGNS_DEV[8] = {
  0x9e3779b9u, 0x85ebca6bu, 0xc2b2ae35u, 0x27d4eb2fu,
  0x165667b1u, 0xd3a2646cu, 0xfd7046c5u, 0xb55a4f09u
};

__device__ __forceinline__ void fwht8_local(float v[8]) {
  float a0 = v[0] + v[1], b0 = v[0] - v[1], a1 = v[2] + v[3], b1 = v[2] - v[3];
  float a2 = v[4] + v[5], b2 = v[4] - v[5], a3 = v[6] + v[7], b3 = v[6] - v[7];
  float c0 = a0 + a1, d0 = a0 - a1, c1 = b0 + b1, d1 = b0 - b1;
  float c2 = a2 + a3, d2 = a2 - a3, c3 = b2 + b3, d3 = b2 - b3;
  v[0] = c0 + c2; v[1] = c1 + c3; v[2] = d0 + d2; v[3] = d1 + d3;
  v[4] = c0 - c2; v[5] = c1 - c3; v[6] = d0 - d2; v[7] = d1 - d3;
}

// Unnormalized signed Walsh-Hadamard transform on 256 contiguous elems across 32 lanes (8/lane).
// Orthogonal factor 1/16 is absorbed directly into quantization scales at zero runtime cost.
__device__ __forceinline__ void fwht256_signed(float v[8], int lane) {
  uint32_t sb = (DH256_SIGNS_DEV[lane >> 2] >> ((lane & 3) * 8)) & 0xFFu;
  #pragma unroll
  for (int j = 0; j < 8; ++j) if ((sb >> j) & 1u) v[j] = -v[j];
  fwht8_local(v);
  #pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    bool hi = (lane & mask) != 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float peer = __shfl_xor_sync(~0u, v[j], mask);
      v[j] = hi ? (peer - v[j]) : (v[j] + peer);
    }
  }
}

__global__ void floatToHalfK(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void computeSmoothScaleV2K(const __half* __restrict__ w,
                                      const float* __restrict__ act_calib,
                                      const float* __restrict__ ln_w,
                                      const float* __restrict__ ln_b,
                                      float* __restrict__ s_col,
                                      float* __restrict__ s_inv_out,
                                      float* __restrict__ ln_w_out,
                                      float* __restrict__ ln_b_out,
                                      int out, int in, float alpha) {
  int c = blockIdx.x;
  if (c >= in) return;
  __shared__ float red[4];
  float wmax = 0.f;
  for (int o = threadIdx.x; o < out; o += blockDim.x) {
    wmax = fmaxf(wmax, fabsf(__half2float(w[(size_t)o * in + c])));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(~0u, wmax, off));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = wmax;
  __syncthreads();
  if (threadIdx.x == 0) {
    wmax = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    float act_s = 1.f;
    if (act_calib) act_s = fmaxf(act_calib[c], 1e-5f);
    else if (ln_w && ln_b) act_s = fmaxf(fmaxf(fabsf(ln_w[c]), fabsf(ln_b[c])), 0.05f);
    float sc = 1.f;
    if (act_calib || ln_w) {
      float w_s = fmaxf(wmax, 1e-5f);
      sc = powf(act_s, alpha) / powf(w_s, 1.f - alpha);
      sc = fminf(fmaxf(sc, 1e-3f), 1e3f);
    }
    s_col[c] = sc;
    if (s_inv_out) s_inv_out[c] = 1.f / sc;
    if (ln_w_out && ln_w) ln_w_out[c] = ln_w[c] / sc;
    if (ln_b_out && ln_b) ln_b_out[c] = ln_b[c] / sc;
  }
}

__global__ void quantWeightRowDH256K(const __half* __restrict__ w,
                                     const float* __restrict__ s_col,
                                     uint8_t* __restrict__ w8,
                                     float* __restrict__ sw,
                                     int out, int in) {
  int o = blockIdx.x;
  if (o >= out) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;
  const int num_blks = in >> 8;
  const int bpw = num_blks / num_warps;
  __shared__ float red[16];
  const __half* row = w + (size_t)o * in;

  float v[16];
  float mx = 0.f;
  for (int b = 0; b < bpw; ++b) {
    int blk = warp + b * num_warps;
    int col0 = blk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float val = __half2float(row[col0 + j]);
      if (s_col) val *= __ldg(s_col + col0 + j);
      v[b * 8 + j] = val;
    }
    fwht256_signed(&v[b * 8], lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(v[b * 8 + j]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, off));
  if (lane == 0) red[warp] = mx;
  __syncthreads();
  mx = red[0];
  for (int k = 1; k < num_warps; ++k) mx = fmaxf(mx, red[k]);
  float s = (mx > 0.f) ? (mx / (127.f * 16.f)) : 1.f;
  float inv = (mx > 0.f) ? (127.f / mx) : 1.f;
  if (threadIdx.x == 0) sw[o] = s;
  uint8_t* dst = w8 + (size_t)o * in;
  for (int b = 0; b < bpw; ++b) {
    int blk = warp + b * num_warps;
    int col0 = blk * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      int q = max(-127, min(127, __float2int_rn(v[b * 8 + j] * inv)));
      dst[col0 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
  }
}

struct ModelWeights {
  TeaWeightHeader hdr{};
  bool has_calib = false;
  void* dev_blob = nullptr;
  void* dev_q8_blob = nullptr;
  __half* tea_dense_w_h = nullptr;
  __half* tea_dense_b_h = nullptr;
  const __half* word_emb = nullptr;
  LayerWeights layers[N_LAYERS]{};
  const float* final_ln_w = nullptr;
  const float* final_ln_b = nullptr;
  const float* tea_dense_w = nullptr;
  const float* tea_dense_b = nullptr;
  const float* tea_ln_w = nullptr;
  const float* tea_ln_b = nullptr;
  const float* tea_dec_w = nullptr;
  const float* tea_dec_b = nullptr;

  void loadFromMapped(const MappedFile& mf, bool use_int8) {
    has_calib = validateWeightHeader(mf.ptr, mf.size, hdr);

    CK(cudaMalloc(&dev_blob, mf.size));
    constexpr size_t CHUNK = 32 << 20;
    char* stage[2] = {nullptr, nullptr};
    cudaStream_t cpy_stream;
    CK(cudaStreamCreate(&cpy_stream));
    CK(cudaMallocHost(&stage[0], CHUNK));
    CK(cudaMallocHost(&stage[1], CHUNK));
    cudaEvent_t ev_done[2];
    CK(cudaEventCreateWithFlags(&ev_done[0], cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_done[1], cudaEventDisableTiming));
    bool armed[2] = {false, false};
    const char* src_base = static_cast<const char*>(mf.ptr);
    char* dst_base = static_cast<char*>(dev_blob);
    int s_idx = 0;
    for (size_t off = 0; off < mf.size; off += CHUNK, s_idx ^= 1) {
      if (armed[s_idx]) CK(cudaEventSynchronize(ev_done[s_idx]));
      size_t n = std::min(CHUNK, mf.size - off);
      memcpy(stage[s_idx], src_base + off, n);
      CK(cudaMemcpyAsync(dst_base + off, stage[s_idx], n, cudaMemcpyHostToDevice, cpy_stream));
      CK(cudaEventRecord(ev_done[s_idx], cpy_stream));
      armed[s_idx] = true;
    }
    CK(cudaStreamSynchronize(cpy_stream));
    CK(cudaEventDestroy(ev_done[0])); CK(cudaEventDestroy(ev_done[1]));
    CK(cudaFreeHost(stage[0])); CK(cudaFreeHost(stage[1]));
    CK(cudaStreamDestroy(cpy_stream));

    char* base = static_cast<char*>(dev_blob);
    size_t pos = sizeof(TeaWeightHeader);
    auto next = [&](size_t bytes) -> const void* {
      pos = (pos + ALIGN - 1) & ~(ALIGN - 1);
      if (pos + bytes > mf.size) throw std::runtime_error("weights file truncated");
      const void* ptr = base + pos;
      pos += bytes;
      return ptr;
    };

    word_emb = static_cast<const __half*>(next((size_t)VOCAB_SIZE * C_DIM * sizeof(__half)));
    for (int l = 0; l < N_LAYERS; ++l) {
      auto& L = layers[l];
      L.attn_ln_w = static_cast<const float*>(next(C_DIM * sizeof(float)));
      L.attn_ln_b = static_cast<const float*>(next(C_DIM * sizeof(float)));
      L.qkv_w     = static_cast<const __half*>(next((size_t)3 * C_DIM * C_DIM * sizeof(__half)));
      L.qkv_b     = static_cast<const __half*>(next((size_t)3 * C_DIM * sizeof(__half)));
      L.out_w     = static_cast<const __half*>(next((size_t)C_DIM * C_DIM * sizeof(__half)));
      L.out_b     = static_cast<const __half*>(next((size_t)C_DIM * sizeof(__half)));
      L.ffn_ln_w  = static_cast<const float*>(next(C_DIM * sizeof(float)));
      L.ffn_ln_b  = static_cast<const float*>(next(C_DIM * sizeof(float)));
      L.fc1_w     = static_cast<const __half*>(next((size_t)FFN_DIM * C_DIM * sizeof(__half)));
      L.fc1_b     = static_cast<const __half*>(next((size_t)FFN_DIM * sizeof(__half)));
      L.fc2_w     = static_cast<const __half*>(next((size_t)C_DIM * FFN_DIM * sizeof(__half)));
      L.fc2_b     = static_cast<const __half*>(next((size_t)C_DIM * sizeof(__half)));
    }
    final_ln_w  = static_cast<const float*>(next(C_DIM * sizeof(float)));
    final_ln_b  = static_cast<const float*>(next(C_DIM * sizeof(float)));
    tea_dense_w = static_cast<const float*>(next((size_t)C_DIM * C_DIM * sizeof(float)));
    tea_dense_b = static_cast<const float*>(next((size_t)C_DIM * sizeof(float)));
    tea_ln_w    = static_cast<const float*>(next((size_t)C_DIM * sizeof(float)));
    tea_ln_b    = static_cast<const float*>(next((size_t)C_DIM * sizeof(float)));
    tea_dec_w   = static_cast<const float*>(next((size_t)CODEBOOK_SIZE * C_DIM * sizeof(float)));
    tea_dec_b   = static_cast<const float*>(next((size_t)CODEBOOK_SIZE * sizeof(float)));
    if (has_calib) {
      for (int l = 0; l < N_LAYERS; ++l) {
        layers[l].act_qkv = static_cast<const float*>(next(C_DIM * sizeof(float)));
        layers[l].act_out = static_cast<const float*>(next(C_DIM * sizeof(float)));
        layers[l].act_fc1 = static_cast<const float*>(next(C_DIM * sizeof(float)));
        layers[l].act_fc2 = static_cast<const float*>(next(FFN_DIM * sizeof(float)));
      }
    }

    CK(cudaMalloc(&tea_dense_w_h, (size_t)C_DIM * C_DIM * sizeof(__half)));
    CK(cudaMalloc(&tea_dense_b_h, (size_t)C_DIM * sizeof(__half)));
    floatToHalfK<<<((size_t)C_DIM * C_DIM + 255) / 256, 256>>>(tea_dense_w, tea_dense_w_h, (size_t)C_DIM * C_DIM);
    floatToHalfK<<<(C_DIM + 255) / 256, 256>>>(tea_dense_b, tea_dense_b_h, C_DIM);

    if (use_int8) {
      auto alignUp = [](size_t v) { return (v + ALIGN - 1) & ~(ALIGN - 1); };
      size_t per_layer =
          alignUp((size_t)3 * C_DIM * C_DIM) + alignUp((size_t)3 * C_DIM * sizeof(float)) +
          alignUp((size_t)C_DIM * C_DIM)     + alignUp((size_t)C_DIM * sizeof(float)) +
          alignUp((size_t)FFN_DIM * C_DIM)   + alignUp((size_t)FFN_DIM * sizeof(float)) +
          alignUp((size_t)C_DIM * FFN_DIM)   + alignUp((size_t)C_DIM * sizeof(float)) +
          5 * alignUp((size_t)C_DIM * sizeof(float)) +
          alignUp((size_t)FFN_DIM * sizeof(float));
      CK(cudaMalloc(&dev_q8_blob, per_layer * N_LAYERS));
      float* d_tmp_s = nullptr;
      CK(cudaMalloc(&d_tmp_s, (size_t)FFN_DIM * sizeof(float)));

      char* p = static_cast<char*>(dev_q8_blob);
      auto alloc = [&](size_t bytes) -> void* { void* r = p; p += alignUp(bytes); return r; };

      for (int l = 0; l < N_LAYERS; ++l) {
        auto& L = layers[l];
        L.qkv_q8 = static_cast<uint8_t*>(alloc((size_t)3 * C_DIM * C_DIM));
        L.qkv_sw = static_cast<float*>(alloc((size_t)3 * C_DIM * sizeof(float)));
        L.out_q8 = static_cast<uint8_t*>(alloc((size_t)C_DIM * C_DIM));
        L.out_sw = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.fc1_q8 = static_cast<uint8_t*>(alloc((size_t)FFN_DIM * C_DIM));
        L.fc1_sw = static_cast<float*>(alloc((size_t)FFN_DIM * sizeof(float)));
        L.fc2_q8 = static_cast<uint8_t*>(alloc((size_t)C_DIM * FFN_DIM));
        L.fc2_sw = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.attn_ln_w_q = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.attn_ln_b_q = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.ffn_ln_w_q  = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.ffn_ln_b_q  = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.s_out_inv   = static_cast<float*>(alloc((size_t)C_DIM * sizeof(float)));
        L.s_fc2_inv   = static_cast<float*>(alloc((size_t)FFN_DIM * sizeof(float)));

        computeSmoothScaleV2K<<<C_DIM, 128>>>(L.qkv_w, L.act_qkv, L.attn_ln_w, L.attn_ln_b,
                                              d_tmp_s, nullptr, L.attn_ln_w_q, L.attn_ln_b_q,
                                              3 * C_DIM, C_DIM, SMOOTH_ALPHA);
        quantWeightRowDH256K<<<3 * C_DIM, 160>>>(L.qkv_w, d_tmp_s, L.qkv_q8, L.qkv_sw, 3 * C_DIM, C_DIM);

        computeSmoothScaleV2K<<<C_DIM, 128>>>(L.out_w, L.act_out, nullptr, nullptr,
                                              d_tmp_s, L.s_out_inv, nullptr, nullptr,
                                              C_DIM, C_DIM, SMOOTH_ALPHA);
        quantWeightRowDH256K<<<C_DIM, 160>>>(L.out_w, d_tmp_s, L.out_q8, L.out_sw, C_DIM, C_DIM);

        computeSmoothScaleV2K<<<C_DIM, 128>>>(L.fc1_w, L.act_fc1, L.ffn_ln_w, L.ffn_ln_b,
                                              d_tmp_s, nullptr, L.ffn_ln_w_q, L.ffn_ln_b_q,
                                              FFN_DIM, C_DIM, SMOOTH_ALPHA);
        quantWeightRowDH256K<<<FFN_DIM, 160>>>(L.fc1_w, d_tmp_s, L.fc1_q8, L.fc1_sw, FFN_DIM, C_DIM);

        computeSmoothScaleV2K<<<FFN_DIM, 128>>>(L.fc2_w, L.act_fc2, nullptr, nullptr,
                                                d_tmp_s, L.s_fc2_inv, nullptr, nullptr,
                                                C_DIM, FFN_DIM, SMOOTH_ALPHA);
        quantWeightRowDH256K<<<C_DIM, 320>>>(L.fc2_w, d_tmp_s, L.fc2_q8, L.fc2_sw, C_DIM, FFN_DIM);
      }
      CK(cudaDeviceSynchronize());
      CK(cudaFree(d_tmp_s));
    }
  }

  ~ModelWeights() {
    if (tea_dense_w_h) cudaFree(tea_dense_w_h);
    if (tea_dense_b_h) cudaFree(tea_dense_b_h);
    if (dev_q8_blob) cudaFree(dev_q8_blob);
    if (dev_blob) cudaFree(dev_blob);
  }
};

// ---------------------------------------------------------------------------
// Core CUDA Kernels (RoPE, Embed, LayerNorm, DH256 INT8 Quant, TEA Head)
// ---------------------------------------------------------------------------

__device__ __constant__ float ESM2_INV_FREQ[32] = {
  1.0000000000000000e+00f, 7.4989420175552368e-01f, 5.6234133243560791e-01f, 4.2169651389122009e-01f,
  3.1622776389122009e-01f, 2.3713736236095428e-01f, 1.7782793939113617e-01f, 1.3335214555263519e-01f,
  1.0000000149011612e-01f, 7.4989423155784607e-02f, 5.6234132498502731e-02f, 4.2169649153947830e-02f,
  3.1622774899005890e-02f, 2.3713737726211548e-02f, 1.7782794311642647e-02f, 1.3335214927792549e-02f,
  9.9999997764825821e-03f, 7.4989423155784607e-03f, 5.6234132498502731e-03f, 4.2169648222625256e-03f,
  3.1622776295989752e-03f, 2.3713738191872835e-03f, 1.7782794311642647e-03f, 1.3335214462131262e-03f,
  9.9999993108212948e-04f, 7.4989424319937825e-04f, 5.6234130170196295e-04f, 4.2169648804701865e-04f,
  3.1622776878066361e-04f, 2.3713736445643008e-04f, 1.7782793585211039e-04f, 1.3335213996469975e-04f
};

__device__ __forceinline__ void fastSincosD(double angle, float* sOut, float* cOut) {
  constexpr double INV_PIO2 = 0x1.45f306dc9c883p-1;
  constexpr double PIO2_HI  = 0x1.921fb54442d18p+0;
  constexpr double PIO2_LO  = 0x1.1a62633145c07p-54;
  double kf = nearbyint(angle * INV_PIO2);
  long long q = (long long)kf;
  double r = fma(-kf, PIO2_HI, angle) - kf * PIO2_LO;
  double r2 = r * r;
  double s = (((((-0x1.ae64567f544e4p-26 * r2 + 0x1.71de3a556c734p-19) * r2
                 - 0x1.a01a01a01a01ap-13) * r2 + 0x1.1111111111111p-7) * r2
               - 0x1.5555555555555p-3) * r2) * r + r;
  double c = (((((-0x1.27e4fb7789f5cp-22 * r2 + 0x1.a01a01a01a01ap-16) * r2
                 - 0x1.6c16c16c16c17p-10) * r2 + 0x1.5555555555555p-5) * r2
               - 0x1.0000000000000p-1) * r2) + 1.0;
  double sinA = (q & 1) ? c : s;
  double cosA = (q & 1) ? -s : c;
  if (q & 2) { sinA = -sinA; cosA = -cosA; }
  *sOut = (float)sinA;
  *cOut = (float)cosA;
}

__global__ void ropeTableK(float2* __restrict__ cosSin, int max_len) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= max_len * 32) return;
  int pos = idx >> 5;
  int d = idx & 31;
  float s, c;
  fastSincosD((double)((float)pos * ESM2_INV_FREQ[d]), &s, &c);
  cosSin[idx] = make_float2(c, s);
}

__global__ void __launch_bounds__(256, 4)
ropeKOnlyVecK(__half* __restrict__ qkv,
              const int* __restrict__ tok_pos,
              const float2* __restrict__ cosSin,
              int T_total) {
  constexpr int THREADS_PER_TOK = N_HEADS * 4;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)T_total * THREADS_PER_TOK) return;
  int tok = (int)(idx / THREADS_PER_TOK);
  int rem = (int)(idx % THREADS_PER_TOK);
  int h = rem >> 2;
  int d0 = (rem & 3) * 8;
  int pos = __ldg(tok_pos + tok);
  const float2* cs = cosSin + pos * 32 + d0;
  __half* pk = qkv + (size_t)tok * (3 * C_DIM) + C_DIM + h * HEAD_DIM + d0;

  uint4 lo_u = *reinterpret_cast<const uint4*>(pk);
  uint4 hi_u = *reinterpret_cast<const uint4*>(pk + 32);
  __half2* lo = reinterpret_cast<__half2*>(&lo_u);
  __half2* hi = reinterpret_cast<__half2*>(&hi_u);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 a = __half22float2(lo[i]);
    float2 b = __half22float2(hi[i]);
    float2 c0 = __ldg(cs + 2 * i), c1 = __ldg(cs + 2 * i + 1);
    lo[i] = __floats2half2_rn(a.x * c0.x - b.x * c0.y, a.y * c1.x - b.y * c1.y);
    hi[i] = __floats2half2_rn(b.x * c0.x + a.x * c0.y, b.y * c1.x + a.y * c1.y);
  }
  *reinterpret_cast<uint4*>(pk) = lo_u;
  *reinterpret_cast<uint4*>(pk + 32) = hi_u;
}

__global__ void embedK(const int* __restrict__ ids,
                       const __half* __restrict__ table,
                       __half* __restrict__ x,
                       int T_total, int T_pad, float scale) {
  constexpr int C8 = C_DIM / 8;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)T_pad * C8) return;
  int row = (int)(idx / C8);
  int c8 = (int)(idx % C8);
  if (row >= T_total) {
    reinterpret_cast<uint4*>(x)[idx] = make_uint4(0, 0, 0, 0);
    return;
  }
  int tok = ids[row];
  uint4 raw = __ldg(reinterpret_cast<const uint4*>(table + (size_t)tok * C_DIM) + c8);
  __half2* h = reinterpret_cast<__half2*>(&raw);
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __half22float2(h[i]);
    h[i] = __floats2half2_rn(f.x * scale, f.y * scale);
  }
  reinterpret_cast<uint4*>(x)[idx] = raw;
}

__global__ void __launch_bounds__(256, 2)
layerNormHalf1280K(const __half* __restrict__ x,
                   __half* __restrict__ y,
                   const float* __restrict__ w,
                   const float* __restrict__ b,
                   int rows, float eps) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;

  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * C_DIM);
  uint4* yr = reinterpret_cast<uint4*>(y + (size_t)row * C_DIM);

  float v[40];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    uint4 raw = xr[lane + k * 32];
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      v[k*8+2*i] = f.x; v[k*8+2*i+1] = f.y;
      sum += f.x + f.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
  const float mean = sum * (1.f / (float)C_DIM);

  float var = 0.f;
  #pragma unroll
  for (int i = 0; i < 40; ++i) { float d = v[i] - mean; v[i] = d; var += d * d; }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
  const float inv = rsqrtf(var * (1.f / (float)C_DIM) + eps);

  const float4* wf4 = reinterpret_cast<const float4*>(w);
  const float4* bf4 = reinterpret_cast<const float4*>(b);
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    float4 w0 = __ldg(wf4 + c8 * 2), w1 = __ldg(wf4 + c8 * 2 + 1);
    float4 b0 = __ldg(bf4 + c8 * 2), b1 = __ldg(bf4 + c8 * 2 + 1);
    __half2 out_h[4];
    out_h[0] = __floats2half2_rn(v[k*8+0]*inv*w0.x + b0.x, v[k*8+1]*inv*w0.y + b0.y);
    out_h[1] = __floats2half2_rn(v[k*8+2]*inv*w0.z + b0.z, v[k*8+3]*inv*w0.w + b0.w);
    out_h[2] = __floats2half2_rn(v[k*8+4]*inv*w1.x + b1.x, v[k*8+5]*inv*w1.y + b1.y);
    out_h[3] = __floats2half2_rn(v[k*8+6]*inv*w1.z + b1.z, v[k*8+7]*inv*w1.w + b1.w);
    yr[c8] = *reinterpret_cast<const uint4*>(out_h);
  }
}

__device__ __forceinline__ uint32_t packI8x4(float a, float b, float c, float d, float inv) {
  int q0 = max(-127, min(127, __float2int_rn(a * inv)));
  int q1 = max(-127, min(127, __float2int_rn(b * inv)));
  int q2 = max(-127, min(127, __float2int_rn(c * inv)));
  int q3 = max(-127, min(127, __float2int_rn(d * inv)));
  return (uint32_t)(uint8_t)(int8_t)q0 |
         ((uint32_t)(uint8_t)(int8_t)q1 << 8) |
         ((uint32_t)(uint8_t)(int8_t)q2 << 16) |
         ((uint32_t)(uint8_t)(int8_t)q3 << 24);
}

__global__ void __launch_bounds__(256, 2)
layerNormQuantDH256_1280K(const __half* __restrict__ x,
                          uint8_t* __restrict__ y8,
                          float* __restrict__ sx,
                          const float* __restrict__ w,
                          const float* __restrict__ b,
                          int rows, float eps) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;

  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * C_DIM);
  float v[40];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    uint4 raw = xr[lane + k * 32];
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      v[k*8+2*i] = f.x; v[k*8+2*i+1] = f.y;
      sum += f.x + f.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
  const float mean = sum * (1.f / (float)C_DIM);
  float var = 0.f;
  #pragma unroll
  for (int i = 0; i < 40; ++i) { float d = v[i] - mean; v[i] = d; var += d * d; }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
  const float inv = rsqrtf(var * (1.f / (float)C_DIM) + eps);

  const float4* wf4 = reinterpret_cast<const float4*>(w);
  const float4* bf4 = reinterpret_cast<const float4*>(b);
  float amax = 0.f;
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    float4 w0 = __ldg(wf4 + c8 * 2), w1 = __ldg(wf4 + c8 * 2 + 1);
    float4 b0 = __ldg(bf4 + c8 * 2), b1 = __ldg(bf4 + c8 * 2 + 1);
    v[k*8+0] = v[k*8+0]*inv*w0.x + b0.x; v[k*8+1] = v[k*8+1]*inv*w0.y + b0.y;
    v[k*8+2] = v[k*8+2]*inv*w0.z + b0.z; v[k*8+3] = v[k*8+3]*inv*w0.w + b0.w;
    v[k*8+4] = v[k*8+4]*inv*w1.x + b1.x; v[k*8+5] = v[k*8+5]*inv*w1.y + b1.y;
    v[k*8+6] = v[k*8+6]*inv*w1.z + b1.z; v[k*8+7] = v[k*8+7]*inv*w1.w + b1.w;
    fwht256_signed(&v[k*8], lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[k*8+i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, off));
  const float s = (amax > 0.f) ? (amax / (127.f * 16.f)) : 1.f;
  const float inv_s = (amax > 0.f) ? (127.f / amax) : 1.f;
  if (lane == 0) sx[row] = s;

  uint2* yr = reinterpret_cast<uint2*>(y8 + (size_t)row * C_DIM);
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    yr[c8] = make_uint2(packI8x4(v[k*8+0], v[k*8+1], v[k*8+2], v[k*8+3], inv_s),
                        packI8x4(v[k*8+4], v[k*8+5], v[k*8+6], v[k*8+7], inv_s));
  }
}

__global__ void __launch_bounds__(256, 2)
quantHalfDH256_1280K(const __half* __restrict__ x,
                     const float* __restrict__ s_inv_col,
                     uint8_t* __restrict__ y8,
                     float* __restrict__ sx,
                     int rows) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * C_DIM);
  const float4* sf4 = reinterpret_cast<const float4*>(s_inv_col);
  float v[40];
  float amax = 0.f;
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    uint4 raw = xr[c8];
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    float4 s0 = sf4 ? __ldg(sf4 + c8 * 2)     : make_float4(1.f, 1.f, 1.f, 1.f);
    float4 s1 = sf4 ? __ldg(sf4 + c8 * 2 + 1) : make_float4(1.f, 1.f, 1.f, 1.f);
    float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
    float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
    v[k*8+0] = f0.x * s0.x; v[k*8+1] = f0.y * s0.y;
    v[k*8+2] = f1.x * s0.z; v[k*8+3] = f1.y * s0.w;
    v[k*8+4] = f2.x * s1.x; v[k*8+5] = f2.y * s1.y;
    v[k*8+6] = f3.x * s1.z; v[k*8+7] = f3.y * s1.w;
    fwht256_signed(&v[k*8], lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[k*8+i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, off));
  const float s = (amax > 0.f) ? (amax / (127.f * 16.f)) : 1.f;
  const float inv_s = (amax > 0.f) ? (127.f / amax) : 1.f;
  if (lane == 0) sx[row] = s;
  uint2* yr = reinterpret_cast<uint2*>(y8 + (size_t)row * C_DIM);
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    yr[c8] = make_uint2(packI8x4(v[k*8+0], v[k*8+1], v[k*8+2], v[k*8+3], inv_s),
                        packI8x4(v[k*8+4], v[k*8+5], v[k*8+6], v[k*8+7], inv_s));
  }
}

__global__ void __launch_bounds__(320, 3)
quantHalfDH256_5120K(const __half* __restrict__ x,
                     uint8_t* __restrict__ y8,
                     float* __restrict__ sx,
                     int rows) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)row * FFN_DIM);
  uint2* yr = reinterpret_cast<uint2*>(y8 + (size_t)row * FFN_DIM);
  __shared__ float red[10];
  float v[16];
  float amax = 0.f;
  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    int blk = warp + k * 10;
    int c8 = blk * 32 + lane;
    uint4 raw = xr[c8];
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(h[0]), f1 = __half22float2(h[1]);
    float2 f2 = __half22float2(h[2]), f3 = __half22float2(h[3]);
    v[k*8+0] = f0.x; v[k*8+1] = f0.y; v[k*8+2] = f1.x; v[k*8+3] = f1.y;
    v[k*8+4] = f2.x; v[k*8+5] = f2.y; v[k*8+6] = f3.x; v[k*8+7] = f3.y;
    fwht256_signed(&v[k*8], lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[k*8+i]));
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, off));
  if (lane == 0) red[warp] = amax;
  __syncthreads();
  amax = red[0];
  #pragma unroll
  for (int j = 1; j < 10; ++j) amax = fmaxf(amax, red[j]);
  const float s = (amax > 0.f) ? (amax / (127.f * 16.f)) : 1.f;
  const float inv_s = (amax > 0.f) ? (127.f / amax) : 1.f;
  if (threadIdx.x == 0) sx[row] = s;
  #pragma unroll
  for (int k = 0; k < 2; ++k) {
    int blk = warp + k * 10;
    int c8 = blk * 32 + lane;
    yr[c8] = make_uint2(packI8x4(v[k*8+0], v[k*8+1], v[k*8+2], v[k*8+3], inv_s),
                        packI8x4(v[k*8+4], v[k*8+5], v[k*8+6], v[k*8+7], inv_s));
  }
}

__global__ void geluExactHalfK(__half* __restrict__ h, size_t n_vec8) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n_vec8) return;
  uint4 raw = reinterpret_cast<uint4*>(h)[idx];
  __half2* p = reinterpret_cast<__half2*>(&raw);
  constexpr float INV_SQRT2 = 0.70710678118654752f;
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f = __half22float2(p[i]);
    p[i] = __floats2half2_rn(0.5f * f.x * (1.f + erff(f.x * INV_SQRT2)),
                             0.5f * f.y * (1.f + erff(f.y * INV_SQRT2)));
  }
  reinterpret_cast<uint4*>(h)[idx] = raw;
}

__global__ void addBiasHalfK(__half* __restrict__ y, const __half* __restrict__ b, int rows, int cols) {
  int c2 = cols >> 1;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * c2) return;
  reinterpret_cast<__half2*>(y)[idx] = __hadd2(reinterpret_cast<__half2*>(y)[idx],
                                               __ldg(reinterpret_cast<const __half2*>(b) + (idx % c2)));
}

__global__ void addBiasFloatK(float* __restrict__ y, const float* __restrict__ b, int rows, int cols) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (size_t)rows * cols) return;
  y[idx] += __ldg(b + (idx % cols));
}

__global__ void __launch_bounds__(256, 2)
finalLnGather1280K(const __half* __restrict__ x,
                   const int* __restrict__ res_to_tok,
                   __half* __restrict__ out_h_ptr,
                   const float* __restrict__ w,
                   const float* __restrict__ b,
                   int T_res, float eps) {
  const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (r >= T_res) return;
  const int tok = res_to_tok[r];
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)tok * C_DIM);
  float v[40];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    uint4 raw = xr[lane + k * 32];
    const __half2* h = reinterpret_cast<const __half2*>(&raw);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(h[i]);
      v[k*8+2*i] = f.x; v[k*8+2*i+1] = f.y;
      sum += f.x + f.y;
    }
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
  const float mean = sum * (1.f / (float)C_DIM);
  float var = 0.f;
  #pragma unroll
  for (int i = 0; i < 40; ++i) { float d = v[i] - mean; v[i] = d; var += d * d; }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
  const float inv = rsqrtf(var * (1.f / (float)C_DIM) + eps);
  const float4* wf4 = reinterpret_cast<const float4*>(w);
  const float4* bf4 = reinterpret_cast<const float4*>(b);
  uint4* yr = reinterpret_cast<uint4*>(out_h_ptr + (size_t)r * C_DIM);
  #pragma unroll
  for (int k = 0; k < 5; ++k) {
    int c8 = lane + k * 32;
    float4 w0 = __ldg(wf4 + c8 * 2), w1 = __ldg(wf4 + c8 * 2 + 1);
    float4 b0 = __ldg(bf4 + c8 * 2), b1 = __ldg(bf4 + c8 * 2 + 1);
    __half2 out_h[4];
    out_h[0] = __floats2half2_rn(v[k*8+0]*inv*w0.x + b0.x, v[k*8+1]*inv*w0.y + b0.y);
    out_h[1] = __floats2half2_rn(v[k*8+2]*inv*w0.z + b0.z, v[k*8+3]*inv*w0.w + b0.w);
    out_h[2] = __floats2half2_rn(v[k*8+4]*inv*w1.x + b1.x, v[k*8+5]*inv*w1.y + b1.y);
    out_h[3] = __floats2half2_rn(v[k*8+6]*inv*w1.z + b1.z, v[k*8+7]*inv*w1.w + b1.w);
    yr[c8] = *reinterpret_cast<const uint4*>(out_h);
  }
}

__global__ void __launch_bounds__(256, 2)
teaGeluLnF32K(float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, int rows) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  constexpr float INV_SQRT2 = 0.70710678118654752f;
  float4* xr = reinterpret_cast<float4*>(x + (size_t)row * C_DIM);
  const float4* wf4 = reinterpret_cast<const float4*>(w);
  const float4* bf4 = reinterpret_cast<const float4*>(b);
  float v[40];
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    int c4 = lane + k * 32;
    float4 f = xr[c4];
    float g0 = 0.5f * f.x * (1.f + erff(f.x * INV_SQRT2));
    float g1 = 0.5f * f.y * (1.f + erff(f.y * INV_SQRT2));
    float g2 = 0.5f * f.z * (1.f + erff(f.z * INV_SQRT2));
    float g3 = 0.5f * f.w * (1.f + erff(f.w * INV_SQRT2));
    v[k*4+0] = g0; v[k*4+1] = g1; v[k*4+2] = g2; v[k*4+3] = g3;
    sum += (g0 + g1) + (g2 + g3);
  }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
  const float mean = sum * (1.f / (float)C_DIM);
  float var = 0.f;
  #pragma unroll
  for (int i = 0; i < 40; ++i) { float d = v[i] - mean; v[i] = d; var += d * d; }
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(~0u, var, off);
  const float inv = rsqrtf(var * (1.f / (float)C_DIM) + 1e-5f);
  #pragma unroll
  for (int k = 0; k < 10; ++k) {
    int c4 = lane + k * 32;
    float4 wk = __ldg(wf4 + c4), bk = __ldg(bf4 + c4);
    xr[c4] = make_float4(v[k*4+0]*inv*wk.x + bk.x, v[k*4+1]*inv*wk.y + bk.y,
                         v[k*4+2]*inv*wk.z + bk.z, v[k*4+3]*inv*wk.w + bk.w);
  }
}

__global__ void argmaxEntropyK(const float* __restrict__ logits,
                               uint8_t* __restrict__ states,
                               float* __restrict__ entropies,
                               int T_res, bool compute_entropy) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= T_res) return;
  const float* row = logits + (size_t)r * CODEBOOK_SIZE;
  float vals[CODEBOOK_SIZE];
  float mx = -INFINITY;
  int best = 0;
  #pragma unroll
  for (int k = 0; k < CODEBOOK_SIZE; ++k) {
    float v = row[k];
    vals[k] = v;
    if (v > mx) { mx = v; best = k; }
  }
  states[r] = (uint8_t)best;
  if (!compute_entropy) return;
  float sum = 0.f;
  #pragma unroll
  for (int k = 0; k < CODEBOOK_SIZE; ++k) { vals[k] = expf(vals[k] - mx); sum += vals[k]; }
  float inv_sum = 1.f / sum;
  float h = 0.f;
  #pragma unroll
  for (int k = 0; k < CODEBOOK_SIZE; ++k) {
    float p = vals[k] * inv_sum;
    if (p > 0.f) h -= p * logf(p);
  }
  constexpr float INV_LN20 = 0.33380820069533404f;
  entropies[r] = fminf(fmaxf(h * INV_LN20, 0.f), 1.f);
}

// ---------------------------------------------------------------------------
// Empirically Autotuned cuBLASLt Runner (TEA Head + Hopper SM>=9.0 FP16 Path)
// ---------------------------------------------------------------------------

enum class GemmMode : int {
  FP16_ACC32   = 0,
  FP16_OUT_F32 = 1,
  FP32_EXACT   = 2,
};

struct LtPlan {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr;
  cublasLtMatrixLayout_t b = nullptr;
  cublasLtMatrixLayout_t c = nullptr;
  cublasLtMatmulAlgo_t algo{};
  size_t ws_size = 0;
  bool fused_bias = false;
};

struct LtRunner {
  cublasLtHandle_t lt = nullptr;
  void* workspace = nullptr;
  size_t workspace_bytes = 64 << 20;
  bool autotune = true;
  std::map<std::tuple<int, int, int, int, bool>, LtPlan> cache;

  void init(bool do_autotune) {
    autotune = do_autotune;
    CB(cublasLtCreate(&lt));
    CK(cudaMalloc(&workspace, workspace_bytes));
  }

  ~LtRunner() {
    for (auto& kv : cache) {
      cublasLtMatmulDescDestroy(kv.second.op);
      cublasLtMatrixLayoutDestroy(kv.second.a);
      cublasLtMatrixLayoutDestroy(kv.second.b);
      cublasLtMatrixLayoutDestroy(kv.second.c);
    }
    if (workspace) cudaFree(workspace);
    if (lt) cublasLtDestroy(lt);
  }

  void gemm(const void* X, const void* W, void* Y, const void* bias,
            int rows, int in, int out, GemmMode mode, float beta, cudaStream_t stream) {
    auto key = std::make_tuple(rows, in, out, (int)mode, beta != 0.f);
    auto it = cache.find(key);
    if (it == cache.end()) {
      LtPlan p{};
      cudaDataType_t a_dt = (mode == GemmMode::FP32_EXACT) ? CUDA_R_32F : CUDA_R_16F;
      cudaDataType_t c_dt = (mode == GemmMode::FP16_ACC32) ? CUDA_R_16F : CUDA_R_32F;

      CB(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
      cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
      CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
      CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

      CB(cublasLtMatrixLayoutCreate(&p.a, a_dt, in, out, in));
      CB(cublasLtMatrixLayoutCreate(&p.b, a_dt, in, rows, in));
      CB(cublasLtMatrixLayoutCreate(&p.c, c_dt, out, rows, out));

      cublasLtMatmulPreference_t pref;
      CB(cublasLtMatmulPreferenceCreate(&pref));
      CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &workspace_bytes, sizeof(workspace_bytes)));

      constexpr int MAX_ALGOS = 32;
      cublasLtMatmulHeuristicResult_t res[MAX_ALGOS];
      int got = 0;

      auto tryEpi = [&](cublasLtEpilogue_t e, bool has_b) -> int {
        CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
        if (has_b && bias != nullptr) {
          CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
          cudaDataType_t b_dt = (c_dt == CUDA_R_32F) ? CUDA_R_32F : CUDA_R_16F;
          CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &b_dt, sizeof(b_dt)));
        }
        int n = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, MAX_ALGOS, res, &n);
        return (st == CUBLAS_STATUS_SUCCESS) ? n : 0;
      };

      if (bias != nullptr) {
        got = tryEpi(CUBLASLT_EPILOGUE_BIAS, true);
        if (got > 0) p.fused_bias = true;
      }
      if (got == 0) got = tryEpi(CUBLASLT_EPILOGUE_DEFAULT, false);
      if (got == 0) {
        throw std::runtime_error("cutea: no cuBLASLt algo for rows=" + std::to_string(rows) +
                                 " in=" + std::to_string(in) + " out=" + std::to_string(out) +
                                 " mode=" + std::to_string((int)mode));
      }

      int best_idx = 0;
      if (autotune && got > 1 && rows >= 512 && out >= 1280) {
        size_t elem_b = (c_dt == CUDA_R_16F) ? 2 : 4;
        size_t y_bytes = (size_t)rows * out * elem_b;
        void* y_tmp = nullptr;
        if (cudaMalloc(&y_tmp, y_bytes) == cudaSuccess) {
          CK(cudaMemsetAsync(y_tmp, 0, y_bytes, stream));
          cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
          const float af = 1.f, bf = beta;
          float best_ms = 1e30f;
          int n_try = std::min(got, 24);
          for (int k = 0; k < n_try; ++k) {
            void* ws_ptr = res[k].workspaceSize ? workspace : nullptr;
            cublasStatus_t st = cublasLtMatmul(lt, p.op, &af, W, p.a, X, p.b, &bf, y_tmp, p.c, y_tmp, p.c,
                                               &res[k].algo, ws_ptr, res[k].workspaceSize, stream);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            CK(cudaEventRecord(e0, stream));
            for (int r = 0; r < 3; ++r)
              cublasLtMatmul(lt, p.op, &af, W, p.a, X, p.b, &bf, y_tmp, p.c, y_tmp, p.c,
                             &res[k].algo, ws_ptr, res[k].workspaceSize, stream);
            CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
            float ms = 1e30f; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (ms < best_ms) { best_ms = ms; best_idx = k; }
          }
          CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
          CK(cudaFree(y_tmp));
        }
      }
      p.algo = res[best_idx].algo;
      p.ws_size = res[best_idx].workspaceSize;
      CB(cublasLtMatmulPreferenceDestroy(pref));
      it = cache.emplace(key, p).first;
    }

    LtPlan& p = it->second;
    if (p.fused_bias && bias != nullptr)
      CB(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    const float af = 1.f, bf = beta;
    CB(cublasLtMatmul(lt, p.op, &af, W, p.a, X, p.b, &bf, Y, p.c, Y, p.c,
                      &p.algo, p.ws_size ? workspace : nullptr, p.ws_size, stream));
    if (bias != nullptr && !p.fused_bias) {
      if (mode == GemmMode::FP16_ACC32) {
        size_t n2 = (size_t)rows * (out >> 1);
        addBiasHalfK<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(
            static_cast<__half*>(Y), static_cast<const __half*>(bias), rows, out);
      } else {
        size_t n = (size_t)rows * out;
        addBiasFloatK<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
            static_cast<float*>(Y), static_cast<const float*>(bias), rows, out);
      }
    }
  }
};

// ---------------------------------------------------------------------------
// Per-GPU Double-Buffered Workspace & Engine
// ---------------------------------------------------------------------------

struct HostSlot {
  int* ids = nullptr;
  int* pos = nullptr;
  int* res_to_tok = nullptr;
  FlashTile* tiles = nullptr;
  uint8_t* states = nullptr;
  float* entropies = nullptr;
  cudaEvent_t done = nullptr;
  const std::vector<int>* pending_batch = nullptr;
};

struct Workspace {
  int max_T = 0;
  int max_tiles = 0;
  int max_rope_len = 0;

  int* d_ids = nullptr;
  int* d_pos = nullptr;
  int* d_res_to_tok = nullptr;
  FlashTile* d_tiles = nullptr;
  float2* d_cosSin = nullptr;

  __half* d_x = nullptr;
  __half* d_xn = nullptr;
  __half* d_qkv = nullptr;
  __half* d_ctx = nullptr;
  __half* d_h = nullptr;

  uint8_t* d_xn_q8 = nullptr;
  uint8_t* d_h_q8 = nullptr;
  float* d_sx = nullptr;
  float* d_sx_h = nullptr;

  __half* d_emb_h = nullptr;
  float* d_tea = nullptr;
  float* d_logits = nullptr;
  uint8_t* d_states = nullptr;
  float* d_entropies = nullptr;

  HostSlot slot[2]{};

  void freeAll() {
    auto df = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hf = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    df(d_ids); df(d_pos); df(d_res_to_tok); df(d_tiles); df(d_cosSin);
    df(d_x); df(d_xn); df(d_qkv); df(d_ctx); df(d_h);
    df(d_xn_q8); df(d_h_q8); df(d_sx); df(d_sx_h);
    df(d_emb_h); df(d_tea); df(d_logits); df(d_states); df(d_entropies);
    for (int s = 0; s < 2; ++s) {
      hf(slot[s].ids); hf(slot[s].pos); hf(slot[s].res_to_tok);
      hf(slot[s].tiles); hf(slot[s].states); hf(slot[s].entropies);
      if (slot[s].done) { cudaEventDestroy(slot[s].done); slot[s].done = nullptr; }
      slot[s].pending_batch = nullptr;
    }
    max_T = 0; max_tiles = 0; max_rope_len = 0;
  }

  void ensureRope(int need_len, cudaStream_t stream) {
    if (need_len <= max_rope_len) return;
    if (d_cosSin) CK(cudaFree(d_cosSin));
    max_rope_len = std::max(need_len, 2048);
    CK(cudaMalloc(&d_cosSin, (size_t)max_rope_len * 32 * sizeof(float2)));
    int total = max_rope_len * 32;
    ropeTableK<<<(total + 255) / 256, 256, 0, stream>>>(d_cosSin, max_rope_len);
  }

  void ensure(int need_T, int need_tiles, bool use_int8) {
    int cap_T = (need_T + 255) & ~255;
    if (cap_T > max_T) {
      freeAll();
      max_T = cap_T;
      max_tiles = std::max(need_tiles, cap_T);
      CK(cudaMalloc(&d_ids, (size_t)max_T * sizeof(int)));
      CK(cudaMalloc(&d_pos, (size_t)max_T * sizeof(int)));
      CK(cudaMalloc(&d_res_to_tok, (size_t)max_T * sizeof(int)));
      CK(cudaMalloc(&d_tiles, (size_t)max_tiles * sizeof(FlashTile)));
      CK(cudaMalloc(&d_x, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMalloc(&d_xn, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMalloc(&d_qkv, (size_t)max_T * 3 * C_DIM * sizeof(__half)));
      CK(cudaMalloc(&d_ctx, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMalloc(&d_h, (size_t)max_T * FFN_DIM * sizeof(__half)));
      if (use_int8) {
        CK(cudaMalloc(&d_xn_q8, (size_t)max_T * C_DIM));
        CK(cudaMalloc(&d_h_q8, (size_t)max_T * FFN_DIM));
        CK(cudaMalloc(&d_sx, (size_t)max_T * sizeof(float)));
        CK(cudaMalloc(&d_sx_h, (size_t)max_T * sizeof(float)));
        CK(cudaMemset(d_xn_q8, 0, (size_t)max_T * C_DIM));
        CK(cudaMemset(d_h_q8, 0, (size_t)max_T * FFN_DIM));
      }
      CK(cudaMalloc(&d_emb_h, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMalloc(&d_tea, (size_t)max_T * C_DIM * sizeof(float)));
      CK(cudaMalloc(&d_logits, (size_t)max_T * CODEBOOK_SIZE * sizeof(float)));
      CK(cudaMalloc(&d_states, (size_t)max_T * sizeof(uint8_t)));
      CK(cudaMalloc(&d_entropies, (size_t)max_T * sizeof(float)));
      CK(cudaMemset(d_xn, 0, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMemset(d_ctx, 0, (size_t)max_T * C_DIM * sizeof(__half)));
      CK(cudaMemset(d_emb_h, 0, (size_t)max_T * C_DIM * sizeof(__half)));

      for (int s = 0; s < 2; ++s) {
        CK(cudaMallocHost(&slot[s].ids, (size_t)max_T * sizeof(int)));
        CK(cudaMallocHost(&slot[s].pos, (size_t)max_T * sizeof(int)));
        CK(cudaMallocHost(&slot[s].res_to_tok, (size_t)max_T * sizeof(int)));
        CK(cudaMallocHost(&slot[s].tiles, (size_t)max_tiles * sizeof(FlashTile)));
        CK(cudaMallocHost(&slot[s].states, (size_t)max_T * sizeof(uint8_t)));
        CK(cudaMallocHost(&slot[s].entropies, (size_t)max_T * sizeof(float)));
        CK(cudaEventCreateWithFlags(&slot[s].done, cudaEventDisableTiming));
        slot[s].pending_batch = nullptr;
      }
    } else if (need_tiles > max_tiles) {
      max_tiles = need_tiles;
      CK(cudaFree(d_tiles));
      CK(cudaMalloc(&d_tiles, (size_t)max_tiles * sizeof(FlashTile)));
      for (int s = 0; s < 2; ++s) {
        CK(cudaFreeHost(slot[s].tiles));
        CK(cudaMallocHost(&slot[s].tiles, (size_t)max_tiles * sizeof(FlashTile)));
      }
    }
  }

  ~Workspace() { freeAll(); }
};

struct ProfileStats {
  double embed_ms = 0, ln1_ms = 0, qkv_ms = 0, rope_ms = 0, attn_ms = 0;
  double out_ms = 0, ln2_ms = 0, fc1_ms = 0, gelu_ms = 0, fc2_ms = 0;
  double final_ln_ms = 0, tea_head_ms = 0;
};

static double elapsedMs(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  return (double)ms;
}

struct RunConfig {
  int budget = 0;  // 0 = auto (6144 on SM 8.9 Ada, 16384 on SM 8.0/9.0+)
  bool autotune = true;
  bool confidence_headers = true;
  bool profile = false;
};

struct GpuWorker {
  int dev_id = 0;
  cudaDeviceProp prop{};
  bool use_int8 = true;
  int eff_budget = 16384;
  ModelWeights W;
  LtRunner lt;
  Workspace ws;
  cudaStream_t stream = nullptr;
  cudaEvent_t ev[14]{};
  std::vector<std::vector<int>> batches;

  void initDevice(int device_id, const MappedFile& weights_mf, const RunConfig& cfg, int init_rope_len = 2048) {
    dev_id = device_id;
    CK(cudaSetDevice(dev_id));
    CK(cudaGetDeviceProperties(&prop, dev_id));
    int sm = prop.major * 10 + prop.minor;
    // Ampere & Ada (SM 8.0-8.9): DH256 W8A8 INT8 + FP32-score FA2
    // Hopper+ (SM >= 9.0) or pre-Ampere (SM < 8.0): cuBLASLt FP16 + exact GELU + FP32-score FA2
    use_int8 = (sm >= 80 && sm < 90);
    eff_budget = (cfg.budget > 0) ? cfg.budget : ((sm == 89) ? 6144 : 16384);

    W.loadFromMapped(weights_mf, use_int8);
    lt.init(cfg.autotune);
    CK(cudaStreamCreate(&stream));
    ws.ensure(std::max(eff_budget, 4096), std::max(eff_budget / 8, 512), use_int8);
    ws.ensureRope(std::max(init_rope_len, 2048), stream);
    if (cfg.profile) {
      for (int i = 0; i < 14; ++i) CK(cudaEventCreate(&ev[i]));
    }
    CK(cudaDeviceSynchronize());
  }

  void setShard(const std::vector<SeqRecord>& records, const std::vector<int>& shard_order, int global_max_R) {
    CK(cudaSetDevice(dev_id));
    ws.ensureRope(global_max_R, stream);
    batches.clear();
    std::vector<int> cur;
    int cur_toks = 0;
    for (int idx : shard_order) {
      int rlen = (int)records[idx].seq.size() + 2;
      if (!cur.empty() && cur_toks + rlen > eff_budget) {
        batches.push_back(std::move(cur));
        cur.clear();
        cur_toks = 0;
      }
      cur.push_back(idx);
      cur_toks += rlen;
    }
    if (!cur.empty()) batches.push_back(std::move(cur));
  }

  ~GpuWorker() {
    if (stream) {
      cudaSetDevice(dev_id);
      for (int i = 0; i < 14; ++i) if (ev[i]) cudaEventDestroy(ev[i]);
      cudaStreamDestroy(stream);
    }
  }

  void runShard(bool compute_confidence,
                const std::vector<SeqRecord>& records,
                std::vector<std::string>& out_seqs,
                std::vector<double>& out_th,
                std::vector<double>& out_tl,
                bool do_profile,
                ProfileStats& ps,
                int global_max_R) {
    CK(cudaSetDevice(dev_id));

    auto decodeSlot = [&](HostSlot& sl) {
      if (!sl.pending_batch) return;
      CK(cudaEventSynchronize(sl.done));
      int offset = 0;
      for (int idx : *sl.pending_batch) {
        const int L = (int)records[idx].seq.size();
        std::string s(L, 'A');
        double h_sum = 0.0, tl_sum = 0.0;
        int prev = -1;
        for (int j = 0; j < L; ++j) {
          int st = sl.states[offset + j];
          s[j] = TEA_ALPHABET[st];
          if (compute_confidence) {
            h_sum += (double)sl.entropies[offset + j];
            if (j > 0) tl_sum += TEA_LIKELIHOOD_SCORES[prev][st];
            prev = st;
          }
        }
        out_seqs[idx] = std::move(s);
        if (compute_confidence) {
          out_th[idx] = h_sum / (double)L;
          out_tl[idx] = (L > 1) ? (tl_sum / (double)(L - 1)) : 0.0;
        }
        offset += L;
      }
      sl.pending_batch = nullptr;
    };

    for (size_t b_idx = 0; b_idx < batches.size(); ++b_idx) {
      const auto& batch = batches[b_idx];
      int s_id = (int)(b_idx & 1);

      int T_total = 0, T_res = 0, num_tiles = 0;
      for (int idx : batch) {
        int L = (int)records[idx].seq.size();
        int R = L + 2;
        T_total += R;
        T_res += L;
        num_tiles += (R + 63) / 64;
      }
      int T_pad = (T_total <= eff_budget && T_total > (eff_budget * 3) / 4)
                      ? ((eff_budget + 255) & ~255)
                      : ((T_total + 255) & ~255);

      if (T_pad > ws.max_T || num_tiles > ws.max_tiles) {
        decodeSlot(ws.slot[0]);
        decodeSlot(ws.slot[1]);
        ws.ensure(T_pad, num_tiles, use_int8);
        ws.ensureRope(global_max_R, stream);
      }

      HostSlot& sl = ws.slot[s_id];
      decodeSlot(sl);

      int tok_cur = 0, res_cur = 0, tile_cur = 0;
      for (int idx : batch) {
        const std::string& seq = records[idx].seq;
        const int L = (int)seq.size();
        const int R = L + 2;
        const int s_start = tok_cur;
        sl.ids[tok_cur] = 0; sl.pos[tok_cur] = 0; ++tok_cur;
        for (int j = 0; j < L; ++j) {
          sl.ids[tok_cur] = AA_TO_TOKEN[(unsigned char)seq[j]];
          sl.pos[tok_cur] = j + 1;
          sl.res_to_tok[res_cur++] = tok_cur;
          ++tok_cur;
        }
        sl.ids[tok_cur] = 2; sl.pos[tok_cur] = L + 1; ++tok_cur;
        for (int q = 0; q < R; q += 64) sl.tiles[tile_cur++] = FlashTile{s_start, R, q};
      }

      CK(cudaMemcpyAsync(ws.d_ids, sl.ids, (size_t)T_total * sizeof(int), cudaMemcpyHostToDevice, stream));
      CK(cudaMemcpyAsync(ws.d_pos, sl.pos, (size_t)T_total * sizeof(int), cudaMemcpyHostToDevice, stream));
      CK(cudaMemcpyAsync(ws.d_res_to_tok, sl.res_to_tok, (size_t)T_res * sizeof(int), cudaMemcpyHostToDevice, stream));
      CK(cudaMemcpyAsync(ws.d_tiles, sl.tiles, (size_t)num_tiles * sizeof(FlashTile), cudaMemcpyHostToDevice, stream));

      // 1. Embeddings
      if (do_profile) CK(cudaEventRecord(ev[0], stream));
      {
        size_t n_vec8 = (size_t)T_pad * (C_DIM / 8);
        embedK<<<(unsigned)((n_vec8 + 255) / 256), 256, 0, stream>>>(
            ws.d_ids, W.word_emb, ws.d_x, T_total, T_pad, W.hdr.token_dropout_scale);
      }
      if (do_profile) { CK(cudaEventRecord(ev[1], stream)); CK(cudaEventSynchronize(ev[1])); ps.embed_ms += elapsedMs(ev[0], ev[1]); }

      // 2. 33 ESM2 Transformer layers
      const unsigned ln_blocks = (unsigned)((T_total + 7) / 8);
      const unsigned rope_k_blocks = (unsigned)(((size_t)T_total * N_HEADS * 4 + 255) / 256);
      const size_t gelu_vec8 = (size_t)T_total * (FFN_DIM / 8);
      const unsigned gelu_blocks = (unsigned)((gelu_vec8 + 255) / 256);
      dim3 flash_grid((unsigned)num_tiles, N_HEADS);

      for (int l = 0; l < N_LAYERS; ++l) {
        const auto& L = W.layers[l];
        if (use_int8) {
          if (do_profile) CK(cudaEventRecord(ev[0], stream));
          layerNormQuantDH256_1280K<<<ln_blocks, 256, 0, stream>>>(
              ws.d_x, ws.d_xn_q8, ws.d_sx, L.attn_ln_w_q, L.attn_ln_b_q, T_total, W.hdr.layer_norm_eps);

          if (do_profile) CK(cudaEventRecord(ev[1], stream));
          cutea_w8a8::launchW8A8Int8<cutea_w8a8::Epi::STORE_FP16>(
              ws.d_xn_q8, L.qkv_q8, ws.d_sx, L.qkv_sw, L.qkv_b, nullptr, ws.d_qkv, T_total, 3 * C_DIM, C_DIM, stream);

          if (do_profile) CK(cudaEventRecord(ev[2], stream));
          ropeKOnlyVecK<<<rope_k_blocks, 256, 0, stream>>>(ws.d_qkv, ws.d_pos, ws.d_cosSin, T_total);

          if (do_profile) CK(cudaEventRecord(ev[3], stream));
          cutea_flash::flashVarlenFp32D64K<N_HEADS, 4, 48><<<flash_grid, 128, 0, stream>>>(
              ws.d_qkv, ws.d_ctx, ws.d_cosSin, ws.d_tiles, num_tiles);

          if (do_profile) CK(cudaEventRecord(ev[4], stream));
          quantHalfDH256_1280K<<<ln_blocks, 256, 0, stream>>>(ws.d_ctx, L.s_out_inv, ws.d_xn_q8, ws.d_sx, T_total);
          cutea_w8a8::launchW8A8Int8<cutea_w8a8::Epi::ADD_RESIDUAL_FP16>(
              ws.d_xn_q8, L.out_q8, ws.d_sx, L.out_sw, L.out_b, nullptr, ws.d_x, T_total, C_DIM, C_DIM, stream);

          if (do_profile) CK(cudaEventRecord(ev[5], stream));
          layerNormQuantDH256_1280K<<<ln_blocks, 256, 0, stream>>>(
              ws.d_x, ws.d_xn_q8, ws.d_sx, L.ffn_ln_w_q, L.ffn_ln_b_q, T_total, W.hdr.layer_norm_eps);

          if (do_profile) CK(cudaEventRecord(ev[6], stream));
          cutea_w8a8::launchW8A8Int8<cutea_w8a8::Epi::GELU_STORE_FP16>(
              ws.d_xn_q8, L.fc1_q8, ws.d_sx, L.fc1_sw, L.fc1_b, L.s_fc2_inv, ws.d_h, T_total, FFN_DIM, C_DIM, stream);

          if (do_profile) CK(cudaEventRecord(ev[7], stream));
          quantHalfDH256_5120K<<<(unsigned)T_total, 320, 0, stream>>>(ws.d_h, ws.d_h_q8, ws.d_sx_h, T_total);

          if (do_profile) CK(cudaEventRecord(ev[8], stream));
          cutea_w8a8::launchW8A8Int8<cutea_w8a8::Epi::ADD_RESIDUAL_FP16>(
              ws.d_h_q8, L.fc2_q8, ws.d_sx_h, L.fc2_sw, L.fc2_b, nullptr, ws.d_x, T_total, C_DIM, FFN_DIM, stream);
        } else {
          // Hopper+ (SM >= 9.0): cuBLASLt WGMMA FP16 + exact erff GELU + FP32-score FA2
          if (do_profile) CK(cudaEventRecord(ev[0], stream));
          layerNormHalf1280K<<<ln_blocks, 256, 0, stream>>>(
              ws.d_x, ws.d_xn, L.attn_ln_w, L.attn_ln_b, T_total, W.hdr.layer_norm_eps);
          if (do_profile) CK(cudaEventRecord(ev[1], stream));
          lt.gemm(ws.d_xn, L.qkv_w, ws.d_qkv, L.qkv_b, T_pad, C_DIM, 3 * C_DIM, GemmMode::FP16_ACC32, 0.f, stream);
          if (do_profile) CK(cudaEventRecord(ev[2], stream));
          ropeKOnlyVecK<<<rope_k_blocks, 256, 0, stream>>>(ws.d_qkv, ws.d_pos, ws.d_cosSin, T_total);
          if (do_profile) CK(cudaEventRecord(ev[3], stream));
          cutea_flash::flashVarlenFp32D64K<N_HEADS, 4, 48><<<flash_grid, 128, 0, stream>>>(
              ws.d_qkv, ws.d_ctx, ws.d_cosSin, ws.d_tiles, num_tiles);
          if (do_profile) CK(cudaEventRecord(ev[4], stream));
          lt.gemm(ws.d_ctx, L.out_w, ws.d_x, L.out_b, T_pad, C_DIM, C_DIM, GemmMode::FP16_ACC32, 1.f, stream);
          if (do_profile) CK(cudaEventRecord(ev[5], stream));
          layerNormHalf1280K<<<ln_blocks, 256, 0, stream>>>(
              ws.d_x, ws.d_xn, L.ffn_ln_w, L.ffn_ln_b, T_total, W.hdr.layer_norm_eps);
          if (do_profile) CK(cudaEventRecord(ev[6], stream));
          lt.gemm(ws.d_xn, L.fc1_w, ws.d_h, L.fc1_b, T_pad, C_DIM, FFN_DIM, GemmMode::FP16_ACC32, 0.f, stream);
          if (do_profile) CK(cudaEventRecord(ev[7], stream));
          geluExactHalfK<<<gelu_blocks, 256, 0, stream>>>(ws.d_h, gelu_vec8);
          if (do_profile) CK(cudaEventRecord(ev[8], stream));
          lt.gemm(ws.d_h, L.fc2_w, ws.d_x, L.fc2_b, T_pad, FFN_DIM, C_DIM, GemmMode::FP16_ACC32, 1.f, stream);
        }

        if (do_profile) {
          CK(cudaEventRecord(ev[9], stream)); CK(cudaEventSynchronize(ev[9]));
          ps.ln1_ms  += elapsedMs(ev[0], ev[1]);
          ps.qkv_ms  += elapsedMs(ev[1], ev[2]);
          ps.rope_ms += elapsedMs(ev[2], ev[3]);
          ps.attn_ms += elapsedMs(ev[3], ev[4]);
          ps.out_ms  += elapsedMs(ev[4], ev[5]);
          ps.ln2_ms  += elapsedMs(ev[5], ev[6]);
          ps.fc1_ms  += elapsedMs(ev[6], ev[7]);
          ps.gelu_ms += elapsedMs(ev[7], ev[8]);
          ps.fc2_ms  += elapsedMs(ev[8], ev[9]);
        }
      }

      // 3. Final LayerNorm + strip BOS/EOS + TEA Head
      if (do_profile) CK(cudaEventRecord(ev[10], stream));
      int T_res_pad = (T_res + 63) & ~63;
      finalLnGather1280K<<<(unsigned)((T_res + 7) / 8), 256, 0, stream>>>(
          ws.d_x, ws.d_res_to_tok, ws.d_emb_h, W.final_ln_w, W.final_ln_b, T_res, W.hdr.layer_norm_eps);
      if (do_profile) CK(cudaEventRecord(ev[11], stream));
      lt.gemm(ws.d_emb_h, W.tea_dense_w_h, ws.d_tea, W.tea_dense_b, T_res_pad, C_DIM, C_DIM, GemmMode::FP16_OUT_F32, 0.f, stream);
      teaGeluLnF32K<<<(unsigned)((T_res + 7) / 8), 256, 0, stream>>>(ws.d_tea, W.tea_ln_w, W.tea_ln_b, T_res);
      lt.gemm(ws.d_tea, W.tea_dec_w, ws.d_logits, W.tea_dec_b, T_res_pad, C_DIM, CODEBOOK_SIZE, GemmMode::FP32_EXACT, 0.f, stream);
      argmaxEntropyK<<<(unsigned)((T_res + 255) / 256), 256, 0, stream>>>(
          ws.d_logits, ws.d_states, ws.d_entropies, T_res, compute_confidence);

      if (do_profile) {
        CK(cudaEventRecord(ev[12], stream)); CK(cudaEventSynchronize(ev[12]));
        ps.final_ln_ms += elapsedMs(ev[10], ev[11]);
        ps.tea_head_ms += elapsedMs(ev[11], ev[12]);
      }

      CK(cudaMemcpyAsync(sl.states, ws.d_states, (size_t)T_res * sizeof(uint8_t), cudaMemcpyDeviceToHost, stream));
      if (compute_confidence) {
        CK(cudaMemcpyAsync(sl.entropies, ws.d_entropies, (size_t)T_res * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      CK(cudaEventRecord(sl.done, stream));
      sl.pending_batch = &batch;
    }

    decodeSlot(ws.slot[0]);
    decodeSlot(ws.slot[1]);
    CK(cudaStreamSynchronize(stream));
  }
};

static std::vector<int> parseGpuList(const std::string& spec) {
  int dev_count = 0;
  CK(cudaGetDeviceCount(&dev_count));
  if (dev_count <= 0) throw std::runtime_error("no CUDA GPUs available");
  std::vector<int> gpus;
  if (spec == "all") {
    for (int i = 0; i < dev_count; ++i) gpus.push_back(i);
  } else {
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      int id = std::stoi(tok);
      if (id < 0 || id >= dev_count)
        throw std::runtime_error("invalid GPU id: " + tok + " (available: " + std::to_string(dev_count) + ")");
      gpus.push_back(id);
    }
  }
  if (gpus.empty()) gpus.push_back(0);
  return gpus;
}

// ---------------------------------------------------------------------------
// Persistent C ABI (implemented identically to libcutea_cpu.so)
// ---------------------------------------------------------------------------

struct CuteaHandle {
  std::vector<int> gpu_ids;
  RunConfig cfg{};
  std::vector<std::unique_ptr<GpuWorker>> workers;
  std::mutex mu;

  void init(const std::string& weights_path, const std::string& device_spec,
            int budget, bool autotune) {
    initTables();
    gpu_ids = parseGpuList(device_spec.empty() ? "0" : device_spec);
    cfg.budget = budget;
    cfg.autotune = autotune;
    cfg.confidence_headers = true;
    cfg.profile = false;

    MappedFile weights_mf(weights_path);
    const int G = (int)gpu_ids.size();
    workers.resize(G);
    std::vector<std::thread> ths;
    std::mutex err_mu;
    std::exception_ptr err_ptr = nullptr;
    for (int g = 0; g < G; ++g) {
      workers[g] = std::make_unique<GpuWorker>();
      ths.emplace_back([&, g]() {
        try {
          workers[g]->initDevice(gpu_ids[g], weights_mf, cfg, 2048);
        } catch (...) {
          std::lock_guard<std::mutex> lk(err_mu);
          if (!err_ptr) err_ptr = std::current_exception();
        }
      });
    }
    for (auto& th : ths) th.join();
    if (err_ptr) std::rethrow_exception(err_ptr);
  }

  void convertRecords(const std::vector<SeqRecord>& records,
                      bool compute_confidence,
                      std::vector<std::string>& out_seqs,
                      std::vector<double>& out_th,
                      std::vector<double>& out_tl) {
    std::lock_guard<std::mutex> lk(mu);
    const size_t n = records.size();
    out_seqs.assign(n, "");
    if (compute_confidence) {
      out_th.assign(n, 0.0);
      out_tl.assign(n, 0.0);
    }
    if (n == 0) return;

    int global_max_R = 0;
    for (const auto& r : records) global_max_R = std::max(global_max_R, (int)r.seq.size() + 2);

    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return records[a].seq.size() > records[b].seq.size();
    });

    const int G = (int)workers.size();
    std::vector<std::vector<int>> shards(G);
    for (size_t i = 0; i < order.size(); ++i) {
      int block = (int)(i / (size_t)G);
      int pos = (int)(i % (size_t)G);
      int g = (block & 1) ? (G - 1 - pos) : pos;
      shards[g].push_back(order[i]);
    }

    std::vector<ProfileStats> ps_gpu(G);
    if (G == 1) {
      workers[0]->setShard(records, shards[0], global_max_R);
      workers[0]->runShard(compute_confidence, records, out_seqs, out_th, out_tl, false, ps_gpu[0], global_max_R);
    } else {
      std::vector<std::thread> ths;
      std::mutex err_mu;
      std::exception_ptr err_ptr = nullptr;
      for (int g = 0; g < G; ++g) {
        if (shards[g].empty()) continue;
        ths.emplace_back([&, g]() {
          try {
            workers[g]->setShard(records, shards[g], global_max_R);
            workers[g]->runShard(compute_confidence, records, out_seqs, out_th, out_tl, false, ps_gpu[g], global_max_R);
          } catch (...) {
            std::lock_guard<std::mutex> elk(err_mu);
            if (!err_ptr) err_ptr = std::current_exception();
          }
        });
      }
      for (auto& th : ths) th.join();
      if (err_ptr) std::rethrow_exception(err_ptr);
    }
  }
};

extern "C" {

int cutea_device_count(void) {
  int n = 0;
  cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess || n <= 0) {
    cudaGetLastError();  // clear sticky error when no GPU is present
    return 0;
  }
  return n;
}

CuteaHandle* cutea_create(const char* weights_path,
                          const char* device_spec,
                          int budget,
                          int /*num_threads*/,
                          int autotune,
                          char* err_buf,
                          int err_buf_len) {
  try {
    if (!weights_path || !*weights_path) throw std::runtime_error("weights_path is empty");
    auto h = std::make_unique<CuteaHandle>();
    h->init(weights_path, device_spec ? device_spec : "0", budget, autotune != 0);
    return h.release();
  } catch (const std::exception& ex) {
    setErr(err_buf, err_buf_len, ex.what());
    return nullptr;
  }
}

void cutea_backend_info(const CuteaHandle* h, char* buf, int buf_len) {
  if (!h || h->workers.empty() || !buf || buf_len <= 0) return;
  const auto& w0 = *h->workers[0];
  snprintf(buf, (size_t)buf_len,
           "cuda: %zu GPU(s) (%s SM %d.%d, %s, fp32-fa2, budget=%d)",
           h->workers.size(), w0.prop.name, w0.prop.major, w0.prop.minor,
           w0.use_int8 ? "int8-dh256" : "fp16-exact", w0.eff_budget);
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
    if (n_seqs <= 0) return 0;
    std::vector<SeqRecord> records(n_seqs);
    for (int i = 0; i < n_seqs; ++i) {
      int L = lens[i];
      if (L <= 0 || !seqs[i]) throw std::runtime_error("empty amino-acid sequence in batch");
      std::string s(L, 'A');
      for (int j = 0; j < L; ++j) s[j] = (char)normalizeAaChar(seqs[i][j]);
      records[i].seq = std::move(s);
    }
    const bool need_conf = (out_th != nullptr && out_tl != nullptr);
    std::vector<std::string> out_seqs;
    std::vector<double> th, tl;
    h->convertRecords(records, need_conf, out_seqs, th, tl);

    size_t off = 0;
    for (int i = 0; i < n_seqs; ++i) {
      memcpy(out_buf + off, out_seqs[i].data(), (size_t)lens[i]);
      off += (size_t)lens[i];
      if (need_conf) {
        out_th[i] = th[i];
        out_tl[i] = tl[i];
      }
    }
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
    size_t tot = 0;
    for (const auto& r : records) tot += r.seq.size();
    std::vector<std::string> out_seqs;
    std::vector<double> th, tl;
    h->convertRecords(records, confidence_headers != 0, out_seqs, th, tl);
    writeFastaFast(output_path, records, out_seqs, th, tl, confidence_headers != 0);
    auto t1 = std::chrono::steady_clock::now();
    if (out_n_seqs) *out_n_seqs = (int)records.size();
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

#ifndef CUTEA_BUILD_SHARED
static void printUsage() {
  fputs(
      "Usage: cutea --weights=FILE --fasta=IN.fa --output=OUT.tea.fa [options]\n"
      "Options:\n"
      "  --weights=FILE            Path to exported cuTEA binary weights (.bin, v2 calibrated)\n"
      "  --fasta=FILE, -f FILE     Input amino-acid FASTA\n"
      "  --output=FILE, -o FILE    Output TEA FASTA\n"
      "  --gpus=0|all|0,1,...      GPUs to shard across (default: 0)\n"
      "  --budget=N                Packed token budget per batch (default: auto 16384 A100/H200, 6144 L40S)\n"
      "  --no-confidence-headers   Omit |TH=...|TL=... from FASTA headers\n"
      "  --no-autotune             Skip empirical cuBLASLt algorithm benchmarking\n"
      "  --profile                 Print per-stage GPU kernel timing breakdown\n"
      "  --repeat=K                Run conversion K times\n"
      "  --warmup                  Run one un-timed warmup pass before timing\n"
      "  --overwrite               Overwrite existing output file\n",
      stdout);
}

int main(int argc, char** argv) {
  try {
    std::string weights_path, fasta_path, output_path, gpu_spec = "0";
    RunConfig cfg{};
    bool warmup = false;
    bool overwrite = false;
    int repeat = 1;

    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "-h" || a == "--help") { printUsage(); return 0; }
      else if (a.rfind("--weights=", 0) == 0) weights_path = a.substr(10);
      else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
      else if (a.rfind("--fasta=", 0) == 0) fasta_path = a.substr(8);
      else if ((a == "--fasta" || a == "-f") && i + 1 < argc) fasta_path = argv[++i];
      else if (a.rfind("--output=", 0) == 0) output_path = a.substr(9);
      else if ((a == "--output" || a == "-o") && i + 1 < argc) output_path = argv[++i];
      else if (a.rfind("--gpus=", 0) == 0) gpu_spec = a.substr(7);
      else if (a.rfind("--budget=", 0) == 0) cfg.budget = std::stoi(a.substr(9));
      else if (a == "--no-autotune") cfg.autotune = false;
      else if (a == "--no-confidence-headers") cfg.confidence_headers = false;
      else if (a == "--confidence-headers") cfg.confidence_headers = true;
      else if (a == "--profile") cfg.profile = true;
      else if (a == "--warmup") warmup = true;
      else if (a == "--overwrite") overwrite = true;
      else if (a.rfind("--repeat=", 0) == 0) repeat = std::stoi(a.substr(9));
      else throw std::runtime_error("unknown argument: " + a);
    }

    if (weights_path.empty() || fasta_path.empty() || output_path.empty()) {
      printUsage();
      return 1;
    }
    if (!overwrite) {
      std::ifstream check(output_path);
      if (check.good()) throw std::runtime_error("output file already exists: " + output_path);
    }

    initTables();
    std::vector<int> gpu_ids = parseGpuList(gpu_spec);

    std::vector<SeqRecord> records = readFastaFast(fasta_path);
    size_t total_residues = 0;
    int global_max_R = 0;
    for (const auto& r : records) {
      total_residues += r.seq.size();
      global_max_R = std::max(global_max_R, (int)r.seq.size() + 2);
    }
    std::vector<int> order(records.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      return records[a].seq.size() > records[b].seq.size();
    });

    const int G = (int)gpu_ids.size();
    std::vector<std::vector<int>> shards(G);
    for (size_t i = 0; i < order.size(); ++i) {
      int block = (int)(i / (size_t)G);
      int pos = (int)(i % (size_t)G);
      int g = (block & 1) ? (G - 1 - pos) : pos;
      shards[g].push_back(order[i]);
    }

    auto t_load0 = std::chrono::steady_clock::now();
    MappedFile weights_mf(weights_path);
    std::vector<std::unique_ptr<GpuWorker>> workers(G);
    {
      std::vector<std::thread> init_threads;
      std::mutex err_mu;
      std::exception_ptr err_ptr = nullptr;
      for (int g = 0; g < G; ++g) {
        workers[g] = std::make_unique<GpuWorker>();
        init_threads.emplace_back([&, g]() {
          try {
            workers[g]->initDevice(gpu_ids[g], weights_mf, cfg, global_max_R);
            workers[g]->setShard(records, shards[g], global_max_R);
          } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!err_ptr) err_ptr = std::current_exception();
          }
        });
      }
      for (auto& th : init_threads) th.join();
      if (err_ptr) std::rethrow_exception(err_ptr);
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

    size_t total_batches = 0;
    for (int g = 0; g < G; ++g) total_batches += workers[g]->batches.size();
    fprintf(stderr, "cutea: GPUs=%d (%s SM %d.%d), weights=%.2fs (calib=%d), budget=%d, engine=%s, attn=fp32-fa2\n",
            G, workers[0]->prop.name, workers[0]->prop.major, workers[0]->prop.minor,
            load_s, (int)workers[0]->W.has_calib, workers[0]->eff_budget,
            workers[0]->use_int8 ? "int8-dh256" : "fp16-exact");

    std::vector<std::string> out_seqs(records.size());
    std::vector<double> out_th(records.size(), 0.0);
    std::vector<double> out_tl(records.size(), 0.0);

    auto runPass = [&](bool do_profile, ProfileStats& ps_out) -> double {
      auto t0 = std::chrono::steady_clock::now();
      std::vector<ProfileStats> ps_gpu(G);
      if (G == 1) {
        workers[0]->runShard(cfg.confidence_headers, records, out_seqs, out_th, out_tl, do_profile, ps_gpu[0], global_max_R);
      } else {
        std::vector<std::thread> ths;
        for (int g = 0; g < G; ++g) {
          ths.emplace_back([&, g]() {
            workers[g]->runShard(cfg.confidence_headers, records, out_seqs, out_th, out_tl, do_profile && (g == 0), ps_gpu[g], global_max_R);
          });
        }
        for (auto& th : ths) th.join();
      }
      if (do_profile) ps_out = ps_gpu[0];
      writeFastaFast(output_path, records, out_seqs, out_th, out_tl, cfg.confidence_headers);
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double>(t1 - t0).count();
    };

    if (warmup) {
      ProfileStats dummy{};
      double ws_s = runPass(false, dummy);
      fprintf(stderr, "cutea: warmup=%.3fs\n", ws_s);
    }

    ProfileStats ps{};
    double best_s = 1e30, sum_s = 0.0;
    for (int r = 0; r < repeat; ++r) {
      ProfileStats cur{};
      double dt = runPass(cfg.profile && (r == repeat - 1), cur);
      if (r == repeat - 1) ps = cur;
      best_s = std::min(best_s, dt);
      sum_s += dt;
      fprintf(stdout,
              "Converted %zu sequences (%zu residues) in %.3fs, excluding model load. (%.0f res/s, %zu batches)\n",
              records.size(), total_residues, dt, (double)total_residues / dt, total_batches);
    }
    if (repeat > 1) {
      fprintf(stderr, "cutea: repeat=%d best=%.3fs mean=%.3fs (%.0f res/s best)\n",
              repeat, best_s, sum_s / repeat, (double)total_residues / best_s);
    }
    if (cfg.profile) {
      double tot = ps.embed_ms + ps.ln1_ms + ps.qkv_ms + ps.rope_ms + ps.attn_ms +
                   ps.out_ms + ps.ln2_ms + ps.fc1_ms + ps.gelu_ms + ps.fc2_ms +
                   ps.final_ln_ms + ps.tea_head_ms;
      fprintf(stderr,
              "cutea profile (GPU0 ms, total=%.1f ms):\n"
              "  embed=%.2f  ln1=%.2f  qkv=%.2f  ropeK=%.2f  attn=%.2f\n"
              "  out=%.2f  ln2=%.2f  fc1=%.2f  gelu=%.2f  fc2=%.2f\n"
              "  final_ln=%.2f  tea_head=%.2f\n",
              tot, ps.embed_ms, ps.ln1_ms, ps.qkv_ms, ps.rope_ms, ps.attn_ms,
              ps.out_ms, ps.ln2_ms, ps.fc1_ms, ps.gelu_ms, ps.fc2_ms,
              ps.final_ln_ms, ps.tea_head_ms);
    }
    return 0;
  } catch (const std::exception& ex) {
    fprintf(stderr, "cutea error: %s\n", ex.what());
    return 1;
  }
}
#endif  // !CUTEA_BUILD_SHARED
