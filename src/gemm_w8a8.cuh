#pragma once
// cuTEA: Pure-PTX W8A8 INT8 Tensor Core GEMM with Register-Fused Epilogues (SM >= 8.0)
//   - mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 (624 TOPS A100, 733 TOPS L40S)
//   - Auto-dispatches 2-block/SM 128x128x64 (128 regs, 0 spills) on SM 8.0 and 128x256x64 on SM 8.9
//   - 4-stage cp.async pipeline with 1 __syncthreads()/K-iter + zero-conflict XOR swizzle
//   - 2D L2 CTA rasterization + 128-bit uint4 coalesced shared-memory epilogue
//   - Register-fused per-row sx[tok] * per-channel sw[col] + bias + {STORE_FP16 | ADD_RESIDUAL_FP16 | exact GELU}

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace cutea_w8a8 {

enum class Epi : int {
  STORE_FP16        = 0,  // C[m,n] = half(acc * sx[m] * sw[n] + bias[n])
  ADD_RESIDUAL_FP16 = 1,  // C[m,n] = half(float(C[m,n]) + acc * sx[m] * sw[n] + bias[n])
  GELU_STORE_FP16   = 2,  // C[m,n] = half(gelu(acc * sx[m] * sw[n] + bias[n]) * (s_out_inv ? s_out_inv[n] : 1))
};

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
               :: "r"(d), "l"(src), "r"(bytes) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}

__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldsm4(uint32_t r[4], const void* ptr) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a) : "memory");
}

__device__ __forceinline__ void mma_i8(int32_t d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

constexpr size_t W8A8_SMEM_128x256 = 4 * (128 + 256) * 64;  // 98,304 bytes (96 KB)
constexpr size_t W8A8_SMEM_128x128 = 4 * (128 + 128) * 64;  // 65,536 bytes (64 KB -> 2 blocks/SM on A100!)

// High-occupancy 128x128x64 4-stage W8A8 INT8 GEMM (2 blocks/SM = 16 warps/SM on A100, <=128 regs, 0 spills)
template <Epi EPI>
__global__ void __launch_bounds__(256, 2)
gemmW8A8_128x128K(const uint8_t* __restrict__ A,
                  const uint8_t* __restrict__ B,
                  const float* __restrict__ sx,
                  const float* __restrict__ sw,
                  const __half* __restrict__ bias,
                  const float* __restrict__ s_out_inv,
                  __half* __restrict__ C,
                  int M, int N, int K) {
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 64;
  constexpr int STAGES = 4;
  constexpr int STAGE_BYTES = (BM + BN) * BK;
  constexpr int GROUP_M = 8;

  const int tiles_m = (M + BM - 1) >> 7;
  const int tiles_n = (N + BN - 1) >> 7;
  const int group_size = GROUP_M * tiles_n;
  const int group_id = blockIdx.x / group_size;
  const int first_m = group_id * GROUP_M;
  const int gm = min(GROUP_M, tiles_m - first_m);
  const int in_group = blockIdx.x % group_size;
  const int bm = first_m + (in_group % gm);
  const int bn = in_group / gm;

  const int m0 = bm * BM;
  const int n0 = bn * BN;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int mat = lane >> 3;
  const int g = lane >> 2;
  const int tig = lane & 3;

  extern __shared__ __align__(128) uint8_t smem[];
  auto Ast = [&](int st) -> uint8_t* { return smem + st * STAGE_BYTES; };
  auto Bst = [&](int st) -> uint8_t* { return smem + st * STAGE_BYTES + BM * BK; };

  const int r0_ld = tid >> 2;
  const int c16_ld = tid & 3;
  const int off0 = (r0_ld)      * BK + (c16_ld ^ ((r0_ld >> 1) & 3)) * 16;
  const int off1 = (r0_ld + 64) * BK + (c16_ld ^ (((r0_ld + 64) >> 1) & 3)) * 16;

  const bool av0 = (m0 + r0_ld) < M;
  const bool av1 = (m0 + r0_ld + 64) < M;
  const bool bv0 = (n0 + r0_ld) < N;
  const bool bv1 = (n0 + r0_ld + 64) < N;

  const uint8_t* ag0 = av0 ? (A + (size_t)(m0 + r0_ld) * K + c16_ld * 16) : A;
  const uint8_t* ag1 = av1 ? (A + (size_t)(m0 + r0_ld + 64) * K + c16_ld * 16) : A;
  const uint8_t* bg0 = bv0 ? (B + (size_t)(n0 + r0_ld) * K + c16_ld * 16) : B;
  const uint8_t* bg1 = bv1 ? (B + (size_t)(n0 + r0_ld + 64) * K + c16_ld * 16) : B;

  auto issueStage = [&](int k_tile, int st) {
    uint8_t* As = Ast(st);
    uint8_t* Bs = Bst(st);
    const size_t k_off = (size_t)k_tile * BK;
    cpAsync16(As + off0, ag0 + k_off, av0);
    cpAsync16(As + off1, ag1 + k_off, av1);
    cpAsync16(Bs + off0, bg0 + k_off, bv0);
    cpAsync16(Bs + off1, bg1 + k_off, bv1);
    cpCommit();
  };

  int32_t acc[4][4][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int num_k = K >> 6;
  if (num_k > 0) issueStage(0, 0);
  if (num_k > 1) issueStage(1, 1);
  if (num_k > 2) issueStage(2, 2);

  const int a_row_base = warp_m * 64 + (mat & 1) * 8 + (lane & 7);
  const int b_row_base = warp_n * 32 + (mat >> 1) * 8 + (lane & 7);

  for (int kt = 0; kt < num_k; ++kt) {
    if (kt + 3 < num_k) cpWait<2>();
    else                cpWait<0>();
    __syncthreads();

    if (kt + 3 < num_k) issueStage(kt + 3, (kt + 3) & (STAGES - 1));

    const uint8_t* As = Ast(kt & (STAGES - 1));
    const uint8_t* Bs = Bst(kt & (STAGES - 1));

    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t af[4][4];
      uint32_t bf[2][4];
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r = a_row_base + mi * 16;
        int c16 = ks * 2 + (mat >> 1);
        int sw16 = c16 ^ ((r >> 1) & 3);
        ldsm4(af[mi], As + r * BK + sw16 * 16);
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < 2; ++ni2) {
        int r = b_row_base + ni2 * 16;
        int c16 = ks * 2 + (mat & 1);
        int sw16 = c16 ^ ((r >> 1) & 3);
        ldsm4(bf[ni2], Bs + r * BK + sw16 * 16);
      }
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni2 = 0; ni2 < 2; ++ni2) {
          mma_i8(acc[mi][2 * ni2],     af[mi], bf[ni2][0], bf[ni2][1]);
          mma_i8(acc[mi][2 * ni2 + 1], af[mi], bf[ni2][2], bf[ni2][3]);
        }
      }
    }
  }

  __syncthreads();
  constexpr int SM_STRIDE = BN + 8;
  __half* smem_c = reinterpret_cast<__half*>(smem);

  float sx0[4], sx1[4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = m0 + warp_m * 64 + mi * 16 + g;
    int r1 = r0 + 8;
    sx0[mi] = (r0 < M) ? __ldg(sx + r0) : 0.f;
    sx1[mi] = (r1 < M) ? __ldg(sx + r1) : 0.f;
  }

  constexpr float INV_SQRT2 = 0.70710678118654752f;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int lc = warp_n * 32 + ni * 8 + 2 * tig;
    const int col = n0 + lc;
    const float w0 = __ldg(sw + col);
    const float w1 = __ldg(sw + col + 1);
    float b0v = 0.f, b1v = 0.f;
    if (bias) {
      float2 bf2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias + col)));
      b0v = bf2.x; b1v = bf2.y;
    }
    float so0 = 1.f, so1 = 1.f;
    if constexpr (EPI == Epi::GELU_STORE_FP16) {
      if (s_out_inv) { so0 = __ldg(s_out_inv + col); so1 = __ldg(s_out_inv + col + 1); }
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int lr0 = warp_m * 64 + mi * 16 + g;
      const int lr1 = lr0 + 8;
      float x0 = (float)acc[mi][ni][0] * sx0[mi] * w0 + b0v;
      float x1 = (float)acc[mi][ni][1] * sx0[mi] * w1 + b1v;
      float x2 = (float)acc[mi][ni][2] * sx1[mi] * w0 + b0v;
      float x3 = (float)acc[mi][ni][3] * sx1[mi] * w1 + b1v;
      if constexpr (EPI == Epi::GELU_STORE_FP16) {
        x0 = (0.5f * x0 * (1.f + erff(x0 * INV_SQRT2))) * so0;
        x1 = (0.5f * x1 * (1.f + erff(x1 * INV_SQRT2))) * so1;
        x2 = (0.5f * x2 * (1.f + erff(x2 * INV_SQRT2))) * so0;
        x3 = (0.5f * x3 * (1.f + erff(x3 * INV_SQRT2))) * so1;
      }
      *reinterpret_cast<__half2*>(smem_c + lr0 * SM_STRIDE + lc) = __floats2half2_rn(x0, x1);
      *reinterpret_cast<__half2*>(smem_c + lr1 * SM_STRIDE + lc) = __floats2half2_rn(x2, x3);
    }
  }
  __syncthreads();

  const int c8 = tid & 15;
  const int r_init = tid >> 4;
  #pragma unroll
  for (int step = 0; step < 8; ++step) {
    int lr = r_init + step * 16;
    int gr = m0 + lr;
    if (gr < M) {
      uint4 val = *reinterpret_cast<const uint4*>(smem_c + lr * SM_STRIDE + c8 * 8);
      uint4* dst = reinterpret_cast<uint4*>(C + (size_t)gr * N + n0 + c8 * 8);
      if constexpr (EPI == Epi::ADD_RESIDUAL_FP16) {
        uint4 prev = *dst;
        __half2* ph = reinterpret_cast<__half2*>(&prev);
        const __half2* vh = reinterpret_cast<const __half2*>(&val);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ph[i] = __hadd2(ph[i], vh[i]);
        *dst = prev;
      } else {
        *dst = val;
      }
    }
  }
}

// Wide 128x256x64 4-stage W8A8 INT8 GEMM (optimal on Ada L40S / 4090)
template <Epi EPI>
__global__ void __launch_bounds__(256, 1)
gemmW8A8K(const uint8_t* __restrict__ A,
          const uint8_t* __restrict__ B,
          const float* __restrict__ sx,
          const float* __restrict__ sw,
          const __half* __restrict__ bias,
          const float* __restrict__ s_out_inv,
          __half* __restrict__ C,
          int M, int N, int K) {
  constexpr int BM = 128;
  constexpr int BN = 256;
  constexpr int BK = 64;
  constexpr int STAGES = 4;
  constexpr int STAGE_BYTES = (BM + BN) * BK;
  constexpr int GROUP_M = 8;

  const int tiles_m = (M + BM - 1) >> 7;
  const int tiles_n = (N + BN - 1) >> 8;
  const int group_size = GROUP_M * tiles_n;
  const int group_id = blockIdx.x / group_size;
  const int first_m = group_id * GROUP_M;
  const int gm = min(GROUP_M, tiles_m - first_m);
  const int in_group = blockIdx.x % group_size;
  const int bm = first_m + (in_group % gm);
  const int bn = in_group / gm;

  const int m0 = bm * BM;
  const int n0 = bn * BN;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp >> 2;
  const int warp_n = warp & 3;
  const int mat = lane >> 3;
  const int g = lane >> 2;
  const int tig = lane & 3;

  extern __shared__ __align__(128) uint8_t smem[];
  auto Ast = [&](int st) -> uint8_t* { return smem + st * STAGE_BYTES; };
  auto Bst = [&](int st) -> uint8_t* { return smem + st * STAGE_BYTES + BM * BK; };

  const int r0_ld = tid >> 2;
  const int c16_ld = tid & 3;
  const int a_off0 = (r0_ld)       * BK + (c16_ld ^ ((r0_ld >> 1) & 3)) * 16;
  const int a_off1 = (r0_ld + 64)  * BK + (c16_ld ^ (((r0_ld + 64) >> 1) & 3)) * 16;
  const int b_off2 = (r0_ld + 128) * BK + (c16_ld ^ (((r0_ld + 128) >> 1) & 3)) * 16;
  const int b_off3 = (r0_ld + 192) * BK + (c16_ld ^ (((r0_ld + 192) >> 1) & 3)) * 16;

  const bool av0 = (m0 + r0_ld) < M;
  const bool av1 = (m0 + r0_ld + 64) < M;
  const bool bv0 = (n0 + r0_ld) < N;
  const bool bv1 = (n0 + r0_ld + 64) < N;
  const bool bv2 = (n0 + r0_ld + 128) < N;
  const bool bv3 = (n0 + r0_ld + 192) < N;

  const uint8_t* ag0 = av0 ? (A + (size_t)(m0 + r0_ld) * K + c16_ld * 16) : A;
  const uint8_t* ag1 = av1 ? (A + (size_t)(m0 + r0_ld + 64) * K + c16_ld * 16) : A;
  const uint8_t* bg0 = bv0 ? (B + (size_t)(n0 + r0_ld) * K + c16_ld * 16) : B;
  const uint8_t* bg1 = bv1 ? (B + (size_t)(n0 + r0_ld + 64) * K + c16_ld * 16) : B;
  const uint8_t* bg2 = bv2 ? (B + (size_t)(n0 + r0_ld + 128) * K + c16_ld * 16) : B;
  const uint8_t* bg3 = bv3 ? (B + (size_t)(n0 + r0_ld + 192) * K + c16_ld * 16) : B;

  auto issueStage = [&](int k_tile, int st) {
    uint8_t* As = Ast(st);
    uint8_t* Bs = Bst(st);
    const size_t k_off = (size_t)k_tile * BK;
    cpAsync16(As + a_off0, ag0 + k_off, av0);
    cpAsync16(As + a_off1, ag1 + k_off, av1);
    cpAsync16(Bs + a_off0, bg0 + k_off, bv0);
    cpAsync16(Bs + a_off1, bg1 + k_off, bv1);
    cpAsync16(Bs + b_off2, bg2 + k_off, bv2);
    cpAsync16(Bs + b_off3, bg3 + k_off, bv3);
    cpCommit();
  };

  int32_t acc[4][8][4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 8; ++ni)
      acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

  const int num_k = K >> 6;
  if (num_k > 0) issueStage(0, 0);
  if (num_k > 1) issueStage(1, 1);
  if (num_k > 2) issueStage(2, 2);

  const int a_row_base = warp_m * 64 + (mat & 1) * 8 + (lane & 7);
  const int b_row_base = warp_n * 64 + (mat >> 1) * 8 + (lane & 7);

  for (int kt = 0; kt < num_k; ++kt) {
    if (kt + 3 < num_k) cpWait<2>();
    else                cpWait<0>();
    __syncthreads();

    if (kt + 3 < num_k) issueStage(kt + 3, (kt + 3) & (STAGES - 1));

    const uint8_t* As = Ast(kt & (STAGES - 1));
    const uint8_t* Bs = Bst(kt & (STAGES - 1));

    uint32_t af[2][4][4];
    uint32_t bf[2][4][4];

    auto loadFrag = [&](int ks, int buf) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        int r = a_row_base + mi * 16;
        int c16 = ks * 2 + (mat >> 1);
        int sw16 = c16 ^ ((r >> 1) & 3);
        ldsm4(af[buf][mi], As + r * BK + sw16 * 16);
      }
      #pragma unroll
      for (int ni2 = 0; ni2 < 4; ++ni2) {
        int r = b_row_base + ni2 * 16;
        int c16 = ks * 2 + (mat & 1);
        int sw16 = c16 ^ ((r >> 1) & 3);
        ldsm4(bf[buf][ni2], Bs + r * BK + sw16 * 16);
      }
    };

    auto runMma = [&](int buf) {
      #pragma unroll
      for (int mi = 0; mi < 4; ++mi) {
        #pragma unroll
        for (int ni2 = 0; ni2 < 4; ++ni2) {
          mma_i8(acc[mi][2 * ni2],     af[buf][mi], bf[buf][ni2][0], bf[buf][ni2][1]);
          mma_i8(acc[mi][2 * ni2 + 1], af[buf][mi], bf[buf][ni2][2], bf[buf][ni2][3]);
        }
      }
    };

    loadFrag(0, 0);
    loadFrag(1, 1);
    runMma(0);
    runMma(1);
  }

  __syncthreads();
  constexpr int SM_STRIDE = BN + 8;
  __half* smem_c = reinterpret_cast<__half*>(smem);

  float sx0[4], sx1[4];
  #pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    int r0 = m0 + warp_m * 64 + mi * 16 + g;
    int r1 = r0 + 8;
    sx0[mi] = (r0 < M) ? __ldg(sx + r0) : 0.f;
    sx1[mi] = (r1 < M) ? __ldg(sx + r1) : 0.f;
  }

  constexpr float INV_SQRT2 = 0.70710678118654752f;
  #pragma unroll
  for (int ni = 0; ni < 8; ++ni) {
    const int lc = warp_n * 64 + ni * 8 + 2 * tig;
    const int col = n0 + lc;
    const float w0 = __ldg(sw + col);
    const float w1 = __ldg(sw + col + 1);
    float b0v = 0.f, b1v = 0.f;
    if (bias) {
      float2 bf2 = __half22float2(__ldg(reinterpret_cast<const __half2*>(bias + col)));
      b0v = bf2.x; b1v = bf2.y;
    }
    float so0 = 1.f, so1 = 1.f;
    if constexpr (EPI == Epi::GELU_STORE_FP16) {
      if (s_out_inv) { so0 = __ldg(s_out_inv + col); so1 = __ldg(s_out_inv + col + 1); }
    }
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
      const int lr0 = warp_m * 64 + mi * 16 + g;
      const int lr1 = lr0 + 8;
      float x0 = (float)acc[mi][ni][0] * sx0[mi] * w0 + b0v;
      float x1 = (float)acc[mi][ni][1] * sx0[mi] * w1 + b1v;
      float x2 = (float)acc[mi][ni][2] * sx1[mi] * w0 + b0v;
      float x3 = (float)acc[mi][ni][3] * sx1[mi] * w1 + b1v;
      if constexpr (EPI == Epi::GELU_STORE_FP16) {
        x0 = (0.5f * x0 * (1.f + erff(x0 * INV_SQRT2))) * so0;
        x1 = (0.5f * x1 * (1.f + erff(x1 * INV_SQRT2))) * so1;
        x2 = (0.5f * x2 * (1.f + erff(x2 * INV_SQRT2))) * so0;
        x3 = (0.5f * x3 * (1.f + erff(x3 * INV_SQRT2))) * so1;
      }
      *reinterpret_cast<__half2*>(smem_c + lr0 * SM_STRIDE + lc) = __floats2half2_rn(x0, x1);
      *reinterpret_cast<__half2*>(smem_c + lr1 * SM_STRIDE + lc) = __floats2half2_rn(x2, x3);
    }
  }
  __syncthreads();

  const int c8 = tid & 31;
  const int r_init = tid >> 5;
  #pragma unroll
  for (int step = 0; step < 16; ++step) {
    int lr = r_init + step * 8;
    int gr = m0 + lr;
    if (gr < M) {
      uint4 val = *reinterpret_cast<const uint4*>(smem_c + lr * SM_STRIDE + c8 * 8);
      uint4* dst = reinterpret_cast<uint4*>(C + (size_t)gr * N + n0 + c8 * 8);
      if constexpr (EPI == Epi::ADD_RESIDUAL_FP16) {
        uint4 prev = *dst;
        __half2* ph = reinterpret_cast<__half2*>(&prev);
        const __half2* vh = reinterpret_cast<const __half2*>(&val);
        #pragma unroll
        for (int i = 0; i < 4; ++i) ph[i] = __hadd2(ph[i], vh[i]);
        *dst = prev;
      } else {
        *dst = val;
      }
    }
  }
}

template <Epi EPI>
inline void launchW8A8Int8(const void* A, const void* B,
                           const float* sx, const float* sw,
                           const __half* bias, const float* s_out_inv,
                           __half* C, int M, int N, int K, cudaStream_t stream) {
  static int dev_sm[16] = {};
  static bool cfg_256[16] = {};
  static bool cfg_128[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  int slot = (dev & 15);
  if (dev_sm[slot] == 0) {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, dev);
    dev_sm[slot] = p.major * 10 + p.minor;
  }
  // A100 (SM 8.0) prefers 2-block/SM 128x128; Ada (SM 8.9) prefers 128x256
  bool use_128 = (dev_sm[slot] == 80) || (N <= 1280 && dev_sm[slot] != 89);
  if (use_128) {
    if (!cfg_128[slot]) {
      cudaFuncSetAttribute(gemmW8A8_128x128K<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)W8A8_SMEM_128x128);
      cfg_128[slot] = true;
    }
    int tiles_m = (M + 127) >> 7;
    int tiles_n = (N + 127) >> 7;
    gemmW8A8_128x128K<EPI><<<(unsigned)(tiles_m * tiles_n), 256, W8A8_SMEM_128x128, stream>>>(
        static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(B),
        sx, sw, bias, s_out_inv, C, M, N, K);
  } else {
    if (!cfg_256[slot]) {
      cudaFuncSetAttribute(gemmW8A8K<EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)W8A8_SMEM_128x256);
      cfg_256[slot] = true;
    }
    int tiles_m = (M + 127) >> 7;
    int tiles_n = (N + 255) >> 8;
    gemmW8A8K<EPI><<<(unsigned)(tiles_m * tiles_n), 256, W8A8_SMEM_128x256, stream>>>(
        static_cast<const uint8_t*>(A), static_cast<const uint8_t*>(B),
        sx, sw, bias, s_out_inv, C, M, N, K);
  }
}

}  // namespace cutea_w8a8
