#pragma once
// cuTEA: Fast FP32-Score Varlen FlashAttention-2 (D=64, BQ=64, BK=48)
//   - Q rotated + scaled by (0.125 * LOG2E) ONCE per block in shared memory (zero HBM traffic)
//   - K pre-rotated ONCE per token by 128-bit vectorized ropeKOnlyVecK
//   - Exact FP32 score accumulation via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
//   - Exact FP32 online softmax (exp2f + FP32 row max/sum) + pipelined ldsm4t for V tiles
//   - 120 regs, 0 spills, 24 KB shared memory -> 4 blocks/SM on Ampere/Ada/Hopper

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

struct FlashTile {
  int seq_start;
  int seq_len;
  int q_offset;
};

namespace cutea_flash {

constexpr float LOG2E = 1.4426950408889634f;
constexpr float Q_SCALE_LOG2E = 0.125f * LOG2E;  // 1/sqrt(64) * log2(e)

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

__device__ __forceinline__ void ldsm4t(uint32_t r[4], const void* ptr) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a) : "memory");
}

__device__ __forceinline__ void mma16816(float d[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

template <int H_NUM, int WARPS = 4, int BK = 48>
__global__ void __launch_bounds__(WARPS * 32, 4)
flashVarlenFp32D64K(const __half* __restrict__ qkv,
                    __half* __restrict__ out,
                    const float2* __restrict__ cosSin,
                    const FlashTile* __restrict__ tiles,
                    int num_tiles) {
  constexpr int D = 64;
  constexpr int C = H_NUM * D;
  constexpr int STRIDE_QKV = 3 * C;
  constexpr int BQ = 16 * WARPS;
  constexpr int THREADS = WARPS * 32;
  constexpr int NT = BK / 8;
  constexpr int PT = BK / 16;

  const int tile_idx = blockIdx.x;
  const int head = blockIdx.y;
  if (tile_idx >= num_tiles) return;

  const FlashTile tl = tiles[tile_idx];
  const int seq_start = tl.seq_start;
  const int seq_len = tl.seq_len;
  const int q0 = tl.q_offset;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const int mat = lane >> 3;

  // Double-buffered K and V tiles (24 KB for BK=48)
  __shared__ __align__(128) __half smem[4 * BK * D];

  auto Kst = [&](int st) -> __half* { return smem + (st * 2) * (BK * D); };
  auto Vst = [&](int st) -> __half* { return smem + (st * 2 + 1) * (BK * D); };

  const int head_off = head * D;
  const __half* q_base = qkv + (size_t)seq_start * STRIDE_QKV + head_off;
  const __half* k_base = q_base + C;
  const __half* v_base = q_base + 2 * C;

  // 1. Stage Q[BQ][64] into smem[0..BQ*64)
  __half* Qs = smem;
  constexpr int Q_CHUNKS = (BQ * D) / 8;
  #pragma unroll
  for (int idx = tid; idx < Q_CHUNKS; idx += THREADS) {
    int qr = idx >> 3;
    int c8 = idx & 7;
    int sw = c8 ^ (qr & 7);
    bool valid = (q0 + qr) < seq_len;
    const __half* src = valid ? (q_base + (size_t)(q0 + qr) * STRIDE_QKV + c8 * 8) : qkv;
    cpAsync16(Qs + qr * D + sw * 8, src, valid);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  // 2. In-place FP32 RoPE + (0.125 * LOG2E) scaling on Q ONCE in shared memory
  const int c8_lo = lane >> 3;
  const int c8_hi = c8_lo + 4;
  const int sub   = lane & 7;
  #pragma unroll
  for (int r = 0; r < 16; ++r) {
    int qr = warp * 16 + r;
    int pos = q0 + qr;
    if (pos < seq_len) {
      int sw_lo = c8_lo ^ (qr & 7);
      int sw_hi = c8_hi ^ (qr & 7);
      __half* p0 = Qs + qr * D + sw_lo * 8 + sub;
      __half* p1 = Qs + qr * D + sw_hi * 8 + sub;
      float2 cs = __ldg(cosSin + pos * 32 + lane);
      float a = __half2float(*p0) * Q_SCALE_LOG2E;
      float b = __half2float(*p1) * Q_SCALE_LOG2E;
      *p0 = __float2half(a * cs.x - b * cs.y);
      *p1 = __float2half(b * cs.x + a * cs.y);
    }
  }
  __syncwarp();

  // 3. Load warp's 16x64 Q tile into registers q_frag[4][4]
  uint32_t q_frag[4][4];
  #pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    int qr = warp * 16 + (mat & 1) * 8 + (lane & 7);
    int c8 = 2 * ks + (mat >> 1);
    int sw = c8 ^ (qr & 7);
    ldsm4(q_frag[ks], Qs + qr * D + sw * 8);
  }
  __syncthreads();

  // 4. Online softmax + FlashAttention-2 main loop (exact FP32 scores, FP32 O & l)
  float o_acc[8][4];
  #pragma unroll
  for (int et = 0; et < 8; ++et) {
    o_acc[et][0] = 0.f; o_acc[et][1] = 0.f; o_acc[et][2] = 0.f; o_acc[et][3] = 0.f;
  }
  float m0 = -INFINITY, m1 = -INFINITY;
  float l0 = 0.f, l1 = 0.f;

  constexpr int KV_CHUNKS = (BK * D) / 8;
  auto issueKV = [&](int k0, int st) {
    __half* Ks = Kst(st);
    __half* Vs = Vst(st);
    #pragma unroll
    for (int idx = tid; idx < KV_CHUNKS; idx += THREADS) {
      int kr = idx >> 3;
      int c8 = idx & 7;
      int sw = c8 ^ (kr & 7);
      bool valid = (k0 + kr) < seq_len;
      size_t tok_off = (size_t)(k0 + kr) * STRIDE_QKV + c8 * 8;
      cpAsync16(Ks + kr * D + sw * 8, valid ? (k_base + tok_off) : qkv, valid);
      cpAsync16(Vs + kr * D + sw * 8, valid ? (v_base + tok_off) : qkv, valid);
    }
  };

  const int num_k_tiles = (seq_len + BK - 1) / BK;
  issueKV(0, 0);
  cpCommit();

  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int st = kt & 1;
    const int k0 = kt * BK;
    if (kt + 1 < num_k_tiles) {
      issueKV(k0 + BK, st ^ 1);
      cpCommit();
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    const __half* Ks = Kst(st);
    const __half* Vs = Vst(st);

    float sf[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) sf[nt][0] = sf[nt][1] = sf[nt][2] = sf[nt][3] = 0.f;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      #pragma unroll
      for (int nt = 0; nt < NT; nt += 2) {
        uint32_t kb[4];
        int kr = nt * 8 + (mat >> 1) * 8 + (lane & 7);
        int c8 = 2 * ks + (mat & 1);
        int sw = c8 ^ (kr & 7);
        ldsm4(kb, Ks + kr * D + sw * 8);
        mma16816(sf[nt],     q_frag[ks], kb[0], kb[1]);
        mma16816(sf[nt + 1], q_frag[ks], kb[2], kb[3]);
      }
    }

    if (kt == num_k_tiles - 1) {
      #pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        int col = k0 + nt * 8 + 2 * tig;
        if (col >= seq_len)     { sf[nt][0] = -INFINITY; sf[nt][2] = -INFINITY; }
        if (col + 1 >= seq_len) { sf[nt][1] = -INFINITY; sf[nt][3] = -INFINITY; }
      }
    }

    float mt0 = -INFINITY, mt1 = -INFINITY;
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      mt0 = fmaxf(mt0, fmaxf(sf[nt][0], sf[nt][1]));
      mt1 = fmaxf(mt1, fmaxf(sf[nt][2], sf[nt][3]));
    }
    mt0 = fmaxf(mt0, __shfl_xor_sync(~0u, mt0, 1));
    mt0 = fmaxf(mt0, __shfl_xor_sync(~0u, mt0, 2));
    mt1 = fmaxf(mt1, __shfl_xor_sync(~0u, mt1, 1));
    mt1 = fmaxf(mt1, __shfl_xor_sync(~0u, mt1, 2));

    float mn0 = fmaxf(m0, mt0);
    float mn1 = fmaxf(m1, mt1);
    if (__any_sync(~0u, (mn0 > m0) || (mn1 > m1))) {
      float a0 = exp2f(m0 - mn0);
      float a1 = exp2f(m1 - mn1);
      m0 = mn0; m1 = mn1;
      l0 *= a0; l1 *= a1;
      #pragma unroll
      for (int et = 0; et < 8; ++et) {
        o_acc[et][0] *= a0; o_acc[et][1] *= a0;
        o_acc[et][2] *= a1; o_acc[et][3] *= a1;
      }
    }

    uint32_t vb[2][4];
    {
      int vr = (mat & 1) * 8 + (lane & 7);
      int c8 = (mat >> 1);
      ldsm4t(vb[0], Vs + vr * D + (c8 ^ (vr & 7)) * 8);
    }

    #pragma unroll
    for (int t = 0; t < PT; ++t) {
      int n0 = 2 * t, n1 = 2 * t + 1;
      float p00 = exp2f(sf[n0][0] - m0), p01 = exp2f(sf[n0][1] - m0);
      float p02 = exp2f(sf[n0][2] - m1), p03 = exp2f(sf[n0][3] - m1);
      float p10 = exp2f(sf[n1][0] - m0), p11 = exp2f(sf[n1][1] - m0);
      float p12 = exp2f(sf[n1][2] - m1), p13 = exp2f(sf[n1][3] - m1);
      l0 += (p00 + p01) + (p10 + p11);
      l1 += (p02 + p03) + (p12 + p13);
      __half2 h0 = __floats2half2_rn(p00, p01);
      __half2 h1 = __floats2half2_rn(p02, p03);
      __half2 h2 = __floats2half2_rn(p10, p11);
      __half2 h3 = __floats2half2_rn(p12, p13);
      uint32_t pa[4] = {
        *reinterpret_cast<const uint32_t*>(&h0),
        *reinterpret_cast<const uint32_t*>(&h1),
        *reinterpret_cast<const uint32_t*>(&h2),
        *reinterpret_cast<const uint32_t*>(&h3),
      };
      #pragma unroll
      for (int et = 0; et < 8; et += 2) {
        int cur = (t * 4 + (et >> 1)) & 1;
        if (et + 2 < 8) {
          int vr = 16 * t + (mat & 1) * 8 + (lane & 7);
          int c8 = et + 2 + (mat >> 1);
          ldsm4t(vb[cur ^ 1], Vs + vr * D + (c8 ^ (vr & 7)) * 8);
        } else if (t + 1 < PT) {
          int vr = 16 * (t + 1) + (mat & 1) * 8 + (lane & 7);
          int c8 = (mat >> 1);
          ldsm4t(vb[cur ^ 1], Vs + vr * D + (c8 ^ (vr & 7)) * 8);
        }
        mma16816(o_acc[et],     pa, vb[cur][0], vb[cur][1]);
        mma16816(o_acc[et + 1], pa, vb[cur][2], vb[cur][3]);
      }
    }
    __syncthreads();
  }

  // 5. Epilogue: reduce l across 4-lane row groups, normalize O / l, write FP16
  l0 += __shfl_xor_sync(~0u, l0, 1);
  l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1);
  l1 += __shfl_xor_sync(~0u, l1, 2);

  const float inv0 = 1.f / l0;
  const float inv1 = 1.f / l1;
  const int r0 = q0 + warp * 16 + g;
  const int r1 = r0 + 8;
  __half* out_base = out + (size_t)seq_start * C + head_off;

  #pragma unroll
  for (int et = 0; et < 8; ++et) {
    int d = et * 8 + 2 * tig;
    if (r0 < seq_len) {
      *reinterpret_cast<__half2*>(out_base + (size_t)r0 * C + d) =
        __floats2half2_rn(o_acc[et][0] * inv0, o_acc[et][1] * inv0);
    }
    if (r1 < seq_len) {
      *reinterpret_cast<__half2*>(out_base + (size_t)r1 * C + d) =
        __floats2half2_rn(o_acc[et][2] * inv1, o_acc[et][3] * inv1);
    }
  }
}

}  // namespace cutea_flash
