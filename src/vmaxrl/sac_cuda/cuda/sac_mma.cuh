// sac_mma.cuh -- tensor-core building blocks of the SAC update kernels (sm_80 and newer).
//
// The products are formed by mma.sync in one of three precisions, chosen per call (sac_gg.cu PREC):
//   0  TF32: each operand rounded to tf32 (cvt.rna), m16n8k8, float32 accumulation.  The precision class
//      of XLA's default float32 dot on these cards.
//   1  3xTF32: a = a_hi + a_lo, products hi*hi + hi*lo + lo*hi; close to float32 (XLA "highest").
//   2  BF16: each operand rounded to bfloat16 (cvt.rn, round to nearest even, as XLA's
//      astype(jnp.bfloat16)), m16n8k16, float32 accumulation.  The products of the bfloat16 compute mode
//      (vmaxrl.algos_ppo.lowp_dot_general).
// PREC 0 / 1 hold float32 operands in shared memory (TileSmem) and round them in registers; PREC 2 rounds
// each operand element once, on its way into shared memory, and holds bfloat16 there (TileBf16), read
// by ldmatrix straight into the m16n8k16 fragments.
//
// Operand layouts (row-major storage, leading dimension given):
//   A_T = false: A stored [M][lda] (row m, column k)      A_T = true: A stored [K][lda] (row k, column m)
//   B_T = false: B stored [K][ldb] (row k, column n)      B_T = true: B stored [N][ldb] (row n, column k)
#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace vmaxrl_sac {

// ---- TF32 ----------------------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t f2tf32(float x) {
  uint32_t r;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
  return r;
}

// 3xTF32 split of x into hi + lo with the special values of a float32 product kept: a finite x whose
// cvt.rna rounds up to an infinity (|x| near FLT_MAX) takes the truncated hi, which stays finite; an
// infinite or NaN x has lo = 0 (x - hi would be NaN), so hi * y carries the inf / NaN.
__device__ __forceinline__ uint32_t f2tf32_split_hi(float x) {
  uint32_t h = f2tf32(x);
  if (isinf(__uint_as_float(h)) && !isinf(x)) h = __float_as_uint(x) & 0xffffe000u;
  return h;
}
__device__ __forceinline__ uint32_t f2tf32_split_lo(float x, uint32_t hi) {
  return f2tf32(isfinite(x) ? x - __uint_as_float(hi) : 0.f);
}

// D = A * B + C, A 16x8 (4 tf32 registers), B 8x8 (2), C / D 16x8 float32 (4).  Fragment map
// (g = lane >> 2, t = lane & 3): a0 (g, t), a1 (g + 8, t), a2 (g, t + 4), a3 (g + 8, t + 4);
// b0 (k t, n g), b1 (k t + 4, n g); c0 / c1 (g, 2t / 2t + 1), c2 / c3 (g + 8, 2t / 2t + 1).
__device__ __forceinline__ void mma_tf32(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- BF16 ----------------------------------------------------------------------------------------------

// Two float32 values rounded to bfloat16 (round to nearest even; NaN stays NaN) and packed into one
// 32-bit register: lo in bits 0..15, hi in bits 16..31.
//
// PTX: `cvt.rn.bf16x2.f32 d, a, b` puts the conversion of a in the UPPER half of d and that of b in the
// LOWER half.  The mma fragments below want the even k (the smaller index) in the lower half, so lo is
// passed as the instruction's second source operand b, and hi as the first, a.
__device__ __forceinline__ uint32_t f2bf16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// x rounded to bfloat16 and widened back to float32 (the value XLA's astype(jnp.bfloat16) holds).
__device__ __forceinline__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// D = A * B + C, bfloat16 operands, float32 accumulation, A 16x16 (4 registers of 2 bf16), B 16x8 (2),
// C / D 16x8 float32 (4, the same map as mma_tf32).  Fragment map (g = lane >> 2, t = lane & 3; each
// register {hi half, lo half}, the lo half the smaller k):
//   a0 = {A(g, 2t+1),     A(g, 2t)}        a1 = {A(g+8, 2t+1),   A(g+8, 2t)}
//   a2 = {A(g, 2t+9),     A(g, 2t+8)}      a3 = {A(g+8, 2t+9),   A(g+8, 2t+8)}
//   b0 = {B(2t+1, g),     B(2t, g)}        b1 = {B(2t+9, g),     B(2t+8, g)}
// Unlike the tf32 map (k t and t + 4), one thread holds ADJACENT k values 2t and 2t + 1.
__device__ __forceinline__ void mma_bf16_m16n8k16(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---- copies and fragment reads -----------------------------------------------------------------------

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ldmatrix on 32-bit data: each 8x8 b16 matrix is 8 rows x 4 floats; lane l supplies the row address
// of matrix l/8, row l%8, and receives (row l/4, float l%4) of every matrix, which is exactly the
// tf32 m16n8k8 A fragment (natural A) or B fragment (B stored [n][k]).  The bf16 fragments are read from
// bfloat16 tiles by ldsm_x4_b16 / ldsm_x4_trans below.
__device__ __forceinline__ void ldsm_x4(uint32_t* r, const float* p) {
  uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}

// Shared-memory tile shapes of PREC 0 / 1 (floats).  Padding keeps the tf32 fragment reads conflict-free:
// natural A / transposed B rows are read along k with row stride BK+4 (4g+t distinct banks);
// transposed A / natural B rows are read along m/n with row stride BM+8 / BN+8 (8t+g distinct).
template <int BM, int BN, int BK, bool A_T, bool B_T>
struct TileSmem {
  static constexpr int A_ROWS = A_T ? BK : BM;
  static constexpr int A_COLS = A_T ? BM + 8 : BK + 4;
  static constexpr int B_ROWS = B_T ? BN : BK;
  static constexpr int B_COLS = B_T ? BK + 4 : BN + 8;
  static constexpr int A_FLOATS = A_ROWS * A_COLS;
  static constexpr int B_FLOATS = B_ROWS * B_COLS;
  static constexpr int STAGE_FLOATS = A_FLOATS + B_FLOATS;
};

template <int BM, int BN, int BK, bool A_T, bool B_T>
__device__ __forceinline__ float a_at(const float* sA, int m, int k) {
  using S = TileSmem<BM, BN, BK, A_T, B_T>;
  return A_T ? sA[k * S::A_COLS + m] : sA[m * S::A_COLS + k];
}
template <int BM, int BN, int BK, bool A_T, bool B_T>
__device__ __forceinline__ float b_at(const float* sB, int k, int n) {
  using S = TileSmem<BM, BN, BK, A_T, B_T>;
  return B_T ? sB[n * S::B_COLS + k] : sB[k * S::B_COLS + n];
}

// ---- BF16 shared tiles and ldmatrix ------------------------------------------------------------------

// x rounded to bfloat16, its 16 bits (the lower half of f2bf16x2(x, 0): the same instruction as the pairs).
__device__ __forceinline__ uint16_t f2bf16(float x) { return (uint16_t)(f2bf16x2(x, 0.f) & 0xffffu); }

// Shared-memory tile shapes of PREC 2 (bfloat16 elements, 2 bytes).  Each operand keeps its global
// orientation (natural A [m][k], transposed A [k][m], natural B [k][n], transposed B [n][k]); every row is
// padded by 8 elements, so a row is an odd multiple of 16 bytes (BM, BN, BK are multiples of 16): the 8 row
// addresses of one ldmatrix 8x8 matrix fall in 8 distinct 16-byte bank groups (no bank conflict), and every
// row address the fragment reads give is 16-byte aligned.  Stage sizes are multiples of 8 elements (16 bytes).
template <int BM, int BN, int BK, bool A_T, bool B_T>
struct TileBf16 {
  static constexpr int A_ROWS = A_T ? BK : BM;
  static constexpr int A_COLS = A_T ? BM + 8 : BK + 8;
  static constexpr int B_ROWS = B_T ? BN : BK;
  static constexpr int B_COLS = B_T ? BK + 8 : BN + 8;
  static constexpr int A_HALVES = A_ROWS * A_COLS;
  static constexpr int B_HALVES = B_ROWS * B_COLS;
  static constexpr int STAGE_HALVES = A_HALVES + B_HALVES;
  static_assert(BM % 16 == 0 && BN % 16 == 0 && BK % 16 == 0, "TileBf16: 16-element rows");
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// ldmatrix on b16 data (PTX ISA, warp-level matrix load): lanes 8i .. 8i + 7 give the 16-byte row addresses
// of matrix i (rows 0..7); lane l receives in register i the elements (row l / 4, columns 2 (l % 4) and
// 2 (l % 4) + 1) of matrix i, the smaller column in the lower half.  .trans: lane l receives (rows 2 (l % 4)
// and 2 (l % 4) + 1, column l / 4) of the stored matrix, the smaller row in the lower half.  x2: matrices 0
// and 1 only, the addresses of lanes 0..15.
__device__ __forceinline__ void ldsm_x4_b16(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(s));
}
__device__ __forceinline__ void ldsm_x2_b16(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}
__device__ __forceinline__ void ldsm_x2_trans(uint32_t* r, uint32_t s) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(s));
}

}  // namespace vmaxrl_sac
