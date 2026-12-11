// sac_gg.cu -- the grouped GEMM of the SAC update, with fused epilogues, behind the jax FFI.
//
// One launch runs up to MAXG GEMM problems ("groups") for every lane.  Each group has its own operand
// pointers, leading dimensions and M, N, K (no stacking copies); the operand layout is fixed per launch
// (layout 0 "nn": A [M,K], B [K,N]; 1 "nt": A [M,K], B given as [N,K]; 2 "tn": A given as [K,M], B [K,N]).
// Rows, columns and k outside M, N, K are zero-filled by cp.async with src-size 0.
//
// Epilogues: store (+bias); relu (+bias); mask (out = R > 0 ? v : 0, or with a per-row scale aux,
// R > 0 ? aux[r] * v : 0); qpart (relu(+bias) plus per-row partial dots with a vector w, one partial per
// column segment; epilogue 5 stores relu(z) > 0 ? w[c] : 0 instead of relu(z)); ahead (the actor head
// backward of SAC, see EPI_AHEAD).  Optional column sums of the B operand (the bias gradients of the
// weight-gradient GEMMs) by the m-tile-0 blocks.  sumg: all groups accumulate into ONE output.
//
// Precision (attribute prec, see sac_mma.cuh): 0 TF32, 1 3xTF32, 2 BF16.  Operands stay float32 in global
// memory in every mode, so the callers, the epilogues' inputs and outputs and the other kernels of the
// update are the same in every mode.  PREC 0 / 1 keep them float32 in shared memory and round in registers;
// PREC 2 rounds each operand element to bfloat16 once, on its way into a bfloat16 shared tile, and reads
// the m16n8k16 fragments from it with ldmatrix (mainloop_bf).  PREC 2 also rounds, as the bfloat16 compute
// mode does
// (vmaxrl.algos_ppo.lowp_dot_general): the mask epilogue's output (a hidden layer's input gradient, which
// that mode hands back in bfloat16) and both operands of the qpart dots (the q head is a bfloat16 layer).
//
// Determinism: every output element is written by one thread that sums in a fixed order; no atomics;
// cross-thread sums use fixed shuffle / shared-memory trees.  Lanes never read each other.  Lane strides:
// every buffer is batched by the jax vmap (vmap_method broadcast_all), lane stride = element_count / L.
#include <cstdint>
#include <string>
#include <type_traits>

#include "sac_mma.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace vmaxrl_sac_gg {

namespace vs = vmaxrl_sac;

constexpr int MAXG = 4, NX = 6, NF = 25;
// Tile configuration: one shared library per configuration, the values given as -D flags by
// gg_ops.CFGS (the single table); the defaults below are its configuration 0.
#ifndef VMAXRL_GG_BM
#define VMAXRL_GG_BM 64
#define VMAXRL_GG_BN 64
#define VMAXRL_GG_BK 16
#define VMAXRL_GG_WM 2
#define VMAXRL_GG_WN 2
#define VMAXRL_GG_KW 1
#define VMAXRL_GG_ST 4
#define VMAXRL_GG_MINB 1
#endif
#ifndef VMAXRL_GG_PIPE
#define VMAXRL_GG_PIPE 0
#endif
#ifndef VMAXRL_GG_ACC2
#define VMAXRL_GG_ACC2 0
#endif
#ifndef VMAXRL_GG_CS2
#define VMAXRL_GG_CS2 0
#endif
#ifndef VMAXRL_GG_JW
#define VMAXRL_GG_JW 0
#endif
#ifndef VMAXRL_GG_QSEG
#define VMAXRL_GG_QSEG 0
#endif
// Preferred shared-memory carveout in percent (-1: no preference); a resource setting, never a value.
#ifndef VMAXRL_GG_CARVE
#define VMAXRL_GG_CARVE -1
#endif
// The precisions compiled into this library, bit p = PREC p (a call with another precision is refused).
#ifndef VMAXRL_GG_PRECS
#define VMAXRL_GG_PRECS 7
#endif

// BM x BN output tile, BK slice per stage, WARPS_M x WARPS_N warps over the tile, KW groups of such warps
// splitting each BK slice (in-block split-K: group kw sums k in [kw*KS, kw*KS+KS) of every slice, the groups
// are added in kw order at the end), STAGES-deep cp.async ring.
constexpr int BM = VMAXRL_GG_BM, BN = VMAXRL_GG_BN, BK = VMAXRL_GG_BK, WARPS_M = VMAXRL_GG_WM,
              WARPS_N = VMAXRL_GG_WN, KW = VMAXRL_GG_KW, STAGES = VMAXRL_GG_ST, MINB = VMAXRL_GG_MINB;
constexpr int WPK = WARPS_M * WARPS_N, NTHR = 32 * WPK * KW, KS = BK / KW;
constexpr int WTM = BM / WARPS_M, WTN = BN / WARPS_N, MT = WTM / 16, NT8 = WTN / 8;
constexpr int PRECS = VMAXRL_GG_PRECS;
static_assert(WTM % 16 == 0 && WTN % 8 == 0 && KS % 8 == 0 && BK % KW == 0, "tile config");
static_assert(NTHR >= BM && NTHR >= BN, "epilogue thread map");
static_assert(PRECS > 0 && PRECS < 8, "precision mask");
// PIPE bits.
//   1 (PLOOP): mainloop_p, the TF32 fragments of k-step s+1 read while the MMAs of step s issue, across
//     the k-slice barrier.  Not with PREC 2 (mainloop_bf is its one main loop; STAGES unused there).
//   2 (PERM_B, natural B) / 4 (PERM_A, transposed A): inside the warp tile the thread <-> column / row map
//     is permuted (the epilogue's column runs / row_off) so that one thread's columns (rows) are adjacent
//     and the TF32 fragment reads are 64 / 128-bit loads.  Only which thread computes which output element
//     changes; every element's k sum is the same.  Not with PREC 2 (ldmatrix gives the plain map).
//   8 (SQ): the store / relu / mask epilogue without the natural-B permutation: threads t and t ^ 1 of a
//     quad swap half of each n8 tile's sums (one shuffle per pair of values), so each holds 4 adjacent
//     columns of one row and stores them as float4.  Only values move.
constexpr int PIPE = VMAXRL_GG_PIPE;
constexpr bool PLOOP = (PIPE & 1) != 0, PERM_B = (PIPE & 2) != 0, PERM_A = (PIPE & 4) != 0;
static_assert(PIPE >= 0 && PIPE < 16, "PIPE bits");
// PREC 2 reads whole m16n8k16 fragments with ldmatrix: k steps of 16, the plain thread map.
static_assert((PRECS & 4) == 0 || (KS % 16 == 0 && !PERM_A && !PERM_B && !PLOOP),
              "PREC 2 tile config: KS % 16 == 0, no PIPE bits 1, 2, 4");
// ACC2 = 1: two accumulators per thread, the even k steps of each slice into one, the odd ones into the
// other, added once at the end (acc = even + odd): with BK 16 the sums of KW 2 without its second warp group.
constexpr bool ACC2 = VMAXRL_GG_ACC2 != 0;
static_assert(VMAXRL_GG_ACC2 == 0 || VMAXRL_GG_ACC2 == 1, "ACC2");
static_assert(!ACC2 || (KW == 1 && (BK / 8) % 2 == 0), "ACC2: KW 1, even k8 steps");
// CS2 = 1: the column sums' in-slice adds go through TwoSum too, their errors into the compensation term,
// so the column sum is compensated end to end.
constexpr bool CS2 = VMAXRL_GG_CS2 != 0;
static_assert(VMAXRL_GG_CS2 == 0 || VMAXRL_GG_CS2 == 1, "CS2");
// JW: n8 tiles per run of the permuted natural-B map (0 = min(NT8, 4)), so the fragment reads are JW
// floats wide (2: 64-bit, 4: 128-bit).
constexpr int JW = VMAXRL_GG_JW > 0 ? VMAXRL_GG_JW : (NT8 < 4 ? NT8 : 4), IW = MT < 2 ? MT : 2;
static_assert(NT8 % JW == 0 && MT % IW == 0 && (JW == 1 || JW == 2 || JW == 4), "permuted fragment map");
// QSEG = 1: the qpart partials per 64 columns whatever BN.  Each thread keeps one partial dot per 16-column
// segment of its warp tile, the block merges each run of 4 segments in column order and writes BN / 64
// partials per row, so the partials are those of a BN 64, WARPS_N 4 tile and their count is N / 64.
constexpr bool QSEG = VMAXRL_GG_QSEG != 0;
constexpr int QSW = 16, QPW = QSEG ? 4 * QSW : BN, NSEG = QSEG ? WTN / QSW : 1;
static_assert(VMAXRL_GG_QSEG == 0 || VMAXRL_GG_QSEG == 1, "QSEG");
static_assert(!QSEG || (WTN % QSW == 0 && BN % QPW == 0 && (!PERM_B || JW == 2)), "QSEG tile");

// Row in the warp tile of acc[i][.][2h..] (and of the A fragment rows g (h 0), g + 8 (h 1) of m16 tile i).
template <bool A_T>
__device__ __forceinline__ int row_off(int i, int h, int g) {
  if (PERM_A && A_T) return (i / IW) * 16 * IW + g * 2 * IW + h * IW + i % IW;
  return i * 16 + g + 8 * h;
}
// Column in the warp tile of fragment column g of n8 tile j (the B fragment's column, and the mma output
// column n of tile j is at col_off(j, n)).
template <bool B_T>
__device__ __forceinline__ int col_off(int j, int g) {
  if (PERM_B && !B_T) return (j / JW) * 8 * JW + g * JW + j % JW;
  return j * 8 + g;
}
template <int W>
__device__ __forceinline__ void lds(float* v, const float* p) {
  if constexpr (W == 4) {
    const float4 q = *reinterpret_cast<const float4*>(p);
    v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
  } else if constexpr (W == 2) {
    const float2 q = *reinterpret_cast<const float2*>(p);
    v[0] = q.x; v[1] = q.y;
  } else {
    v[0] = p[0];
  }
}

enum { EPI_STORE = 0, EPI_RELU = 1, EPI_MASK = 2, EPI_QPART = 3, EPI_AHEAD = 4 };

struct GDesc {
  const float *A, *B, *bias, *mask, *aux;
  float *C, *cs;
  long long sA, sB, sbias, smask, saux, sC, scs;
  int lda, ldb, ldm, ldc, M, N, K, mtiles, ntiles, v2;  // v2: C / mask / bias pairs 8-byte aligned
  int v4;  // bit 0: A, bit 1: B loadable with 16-byte copies
  // A split by its source columns (k on "nn", m on "tn"): columns below asp come from A, columns c >= asp
  // from A2 at column c - asp (leading dimension lda2), so A is [A | A2] without the concatenated copy;
  // null: A whole
  const float* A2;
  long long sA2;
  int lda2, asp;
};

// Dead buffers to drop from L2 (discard.global.L2, whole 128-byte lines; no value changes), ahead kernels
// only.  kl / kn0: the kill operands (every reader precedes the call), discarded by all threads of the grid
// at kernel start, or after the main loop with kmode bit 2; kmode bit 1: each block discards the whole lines
// of its own A rows after its main loop (one column tile, lda == K: no other block reads them; the caller
// passes A dead).
constexpr int MAXKILL = 8;
struct Kill {
  int nkill, kmode;
  uintptr_t kl[MAXKILL];        // first whole 128-byte line of each kill operand
  long long kn0[MAXKILL + 1];   // prefix over their whole-line counts
};

struct Params {
  GDesc g[MAXG];
  const float* x[NX];
  long long sx[NX];
  int G, L, sumg, bsz;
  int qm;       // EPI_QPART: store (z > 0 ? aux[c] : 0) instead of relu(z) (epilogue 5 at the FFI)
  float lsmax;  // EPI_AHEAD: the upper end of the actor's log_std clip (log_std_max)
  Kill k;
};

__device__ __forceinline__ void discard_line(uintptr_t a) {
  asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
}
// The kill operands' lines spread over every thread of the grid.
__device__ __forceinline__ void discard_list(const Kill& k) {
  const long long nl = k.kn0[k.nkill];
  const long long t0 =
      (((long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * NTHR + threadIdx.x;
  const long long st = (long long)gridDim.x * gridDim.y * gridDim.z * NTHR;
  int j = 0;
  for (long long i = t0; i < nl; i += st) {
    while (i >= k.kn0[j + 1]) ++j;
    discard_line(k.kl[j] + 128u * (uintptr_t)(i - k.kn0[j]));
  }
}

__device__ __forceinline__ void cpz4(float* s, const float* g, bool ok) {
  uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sa), "l"(g), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cpz16(float* s, const float* g, bool ok) {
  uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(ok ? 16 : 0));
}

// PREC 0: cvt.rna (NaN and infinities kept as they are); PREC 1: the hi part of the 3xTF32 split.
template <int PREC>
__device__ __forceinline__ uint32_t tf32_hi(float v) {
  if constexpr (PREC == 0) return vs::f2tf32(v);
  else return vs::f2tf32_split_hi(v);
}

// The per-thread copy plan of a slice load, computed once per main loop: for each copy `it` of the A (B)
// slice the shared offset, the global pointer of the current slice, the k offset inside the slice and
// whether its row (m < M, n < N) is in range.  A slice load then costs a compare, a select and a cp.async
// per copy, and the pointers step by one slice.
// SPL (GDesc::A2; 4-byte copies of A): all copies of one thread share its slice column (NTHR % CA == 0), k on
// "nn", m on "tn".  "nn" moves the thread's pointers to A2 once, at the first slice whose k0 + k >= asp; "tn"
// points the thread at A (m < asp) or A2 and takes that source's step.
template <bool A_T, bool B_T, bool VA4, bool VB4, bool SPL = false>
struct Loader {
  using S = vs::TileSmem<BM, BN, BK, A_T, B_T>;
  static_assert(!SPL || !VA4, "split A: 4-byte copies");
  static constexpr int WA = VA4 ? 4 : 1, WB = VB4 ? 4 : 1;
  static constexpr int CA = (A_T ? BM : BK) / WA, VA = S::A_ROWS * CA, NA = (VA + NTHR - 1) / NTHR;
  static constexpr int CB = (B_T ? BK : BN) / WB, VB = S::B_ROWS * CB, NB = (VB + NTHR - 1) / NTHR;
  static_assert(!SPL || NTHR % CA == 0, "split A: one slice column per thread");
  const float *pa[NA], *pb[NB], *A0, *B0;
  const float* a2;  // SPL nn: A2 until the move, then null
  int sa[NA], sb[NB], ka[NA], kb[NB];
  bool ra[NA], rb[NB];
  long long da, db;
  int tid, kd, mr, lda2;
  __device__ __forceinline__ Loader(const GDesc& d, const float* A, const float* B, int m0, int n0,
                                    int tid_, const float* A2 = nullptr)
      : A0(A), B0(B), tid(tid_) {
    const int M = d.M, N = d.N, lda = d.lda, ldb = d.ldb;
    da = A_T ? (long long)BK * lda : BK;
    db = B_T ? BK : (long long)BK * ldb;
    const bool hi = SPL && A_T && m0 + tid % CA >= d.asp;  // tn: this thread's m reads A2
    if constexpr (SPL && !A_T) { kd = d.K - d.asp; mr = m0 + tid / CA; lda2 = d.lda2; a2 = A2; }
    if constexpr (SPL && A_T) { if (hi) da = (long long)BK * d.lda2; }
#pragma unroll
    for (int it = 0; it < NA; ++it) {
      const int v = tid + it * NTHR, r = v / CA, c = (v % CA) * WA;
      const int m = A_T ? m0 + c : m0 + r;
      ka[it] = A_T ? r : c;
      ra[it] = m < M;
      pa[it] = A_T ? A + (size_t)r * lda + m : A + (size_t)m * lda + c;
      if constexpr (SPL && A_T) { if (hi) pa[it] = A2 + (size_t)r * d.lda2 + (m - d.asp); }
      sa[it] = r * S::A_COLS + c;
    }
#pragma unroll
    for (int it = 0; it < NB; ++it) {
      const int v = tid + it * NTHR, r = v / CB, c = (v % CB) * WB;
      const int n = B_T ? n0 + r : n0 + c;
      kb[it] = B_T ? c : r;
      rb[it] = n < N;
      pb[it] = B_T ? B + (size_t)n * ldb + c : B + (size_t)r * ldb + n;
      sb[it] = r * S::B_COLS + c;
    }
  }
  // The next slice (slices in order 0, 1, ...) into stage st; krem = K - k0 of that slice.
  __device__ __forceinline__ void load(float* st, int krem) {
    if constexpr (SPL && !A_T) {
      if (a2 && ka[0] >= krem - kd) {  // k0 + k >= asp: from this slice on, A2 at k0 + k - asp
#pragma unroll
        for (int it = 0; it < NA; ++it)
          pa[it] = a2 + (long long)(mr + it * (NTHR / CA)) * lda2 + (ka[0] - krem + kd);
        a2 = nullptr;
      }
    }
#pragma unroll
    for (int it = 0; it < NA; ++it) {
      if (VA % NTHR != 0 && tid + it * NTHR >= VA) break;
      const bool ok = ra[it] && ka[it] < krem;
      const float* src = ok ? pa[it] : A0;
      if (VA4) cpz16(st + sa[it], src, ok); else cpz4(st + sa[it], src, ok);
      pa[it] += da;
    }
#pragma unroll
    for (int it = 0; it < NB; ++it) {
      if (VB % NTHR != 0 && tid + it * NTHR >= VB) break;
      const bool ok = rb[it] && kb[it] < krem;
      float* sB = st + S::A_FLOATS;
      const float* src = ok ? pb[it] : B0;
      if (VB4) cpz16(sB + sb[it], src, ok); else cpz4(sB + sb[it], src, ok);
      pb[it] += db;
    }
  }
};

// The PREC 2 copy plan of one operand's slice (ROWS x COLS tile, W-element copies; KCOL: the tile's column
// index is k, else its row index is).  NTHR % (COLS / W) == 0, so each thread keeps one column c0 and copies
// rows r0, r0 + RPI, ...; global rows are ld apart for either orientation, so a copy's address, range check
// and shared offset are affine in the copy index and nothing per copy is kept in registers.  A slice is
// read into registers (fetch, out-of-range elements 0) and later rounded into the bfloat16 tile, rows HC
// apart (store).
template <int ROWS, int COLS, bool KCOL, int W, int HC>
struct BfOp {
  static constexpr int CA = COLS / W, RPI = NTHR / CA, N = (ROWS + RPI - 1) / RPI;
  static_assert(COLS % W == 0 && NTHR % CA == 0, "PREC 2 loader: NTHR % (COLS / W) == 0");
  const float* p;  // this thread's copy 0 of the current slice
  long long ld;
  int r0, c0, lim;  // KCOL: rows r < lim are in range (m, n < M, N); else lim = 1 when column c0 is
  __device__ __forceinline__ void place(int tid) { r0 = tid / CA; c0 = (tid % CA) * W; }
  __device__ __forceinline__ void init(const float* X, long long ld_, int mn0, int MN) {
    ld = ld_;
    if constexpr (KCOL) { p = X + (size_t)(mn0 + r0) * ld + c0; lim = MN - mn0; }
    else { p = X + (size_t)r0 * ld + mn0 + c0; lim = mn0 + c0 < MN; }
  }
  __device__ __forceinline__ bool live(int it) const { return ROWS % RPI == 0 || r0 + it * RPI < ROWS; }
  __device__ __forceinline__ bool ok(int it, int krem) const {
    const int r = r0 + it * RPI;
    if constexpr (KCOL) return r < lim && c0 < krem;
    else return lim && r < krem;
  }
  __device__ __forceinline__ const float* at(int it) const { return p + (long long)it * RPI * ld; }
  __device__ __forceinline__ void step() { p += KCOL ? (long long)BK : (long long)BK * ld; }
  // register-staged: the slice's copies into v (out-of-range elements 0)
  __device__ __forceinline__ void fetch(float (*v)[W], int krem) {
#pragma unroll
    for (int it = 0; it < N; ++it) {
      if (!live(it)) break;
      const bool o = ok(it, krem);
      if constexpr (W == 4) {
        float4 q = make_float4(0.f, 0.f, 0.f, 0.f);
        if (o) q = *reinterpret_cast<const float4*>(at(it));
        v[it][0] = q.x; v[it][1] = q.y; v[it][2] = q.z; v[it][3] = q.w;
      } else {
        v[it][0] = o ? *at(it) : 0.f;
      }
    }
    step();
  }
  // W elements rounded to bfloat16 at h: 4 as one 8-byte store, 1 as a 2-byte store
  static __device__ __forceinline__ void sts(uint16_t* h, const float* v) {
    if constexpr (W == 4) *reinterpret_cast<uint2*>(h) = make_uint2(vs::f2bf16x2(v[0], v[1]), vs::f2bf16x2(v[2], v[3]));
    else *h = vs::f2bf16(v[0]);
  }
  // register-staged: v rounded into the bfloat16 tile h; aux: the float32 values too, rows HC apart
  __device__ __forceinline__ void store(uint16_t* h, const float (*v)[W], float* aux) const {
    uint16_t* h0 = h + r0 * HC + c0;
#pragma unroll
    for (int it = 0; it < N; ++it) {
      if (!live(it)) break;
      sts(h0 + it * RPI * HC, v[it]);
      if (aux) {
        float* a = aux + (r0 + it * RPI) * HC + c0;
        if constexpr (W == 4) *reinterpret_cast<float4*>(a) = make_float4(v[it][0], v[it][1], v[it][2], v[it][3]);
        else *a = v[it][0];
      }
    }
  }
};

// Both operands' PREC 2 copy plans.  SPL (GDesc::A2, 4-byte copies of A): "tn" (A_T, split along m) points
// the thread's column at A (m < asp) or A2 with that source's leading dimension; "nn" (split along k)
// re-points the thread's column at each slice (prepare): A at k < asp, else A2 at k - asp.
template <bool A_T, bool B_T, bool VA4, bool VB4, bool SPL = false>
struct BfLoader {
  using H = vs::TileBf16<BM, BN, BK, A_T, B_T>;
  static_assert(!SPL || !VA4, "split A: 4-byte copies");
  static constexpr int WA = VA4 ? 4 : 1, WB = VB4 ? 4 : 1;
  using OA = BfOp<H::A_ROWS, A_T ? BM : BK, !A_T, WA, H::A_COLS>;
  using OB = BfOp<H::B_ROWS, B_T ? BK : BN, B_T, WB, H::B_COLS>;
  OA a;
  OB b;
  const float *As, *A2s;
  int lda, lda2, asp, K, mrow;
  __device__ __forceinline__ BfLoader(const GDesc& d, const float* A, const float* B, int m0, int n0,
                                      const float* A2 = nullptr) {
    const int tid = threadIdx.x;
    a.place(tid);
    b.place(tid);
    if constexpr (SPL && A_T) {
      const int m = m0 + a.c0;
      const bool hi = m >= d.asp;
      a.ld = hi ? d.lda2 : d.lda;
      a.p = hi ? A2 + (size_t)a.r0 * d.lda2 + (m - d.asp) : A + (size_t)a.r0 * d.lda + m;
      a.lim = m < d.M;
    } else if constexpr (SPL) {
      As = A; A2s = A2; lda = d.lda; lda2 = d.lda2; asp = d.asp; K = d.K; mrow = m0 + a.r0;
      a.lim = d.M - m0;
    } else {
      a.init(A, d.lda, m0, d.M);
    }
    b.init(B, d.ldb, n0, d.N);
  }
  __device__ __forceinline__ void prepare(int krem) {
    if constexpr (SPL && !A_T) {
      const int k = K - krem + a.c0;
      const bool lo = k < asp;
      a.ld = lo ? lda : lda2;
      a.p = lo ? As + (size_t)mrow * lda + k : A2s + (size_t)mrow * lda2 + (k - asp);
    }
  }
  __device__ __forceinline__ void fetch(float (*va)[WA], float (*vb)[WB], int krem) {
    prepare(krem);
    a.fetch(va, krem);
    b.fetch(vb, krem);
  }
  // aux: the float32 natural-B slice of the column sums ([BK][BN + 8]: the bfloat16 tile's natural-B rows)
  __device__ __forceinline__ void store(uint16_t* h, const float (*va)[WA], const float (*vb)[WB], float* aux) const {
    a.store(h, va, nullptr);
    b.store(h + H::A_HALVES, vb, B_T ? nullptr : aux);
  }
};

// Compensated dot (Ogita, Rump, Oishi "Dot2"): a running sum s with its error term c; each product enters
// as p + q (p = x*y rounded, q = fma(x, y, -p) exact), p through TwoSum into s, the TwoSum error and q into c.
// Explicit _rn intrinsics so nvcc neither contracts nor reorders.  The value is s + c, or s once s is not
// finite (c may then be NaN from inf - inf).
__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e) {
  s = __fadd_rn(a, b);
  const float bb = __fsub_rn(s, a);
  e = __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb));
}
__device__ __forceinline__ void dot2_add(float& s, float& c, float x, float y) {
  const float p = __fmul_rn(x, y), q = __fmaf_rn(x, y, -p);
  float t, e;
  two_sum(s, p, t, e);
  s = t;
  c = __fadd_rn(c, __fadd_rn(e, q));
}
__device__ __forceinline__ void dot2_merge(float& s, float& c, float s2, float c2) {
  float t, e;
  two_sum(s, s2, t, e);
  s = t;
  c = __fadd_rn(__fadd_rn(c, c2), e);
}

// Column sum of one BK slice of B (natural layout, column `col`, row stride `str`): eight interleaved
// partials (k mod 8) added as a pairwise tree, then a compensated (Neumaier) add of the slice total into
// (s, c); the column sum is s + c, or s once s is not finite.  Fixed order, so deterministic.  CS2: the same
// adds as TwoSum (s keeps its bits), every error into c.
__device__ __forceinline__ void cs_slice(const float* col, int str, float& s, float& c) {
  static_assert(BK % 8 == 0, "cs_slice");
  float q[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) q[j] = col[j * str];
  if constexpr (CS2) {
    float e = 0.f, r, t;
#pragma unroll
    for (int kk = 8; kk < BK; ++kk) {
      two_sum(q[kk & 7], col[kk * str], t, r);
      q[kk & 7] = t;
      e = __fadd_rn(e, r);
    }
#pragma unroll
    for (int w = 1; w < 8; w *= 2)
#pragma unroll
      for (int j = 0; j < 8; j += 2 * w) {
        two_sum(q[j], q[j + w], t, r);
        q[j] = t;
        e = __fadd_rn(e, r);
      }
    two_sum(s, q[0], t, r);
    s = t;
    c = __fadd_rn(c, __fadd_rn(e, r));
  } else {
#pragma unroll
    for (int kk = 8; kk < BK; ++kk) q[kk & 7] += col[kk * str];
    const float x = ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
    const float t = s + x;
    c += fabsf(s) >= fabsf(x) ? (s - t) + x : (x - t) + s;
    s = t;
  }
}

// The TF32 main loop of one group (PREC 0 / 1): the BK slices of A and B through the STAGES-deep cp.async
// ring, the MMAs of each slice into acc, and the optional column sum of natural B (cs_slice per slice, slices
// ascending).  The tf32 fragments: ldmatrix on natural A / transposed B, the permuted vector reads of
// PERM_A / PERM_B.  PREC 2 has its own main loop (mainloop_bf).
template <bool A_T, bool B_T, int PREC, bool VA, bool VB, bool SPL = false>
__device__ __forceinline__ void mainloop(float (*acc)[NT8][4], float* smem, const GDesc& d,
                                         const float* A, const float* B, int m0, int n0, bool cs,
                                         float& csacc, float& csc, const float* A2 = nullptr) {
  static_assert(PREC == 0 || PREC == 1, "mainloop: tf32 fragments");
  using S = vs::TileSmem<BM, BN, BK, A_T, B_T>;
  constexpr bool LA = !A_T, LB = B_T && (NT8 % 2 == 0);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kw = warp / WPK, wm = (warp % WPK) / WARPS_N, wn = warp % WARPS_N;
  const int g = lane >> 2, t = lane & 3, lq = lane >> 3, lr = lane & 7;
  const int K = d.K, KT = (K + BK - 1) / BK;
  Loader<A_T, B_T, VA, VB, SPL> ld(d, A, B, m0, n0, tid, A2);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) ld.load(smem + s * S::STAGE_FLOATS, K - s * BK);
    vs::cp_async_commit();
  }
  int ws = STAGES - 1, rs = 0;  // the stage written next, the stage read this slice
  float acc2[ACC2 ? MT : 1][ACC2 ? NT8 : 1][4];
  if (ACC2) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc2[ACC2 ? i : 0][ACC2 ? j : 0][q] = 0.f;
  }
  for (int kt = 0; kt < KT; ++kt) {
    vs::cp_async_wait<STAGES - 2>();
    __syncthreads();
    {
      const int nk = kt + STAGES - 1;
      if (nk < KT) ld.load(smem + ws * S::STAGE_FLOATS, K - nk * BK);
      vs::cp_async_commit();
      ws = ws + 1 == STAGES ? 0 : ws + 1;
    }
    const float* sA = smem + rs * S::STAGE_FLOATS;
    rs = rs + 1 == STAGES ? 0 : rs + 1;
    const float* sB = sA + S::A_FLOATS;
    if (!B_T && cs && tid < BN) cs_slice(sB + tid, S::B_COLS, csacc, csc);
    {
#pragma unroll
      for (int k8 = 0; k8 < KS / 8; ++k8) {
        const int kk = kw * KS + k8 * 8;
        uint32_t ah[MT][4], bh[NT8][2];
        uint32_t al[PREC ? MT : 1][4], bl[PREC ? NT8 : 1][2];
        if constexpr (A_T && PERM_A) {
          // rows of the warp tile permuted (row_off): IW m16 tiles of one thread's rows in one vector load
#pragma unroll
          for (int b = 0; b < MT / IW; ++b)
#pragma unroll
            for (int hk = 0; hk < 2; ++hk) {
              float v[2 * IW];
              lds<2 * IW>(v, sA + (kk + t + 4 * hk) * S::A_COLS + wm * WTM + b * 16 * IW + g * 2 * IW);
#pragma unroll
              for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int ii = 0; ii < IW; ++ii) ah[b * IW + ii][2 * hk + h] = __float_as_uint(v[h * IW + ii]);
            }
#pragma unroll
          for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              float v = __uint_as_float(ah[i][q]);
              ah[i][q] = tf32_hi<PREC>(v);
              if (PREC) al[i][q] = vs::f2tf32_split_lo(v, ah[i][q]);
            }
        } else {
#pragma unroll
          for (int i = 0; i < MT; ++i) {
            int mr = wm * WTM + i * 16;
            if (LA) {
              vs::ldsm_x4(ah[i], sA + (mr + lr + (lq & 1) * 8) * S::A_COLS + kk + (lq >> 1) * 4);
            } else {
              float v[4] = {vs::a_at<BM, BN, BK, A_T, B_T>(sA, mr + g, kk + t),
                            vs::a_at<BM, BN, BK, A_T, B_T>(sA, mr + g + 8, kk + t),
                            vs::a_at<BM, BN, BK, A_T, B_T>(sA, mr + g, kk + t + 4),
                            vs::a_at<BM, BN, BK, A_T, B_T>(sA, mr + g + 8, kk + t + 4)};
#pragma unroll
              for (int q = 0; q < 4; ++q) ah[i][q] = __float_as_uint(v[q]);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              float v = __uint_as_float(ah[i][q]);
              ah[i][q] = tf32_hi<PREC>(v);
              if (PREC) al[i][q] = vs::f2tf32_split_lo(v, ah[i][q]);
            }
          }
        }
        if constexpr (!B_T && PERM_B) {
          // columns of the warp tile permuted in runs of JW n8 tiles (col_off): one vector load per run
#pragma unroll
          for (int b = 0; b < NT8 / JW; ++b)
#pragma unroll
            for (int hk = 0; hk < 2; ++hk) {
              float v[JW];
              lds<JW>(v, sB + (kk + t + 4 * hk) * S::B_COLS + wn * WTN + b * 8 * JW + g * JW);
#pragma unroll
              for (int jj = 0; jj < JW; ++jj) bh[b * JW + jj][hk] = __float_as_uint(v[jj]);
            }
        } else {
#pragma unroll
          for (int j = 0; j < NT8; ++j) {
            int nc = wn * WTN + j * 8;
            if (LB) {
              if (j % 2 == 0) {
                uint32_t r[4];
                vs::ldsm_x4(r, sB + (nc + lr + (lq >> 1) * 8) * S::B_COLS + kk + (lq & 1) * 4);
                bh[j][0] = r[0]; bh[j][1] = r[1]; bh[j + 1][0] = r[2]; bh[j + 1][1] = r[3];
              }
            } else {
              bh[j][0] = __float_as_uint(vs::b_at<BM, BN, BK, A_T, B_T>(sB, kk + t, nc + g));
              bh[j][1] = __float_as_uint(vs::b_at<BM, BN, BK, A_T, B_T>(sB, kk + t + 4, nc + g));
            }
          }
        }
#pragma unroll
        for (int j = 0; j < NT8; ++j)
#pragma unroll
          for (int q = 0; q < 2; ++q) {
            float v = __uint_as_float(bh[j][q]);
            bh[j][q] = tf32_hi<PREC>(v);
            if (PREC) bl[j][q] = vs::f2tf32_split_lo(v, bh[j][q]);
          }
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
          for (int j = 0; j < NT8; ++j) {
            float* c = ACC2 && (k8 & 1) ? acc2[ACC2 ? i : 0][ACC2 ? j : 0] : acc[i][j];
            if (PREC) {
              vs::mma_tf32(c, al[i], bh[j]);
              vs::mma_tf32(c, ah[i], bl[j]);
            }
            vs::mma_tf32(c, ah[i], bh[j]);
          }
      }
    }
  }
  if (ACC2) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] += acc2[ACC2 ? i : 0][ACC2 ? j : 0][q];
  }
  vs::cp_async_wait<0>();
  __syncthreads();
}

// One k8 step's tf32 fragments (with PREC 1 the low parts too).
template <int PREC>
struct Frag {
  uint32_t ah[MT][4], bh[NT8][2];
  uint32_t al[PREC ? MT : 1][4], bl[PREC ? NT8 : 1][2];
};

template <bool A_T, bool B_T, int PREC>
__device__ __forceinline__ void load_frag(Frag<PREC>& f, const float* sA, const float* sB, int kk, int wm,
                                          int wn, int lane) {
  using S = vs::TileSmem<BM, BN, BK, A_T, B_T>;
  constexpr bool LB = B_T && (NT8 % 2 == 0);
  const int g = lane >> 2, t = lane & 3, lq = lane >> 3, lr = lane & 7;
  if constexpr (!A_T) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
      vs::ldsm_x4(f.ah[i], sA + (wm * WTM + i * 16 + lr + (lq & 1) * 8) * S::A_COLS + kk + (lq >> 1) * 4);
  } else if constexpr (!PERM_A) {
#pragma unroll
    for (int i = 0; i < MT; ++i) {
      const int mr = wm * WTM + i * 16;
      f.ah[i][0] = __float_as_uint(sA[(kk + t) * S::A_COLS + mr + g]);
      f.ah[i][1] = __float_as_uint(sA[(kk + t) * S::A_COLS + mr + g + 8]);
      f.ah[i][2] = __float_as_uint(sA[(kk + t + 4) * S::A_COLS + mr + g]);
      f.ah[i][3] = __float_as_uint(sA[(kk + t + 4) * S::A_COLS + mr + g + 8]);
    }
  } else {
#pragma unroll
    for (int b = 0; b < MT / IW; ++b)
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        float v[2 * IW];
        lds<2 * IW>(v, sA + (kk + t + 4 * hk) * S::A_COLS + wm * WTM + b * 16 * IW + g * 2 * IW);
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int ii = 0; ii < IW; ++ii) f.ah[b * IW + ii][2 * hk + h] = __float_as_uint(v[h * IW + ii]);
      }
  }
  if constexpr (LB) {
#pragma unroll
    for (int j = 0; j < NT8; j += 2) {
      uint32_t r[4];
      vs::ldsm_x4(r, sB + (wn * WTN + j * 8 + lr + (lq >> 1) * 8) * S::B_COLS + kk + (lq & 1) * 4);
      f.bh[j][0] = r[0]; f.bh[j][1] = r[1]; f.bh[j + 1][0] = r[2]; f.bh[j + 1][1] = r[3];
    }
  } else if constexpr (B_T) {
#pragma unroll
    for (int j = 0; j < NT8; ++j) {
      f.bh[j][0] = __float_as_uint(sB[(wn * WTN + j * 8 + g) * S::B_COLS + kk + t]);
      f.bh[j][1] = __float_as_uint(sB[(wn * WTN + j * 8 + g) * S::B_COLS + kk + t + 4]);
    }
  } else if constexpr (!PERM_B) {
#pragma unroll
    for (int j = 0; j < NT8; ++j) {
      f.bh[j][0] = __float_as_uint(sB[(kk + t) * S::B_COLS + wn * WTN + j * 8 + g]);
      f.bh[j][1] = __float_as_uint(sB[(kk + t + 4) * S::B_COLS + wn * WTN + j * 8 + g]);
    }
  } else {
#pragma unroll
    for (int b = 0; b < NT8 / JW; ++b)
#pragma unroll
      for (int hk = 0; hk < 2; ++hk) {
        float v[JW];
        lds<JW>(v, sB + (kk + t + 4 * hk) * S::B_COLS + wn * WTN + b * 8 * JW + g * JW);
#pragma unroll
        for (int jj = 0; jj < JW; ++jj) f.bh[b * JW + jj][hk] = __float_as_uint(v[jj]);
      }
  }
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float v = __uint_as_float(f.ah[i][q]);
      f.ah[i][q] = tf32_hi<PREC>(v);
      if (PREC) f.al[i][q] = vs::f2tf32_split_lo(v, f.ah[i][q]);
    }
#pragma unroll
  for (int j = 0; j < NT8; ++j)
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      float v = __uint_as_float(f.bh[j][q]);
      f.bh[j][q] = tf32_hi<PREC>(v);
      if (PREC) f.bl[j][q] = vs::f2tf32_split_lo(v, f.bh[j][q]);
    }
}

template <int PREC>
__device__ __forceinline__ void mma_frag(float (*acc)[NT8][4], const Frag<PREC>& f) {
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT8; ++j) {
      if (PREC) {
        vs::mma_tf32(acc[i][j], f.al[i], f.bh[j]);
        vs::mma_tf32(acc[i][j], f.ah[i], f.bl[j]);
      }
      vs::mma_tf32(acc[i][j], f.ah[i], f.bh[j]);
    }
}

// PLOOP main loop for PREC 0 / 1 (same k order per thread as mainloop, so the same sums): the fragments of
// the next k8 step are read before the MMAs of the current one issue; at the last step of a k-slice the
// wait + barrier for the next stage come first, then its first fragments are read, then the MMAs of the last
// step.  The cp.async refill of the slot freed by the previous slice is issued at step 0 (that slot's last
// fragment reads were before the previous slice's barrier).
template <bool A_T, bool B_T, int PREC, bool VA, bool VB, bool SPL = false>
__device__ __forceinline__ void mainloop_p(float (*acc)[NT8][4], float* smem, const GDesc& d,
                                           const float* A, const float* B, int m0, int n0, bool cs,
                                           float& csacc, float& csc, const float* A2 = nullptr) {
  static_assert(PREC == 0 || PREC == 1, "mainloop_p: tf32 fragments");
  using S = vs::TileSmem<BM, BN, BK, A_T, B_T>;
  constexpr int NK8 = KS / 8;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kw = warp / WPK, wm = (warp % WPK) / WARPS_N, wn = warp % WARPS_N;
  const int K = d.K, KT = (K + BK - 1) / BK;
  Loader<A_T, B_T, VA, VB, SPL> ld(d, A, B, m0, n0, tid, A2);
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) ld.load(smem + s * S::STAGE_FLOATS, K - s * BK);
    vs::cp_async_commit();
  }
  float acc2[ACC2 ? MT : 1][NT8][4];
  if constexpr (ACC2) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc2[i][j][q] = 0.f;
  }
  vs::cp_async_wait<STAGES - 2>();
  __syncthreads();
  Frag<PREC> f[2];
  load_frag<A_T, B_T, PREC>(f[0], smem, smem + S::A_FLOATS, kw * KS, wm, wn, lane);
  int ws = STAGES - 1, rs = 0;  // the stage written next, the stage read this slice
  for (int kt = 0; kt < KT; ++kt) {
    const float* sA = smem + rs * S::STAGE_FLOATS;
    const float* sB = sA + S::A_FLOATS;
    rs = rs + 1 == STAGES ? 0 : rs + 1;
    if (!B_T && cs && tid < BN) cs_slice(sB + tid, S::B_COLS, csacc, csc);
#pragma unroll
    for (int k8 = 0; k8 < NK8; ++k8) {
      const int cur = (NK8 % 2 == 0) ? (k8 & 1) : 0, nxt = (NK8 % 2 == 0) ? ((k8 + 1) & 1) : 1;
      if (k8 == 0) {
        const int nk = kt + STAGES - 1;
        if (nk < KT) ld.load(smem + ws * S::STAGE_FLOATS, K - nk * BK);
        vs::cp_async_commit();
        ws = ws + 1 == STAGES ? 0 : ws + 1;
      }
      if (k8 == NK8 - 1) {
        vs::cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + 1 < KT) {
          const float* nA = smem + rs * S::STAGE_FLOATS;
          load_frag<A_T, B_T, PREC>(f[nxt], nA, nA + S::A_FLOATS, kw * KS, wm, wn, lane);
        }
      } else {
        load_frag<A_T, B_T, PREC>(f[nxt], sA, sB, kw * KS + (k8 + 1) * 8, wm, wn, lane);
      }
      if (ACC2 && (k8 & 1)) mma_frag<PREC>(acc2, f[cur]);
      else mma_frag<PREC>(acc, f[cur]);
      if (NK8 % 2 != 0) f[0] = f[1];
    }
  }
  if constexpr (ACC2) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] += acc2[i][j][q];
  }
  vs::cp_async_wait<0>();
  __syncthreads();
}

// ---- PREC 2 (bfloat16) -------------------------------------------------------------------------------
// Shared memory of mainloop_bf (bytes): two bfloat16 stages, and behind them in the "tn" kernels the float32
// natural-B slice of the column sums.
template <bool A_T, bool B_T>
constexpr size_t bf_main_bytes() {
  return 2 * (size_t)vs::TileBf16<BM, BN, BK, A_T, B_T>::STAGE_HALVES * 2 + (A_T && !B_T ? (size_t)BK * (BN + 8) * 4 : 0);
}

// One k16 step's bfloat16 fragments of the warp tile from the bfloat16 stage (shared addresses sA, sB) at
// slice offset kk, by ldmatrix (sac_mma.cuh; lq = lane / 8 picks the 8x8 matrix a lane addresses, lr =
// lane % 8 its row):
//   natural A [m][k], x4: matrices (m 0-7, k 0-7), (m 8-15, k 0-7), (m 0-7, k 8-15), (m 8-15, k 8-15) = a0..a3;
//   transposed A [k][m], x4.trans: stored blocks (k 0-7, m 0-7), (k 0-7, m 8-15), (k 8-15, m 0-7),
//     (k 8-15, m 8-15), each transposed = a0..a3;
//   transposed B [n][k], x4 over two n8 tiles j, j + 1: (n 0-7, k 0-7), (n 0-7, k 8-15), (n 8-15, k 0-7),
//     (n 8-15, k 8-15) = b[j][0], b[j][1], b[j + 1][0], b[j + 1][1];
//   natural B [k][n], x4.trans: stored blocks (k 0-7, n 0-7), (k 8-15, n 0-7), (k 0-7, n 8-15), (k 8-15, n 8-15)
//     = b[j][0], b[j][1], b[j + 1][0], b[j + 1][1];
//   an odd last n8 tile: x2 (.trans) over its two k halves.
// Rows and columns follow the plain map (row_off / col_off without PERM bits), the one the epilogue reads.
struct FragBf {
  uint32_t a[MT][4], b[NT8][2];
};
template <bool A_T, bool B_T>
__device__ __forceinline__ void frag_bf(FragBf& f, uint32_t sA, uint32_t sB, int kk, int wm, int wn, int lane) {
  using H = vs::TileBf16<BM, BN, BK, A_T, B_T>;
  const int lq = lane >> 3, lr = lane & 7;
#pragma unroll
  for (int i = 0; i < MT; ++i) {
    const int mr = wm * WTM + i * 16;
    if constexpr (!A_T) vs::ldsm_x4_b16(f.a[i], sA + 2u * ((mr + lr + (lq & 1) * 8) * H::A_COLS + kk + (lq >> 1) * 8));
    else vs::ldsm_x4_trans(f.a[i], sA + 2u * ((kk + (lq >> 1) * 8 + lr) * H::A_COLS + mr + (lq & 1) * 8));
  }
#pragma unroll
  for (int j = 0; j + 1 < NT8; j += 2) {
    const int nc = wn * WTN + j * 8;
    uint32_t r[4];
    if constexpr (B_T) vs::ldsm_x4_b16(r, sB + 2u * ((nc + (lq >> 1) * 8 + lr) * H::B_COLS + kk + (lq & 1) * 8));
    else vs::ldsm_x4_trans(r, sB + 2u * ((kk + (lq & 1) * 8 + lr) * H::B_COLS + nc + (lq >> 1) * 8));
    f.b[j][0] = r[0]; f.b[j][1] = r[1]; f.b[j + 1][0] = r[2]; f.b[j + 1][1] = r[3];
  }
  if constexpr (NT8 % 2 != 0) {
    const int nc = wn * WTN + (NT8 - 1) * 8, h = lq & 1;  // lanes 16..31 repeat the addresses of 0..15
    uint32_t r[2];
    if constexpr (B_T) vs::ldsm_x2_b16(r, sB + 2u * ((nc + lr) * H::B_COLS + kk + h * 8));
    else vs::ldsm_x2_trans(r, sB + 2u * ((kk + h * 8 + lr) * H::B_COLS + nc));
    f.b[NT8 - 1][0] = r[0]; f.b[NT8 - 1][1] = r[1];
  }
}

// The MMAs of one slice (k16 steps kw * KS + 16 s) from the bfloat16 stage at shared address sh; the next
// step's fragments are read before the current step's MMAs issue.  ACC2 takes the odd k16 steps of the whole
// k range (parity of kt * NSTEP + s).
constexpr int NT2 = ACC2 ? NT8 : 1;
template <bool A_T, bool B_T>
__device__ __forceinline__ void compute_bf(float (*acc)[NT8][4], float (*acc2)[NT2][4], uint32_t sh, int kt,
                                           int kw, int wm, int wn, int lane) {
  using H = vs::TileBf16<BM, BN, BK, A_T, B_T>;
  constexpr int NSTEP = KS / 16;
  const uint32_t sA = sh, sB = sh + 2u * H::A_HALVES;
  FragBf f[2];
  frag_bf<A_T, B_T>(f[0], sA, sB, kw * KS, wm, wn, lane);
#pragma unroll
  for (int s = 0; s < NSTEP; ++s) {
    if (s + 1 < NSTEP) frag_bf<A_T, B_T>(f[(s + 1) & 1], sA, sB, kw * KS + (s + 1) * 16, wm, wn, lane);
    const FragBf& c = f[s & 1];
    const bool odd = ACC2 && ((kt * NSTEP + s) & 1);
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
        vs::mma_bf16_m16n8k16(odd ? acc2[ACC2 ? i : 0][ACC2 ? j : 0] : acc[i][j], c.a[i], c.b[j]);
  }
}

// The PREC 2 main loop of one group: slice kt + 1 is read into registers before the MMAs of slice kt and
// rounded into the other of two bfloat16 stages after them (each operand element rounded once, by the thread
// that read it); one barrier per slice.  The column sums (cs, natural B) are cs_slice over a float32 copy of
// the natural-B slice written beside the bfloat16 stages (one slice: docs blocks, block-uniform, add a barrier
// before overwriting it), as the TF32 loops sum their float32 ring.
template <bool A_T, bool B_T, bool VA, bool VB, bool SPL = false>
__device__ __forceinline__ void mainloop_bf(float (*acc)[NT8][4], float* smem, const GDesc& d, const float* A,
                                            const float* B, int m0, int n0, bool cs, float& csacc, float& csc,
                                            const float* A2 = nullptr) {
  using H = vs::TileBf16<BM, BN, BK, A_T, B_T>;
  using LD = BfLoader<A_T, B_T, VA, VB, SPL>;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kw = warp / WPK, wm = (warp % WPK) / WARPS_N, wn = warp % WARPS_N;
  const int K = d.K, KT = (K + BK - 1) / BK;
  constexpr int MT2 = ACC2 ? MT : 1;
  float acc2[MT2][NT2][4];
#pragma unroll
  for (int i = 0; i < MT2; ++i)
#pragma unroll
    for (int j = 0; j < NT2; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc2[i][j][q] = 0.f;
  uint16_t* hs = reinterpret_cast<uint16_t*>(smem);
  const uint32_t hb = vs::smem_u32(hs);
  float* aux = A_T && !B_T && cs ? reinterpret_cast<float*>(hs + 2 * H::STAGE_HALVES) : nullptr;
  LD ld(d, A, B, m0, n0, A2);
  float va[LD::OA::N][LD::WA], vb[LD::OB::N][LD::WB];
  ld.fetch(va, vb, K);
  ld.store(hs, va, vb, aux);
  __syncthreads();
  for (int kt = 0; kt < KT; ++kt) {
    const int cur = kt & 1;
    if (!B_T && cs && tid < BN) cs_slice(aux + tid, BN + 8, csacc, csc);
    const bool more = kt + 1 < KT;
    if (more) ld.fetch(va, vb, K - (kt + 1) * BK);
    compute_bf<A_T, B_T>(acc, acc2, hb + 2u * cur * H::STAGE_HALVES, kt, kw, wm, wn, lane);
    if (more) {
      if (!B_T && cs) __syncthreads();  // block-uniform: every column sum of slice kt has read aux
      ld.store(hs + (cur ^ 1) * H::STAGE_HALVES, va, vb, aux);
    }
    __syncthreads();
  }
  if constexpr (ACC2) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT8; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[i][j][q] += acc2[ACC2 ? i : 0][ACC2 ? j : 0][q];
  }
}

// Main loop of one group with the 16-byte copy choice of its operands (VA / VB).
template <bool A_T, bool B_T, int PREC, bool VA, bool VB, bool SPL = false>
__device__ __forceinline__ void mainloop_v(float (*acc)[NT8][4], float* smem, const GDesc& d, const float* A,
                                           const float* B, int m0, int n0, bool cs, float& csacc,
                                           float& csc, const float* A2 = nullptr) {
  if constexpr (PREC == 2)
    mainloop_bf<A_T, B_T, VA, VB, SPL>(acc, smem, d, A, B, m0, n0, cs, csacc, csc, A2);
  else if constexpr (PLOOP)
    mainloop_p<A_T, B_T, PREC, VA, VB, SPL>(acc, smem, d, A, B, m0, n0, cs, csacc, csc, A2);
  else mainloop<A_T, B_T, PREC, VA, VB, SPL>(acc, smem, d, A, B, m0, n0, cs, csacc, csc, A2);
}

// lax's balanced min/max derivative: d ans / d x, 1 for the strict winner, 0.5 each on a tie.
__device__ __forceinline__ float bal(float x, float o, float ans) {
  return x == ans ? (o == ans ? 0.5f : 1.0f) : 0.0f;
}

// PREC 2: a value of the bfloat16 compute mode that it holds in bfloat16 (see the file comment).
template <int PREC>
__device__ __forceinline__ float lowp(float x) {
  if constexpr (PREC == 2) return vs::round_bf16(x);
  else return x;
}

// VM 0..3: every group's GDesc::v4 equals VM (bit 0 A, bit 1 B: 16-byte copies); VM 4: groups differ, each
// group's main loop is chosen by its v4 at run time.  The copies fill the same shared positions either way,
// so the sums are the same.
// SA (GDesc::A2): 0 no group splits A; 1 every group does (VM 4; the critics' first layer, "nn" relu);
// 2 the groups with A2 do, the others take the VM path (VM 4; the critic weight gradients, "tn" store).
// Split groups copy B with 16 bytes.  The split-A kernels ask for as many blocks per SM as the shared memory
// allows (100 KB per SM, or the carveout rounded up to 0/8/16/32/64/100 KB, 1 KB reserved per block; 1536
// threads, 24 blocks), so their register allocation keeps the occupancy of their unsplit siblings.
// Dynamic shared memory of a kernel (bytes): its main loop's (the float32 ring of PREC 0 / 1, bf_main_bytes of
// PREC 2), at least the epilogue's reuse of it (the split-K sums, the qpart reduction).
template <bool A_T, bool B_T, int PREC>
constexpr size_t smem_bytes() {
  constexpr size_t m = PREC == 2 ? bf_main_bytes<A_T, B_T>()
                                 : (size_t)STAGES * vs::TileSmem<BM, BN, BK, A_T, B_T>::STAGE_FLOATS * sizeof(float);
  constexpr size_t sk = (size_t)(KW - 1) * BM * BN * sizeof(float);
  constexpr size_t qp = (size_t)2 * WARPS_N * NSEG * BM * sizeof(float);
  constexpr size_t r = sk > qp ? sk : qp;
  return m > r ? m : r;
}
template <bool A_T, bool B_T, int PREC>
constexpr int smem_minb() {
  constexpr int C = VMAXRL_GG_CARVE;
  constexpr int sm = C < 0 ? 100 : C <= 0 ? 0 : C <= 8 ? 8 : C <= 16 ? 16 : C <= 32 ? 32 : C <= 64 ? 64 : 100;
  constexpr int blk = (int)smem_bytes<A_T, B_T, PREC>() + 1024;
  constexpr int b = sm * 1024 / blk, t = 1536 / NTHR;
  constexpr int r = b < t ? b : t;
  constexpr int q = r < 1 ? 1 : r > 24 ? 24 : r;
  return q > MINB ? q : MINB;
}
// PREC 2 keeps the row's MINB for them too: its shared memory is a fraction of the TF32 ring's, so the count
// shared memory allows would cap the registers far below what the split loops need (spills).
template <bool A_T, bool B_T, int SA, int PREC>
constexpr int kminb() { return SA != 0 && PREC != 2 ? smem_minb<A_T, B_T, PREC>() : MINB; }

// EPI_AHEAD (the actor head backward, sumg over the two critics): v = da_q[r, c], c < A (the gradient of the
// actor loss's -min(q1, q2) with respect to the action); extras x0 = a, x1 = eps, x2 = std, x3 = ls_raw (all
// [B, A]), x4 = alpha (scalar); writes C[r, c] = d mu and C[r, A + c] = d ls_raw (C is [B, 2A]), the gradient
// of mean(alpha * lp - min(q1, q2)) through a = tanh(mu + std * eps), std = exp(ls), ls = clip(ls_raw, -20,
// lsmax), with lax's balanced derivative of the clip at its two ends.
template <bool A_T, bool B_T, int PREC, int EPI, int VM, int SA = 0>
__global__ void __launch_bounds__(NTHR, (kminb<A_T, B_T, SA, PREC>())) gg_kernel(const __grid_constant__ Params p) {
  extern __shared__ float4 smem4[];
  float* smem = reinterpret_cast<float*>(smem4);
  const int G = p.G;
  if constexpr (EPI == EPI_AHEAD) {
    if (p.k.nkill && !(p.k.kmode & 2)) discard_list(p.k);
  }
  const int ln = p.sumg ? blockIdx.z : blockIdx.z / G;
  const GDesc& d = p.g[p.sumg ? 0 : blockIdx.z % G];
  if ((int)blockIdx.x >= d.ntiles || (int)blockIdx.y >= d.mtiles) return;
  const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[MT][NT8][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT8; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;
  float csacc = 0.f, csc = 0.f;
  const bool docs = A_T && !B_T && d.cs != nullptr && blockIdx.y == 0;
  const int ng = p.sumg ? G : 1;
  for (int q = 0; q < ng; ++q) {
    const GDesc& e = p.sumg ? p.g[q] : d;
    const float* A = e.A + ln * e.sA;
    const float* B = e.B + ln * e.sB;
    if constexpr (SA != 0) {
      if (SA == 1 || e.A2) {
        mainloop_v<A_T, B_T, PREC, false, true, true>(acc, smem, e, A, B, m0, n0, docs, csacc, csc,
                                                      e.A2 + ln * e.sA2);
        continue;
      }
    }
    if constexpr (SA == 1) {
    } else if constexpr (VM < 4) {
      mainloop_v<A_T, B_T, PREC, (VM & 1) != 0, (VM & 2) != 0>(acc, smem, e, A, B, m0, n0, docs, csacc, csc);
    } else {
      const int v4 = e.v4;
      if (v4 == 3) mainloop_v<A_T, B_T, PREC, true, true>(acc, smem, e, A, B, m0, n0, docs, csacc, csc);
      else if (v4 == 2) mainloop_v<A_T, B_T, PREC, false, true>(acc, smem, e, A, B, m0, n0, docs, csacc, csc);
      else if (v4 == 1) mainloop_v<A_T, B_T, PREC, true, false>(acc, smem, e, A, B, m0, n0, docs, csacc, csc);
      else mainloop_v<A_T, B_T, PREC, false, false>(acc, smem, e, A, B, m0, n0, docs, csacc, csc);
    }
  }
  if constexpr (EPI == EPI_AHEAD && !A_T) {
    if (p.k.kmode) {
      vs::cp_async_wait<0>();
      __syncthreads();  // every copy of this block's A rows has landed
      if (p.k.nkill && (p.k.kmode & 2)) discard_list(p.k);
      if (p.k.kmode & 1) {
        for (int q = 0; q < ng; ++q) {
          const GDesc& e = p.sumg ? p.g[q] : d;
          const int r1 = m0 + BM < e.M ? m0 + BM : e.M;
          const uintptr_t lo = reinterpret_cast<uintptr_t>(e.A + ln * e.sA + (long long)m0 * e.lda);
          const uintptr_t hi = reinterpret_cast<uintptr_t>(e.A + ln * e.sA + (long long)r1 * e.lda);
          const uintptr_t a1 = hi & ~(uintptr_t)127u;
          for (uintptr_t a = ((lo + 127u) & ~(uintptr_t)127u) + 128u * threadIdx.x; a < a1; a += 128u * NTHR)
            discard_line(a);
        }
      }
    }
  }
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kw = warp / WPK, wi = warp % WPK, wm = wi / WARPS_N, wn = wi % WARPS_N;
  const int g = lane >> 2, t = lane & 3;
  if (KW > 1) {
    // in-block split-K: groups 1..KW-1 hand their sums to group 0, added in kw order
    constexpr int AE = MT * NT8 * 4, RT = WPK * 32;
    float* red = smem;  // [KW-1][AE][RT] (smem_bytes); the main loop ended with a barrier
    if (kw > 0) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT8; ++j)
#pragma unroll
          for (int q = 0; q < 4; ++q) red[((kw - 1) * AE + (i * NT8 + j) * 4 + q) * RT + wi * 32 + lane] = acc[i][j][q];
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
      for (int k = 1; k < KW; ++k)
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
          for (int j = 0; j < NT8; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] += red[((k - 1) * AE + (i * NT8 + j) * 4 + q) * RT + wi * 32 + lane];
    }
    __syncthreads();
  }
  const int M = d.M, N = d.N, ldc = d.ldc;
  const bool v2 = d.v2 != 0;
  const float* bias = d.bias ? d.bias + ln * d.sbias : nullptr;
  float* C = d.C ? d.C + ln * d.sC : nullptr;
  const float* R = EPI == EPI_MASK ? d.mask + ln * d.smask : nullptr;
  const int ldm = d.ldm;
  const float* w = EPI == EPI_QPART ? d.aux + ln * d.saux : nullptr;
  // EPI_MASK with aux: per-row scale, C = R > 0 ? (aux[r] * v, -0 -> +0) : 0.  The caller's scale is 0 or a
  // power of two, so scaling the sum equals summing the scaled rows; the sum of all-zero rows is +0.
  const float* rsc = EPI == EPI_MASK && d.aux ? d.aux + ln * d.saux : nullptr;
  float part[MT][2][NSEG], partc[MT][2][NSEG];  // QPART: compensated partial dot (dot2_add), per segment
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int sg = 0; sg < NSEG; ++sg) part[i][0][sg] = part[i][1][sg] = partc[i][0][sg] = partc[i][1][sg] = 0.f;
  const float *xa = nullptr, *xe = nullptr, *xs = nullptr, *xl = nullptr;
  float dlp = 0.f;
  if (EPI == EPI_AHEAD) {
    xa = p.x[0] + ln * p.sx[0]; xe = p.x[1] + ln * p.sx[1];
    xs = p.x[2] + ln * p.sx[2]; xl = p.x[3] + ln * p.sx[3];
    dlp = p.x[4][ln * p.sx[4]] * (1.0f / (float)p.bsz);
  }
  // Column runs: without the permutation a thread holds columns (j*8 + 2t, +1) of each n8 tile j; with it
  // (PERM_B, natural B) the run b of JW tiles gives the thread 2*JW adjacent columns b*8*JW + 2t*JW + x,
  // x = e*JW + jj  <->  acc[i][b*JW + jj][2h + e] (col_off).  Handled as pairs (x, x + 1).
  constexpr bool PN = PERM_B && !B_T;
  constexpr int PJ = PN ? JW : 1;
  // PNQ (permuted natural B in the plain main loop): the thread's 2*JW adjacent columns of a run handled by
  // float4 (bias and mask read by float4) instead of float2 pairs; the same values per element and the same
  // column order of the QPART sums as the pair path.  EPI_AHEAD stays on the pair path.
  constexpr bool PNQ = PN && !PLOOP && JW >= 2 && EPI != EPI_AHEAD;
  if constexpr (PNQ) {
    if (kw == 0) {
      constexpr int X = 2 * JW;
      const bool q4 = v2 && (!C || ((reinterpret_cast<uintptr_t>(C) & 15u) == 0 && ldc % 4 == 0)) &&
                      (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0) &&
                      (!R || ((reinterpret_cast<uintptr_t>(R) & 15u) == 0 && ldm % 4 == 0));
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = m0 + wm * WTM + row_off<A_T>(i, h, g);
          if (r >= M) continue;
#pragma unroll
          for (int b = 0; b < NT8 / JW; ++b) {
            const int cb = n0 + wn * WTN + b * 8 * JW + 2 * t * JW;
#pragma unroll
            for (int x0 = 0; x0 < X; x0 += 4) {
              const int c = cb + x0;
              if (c >= N) break;
              const bool full = q4 && c + 4 <= N;
              float v[4];
#pragma unroll
              for (int u = 0; u < 4; ++u) v[u] = acc[i][b * JW + (x0 + u) % JW][2 * h + (x0 + u) / JW];
              float* o = C + (size_t)r * ldc + c;
              if (EPI == EPI_STORE || EPI == EPI_RELU || EPI == EPI_QPART) {
                if (bias) {
                  if (full) {
                    const float4 b4 = *reinterpret_cast<const float4*>(bias + c);
                    v[0] += b4.x; v[1] += b4.y; v[2] += b4.z; v[3] += b4.w;
                  } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                      if (c + u < N) v[u] += bias[c + u];
                  }
                }
                if (EPI != EPI_STORE) {
#pragma unroll
                  for (int u = 0; u < 4; ++u) v[u] = isnan(v[u]) ? v[u] : fmaxf(v[u], 0.f);
                }
                if (EPI == EPI_QPART) {
                  const int sg = QSEG ? b * 8 * JW / QSW : 0;
#pragma unroll
                  for (int u = 0; u < 4; ++u)
                    if (c + u < N) dot2_add(part[i][h][sg], partc[i][h][sg], lowp<PREC>(v[u]), lowp<PREC>(w[c + u]));
                }
                if (EPI != EPI_QPART || C) {
                  float s[4];
#pragma unroll
                  for (int u = 0; u < 4; ++u)
                    s[u] = EPI == EPI_QPART && p.qm ? (c + u < N && v[u] > 0.f ? w[c + u] : 0.f) : v[u];
                  if (full) {
                    *reinterpret_cast<float4*>(o) = make_float4(s[0], s[1], s[2], s[3]);
                  } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u)
                      if (c + u < N) o[u] = s[u];
                  }
                }
              } else if (EPI == EPI_MASK) {
                if (rsc) {
                  const float sc = rsc[r];
#pragma unroll
                  for (int u = 0; u < 4; ++u) { v[u] *= sc; v[u] = v[u] == 0.f ? 0.f : v[u]; }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) v[u] = lowp<PREC>(v[u]);
                const float* m = R + (size_t)r * ldm + c;
                if (full) {
                  const float4 m4 = *reinterpret_cast<const float4*>(m);
                  *reinterpret_cast<float4*>(o) = make_float4(m4.x > 0.f ? v[0] : 0.f, m4.y > 0.f ? v[1] : 0.f,
                                                              m4.z > 0.f ? v[2] : 0.f, m4.w > 0.f ? v[3] : 0.f);
                } else {
#pragma unroll
                  for (int u = 0; u < 4; ++u)
                    if (c + u < N) o[u] = m[u] > 0.f ? v[u] : 0.f;
                }
              }
            }
          }
        }
    }
  }
  constexpr bool SQ = (PIPE & 8) != 0 && !PN && (EPI == EPI_STORE || EPI == EPI_RELU || EPI == EPI_MASK);
  if constexpr (SQ) {
    // all lanes of the warp shuffle (kw is warp-uniform)
    if (kw == 0) {
      const bool q4 = v2 && (!C || ((reinterpret_cast<uintptr_t>(C) & 15u) == 0 && ldc % 4 == 0)) &&
                      (!bias || (reinterpret_cast<uintptr_t>(bias) & 15u) == 0) &&
                      (!R || ((reinterpret_cast<uintptr_t>(R) & 15u) == 0 && ldm % 4 == 0));
      const int hh = t & 1;  // even t keeps row h 0 of the pair, odd t row h 1
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT8; ++j) {
          const float s0 = __shfl_xor_sync(0xffffffffu, hh ? acc[i][j][0] : acc[i][j][2], 1);
          const float s1 = __shfl_xor_sync(0xffffffffu, hh ? acc[i][j][1] : acc[i][j][3], 1);
          float v[4];
          v[0] = hh ? s0 : acc[i][j][0];
          v[1] = hh ? s1 : acc[i][j][1];
          v[2] = hh ? acc[i][j][2] : s0;
          v[3] = hh ? acc[i][j][3] : s1;
          const int r = m0 + wm * WTM + row_off<A_T>(i, hh, g);
          const int c = n0 + wn * WTN + j * 8 + 4 * (t >> 1);
          if (r >= M || c >= N) continue;
          const bool full = q4 && c + 4 <= N;
          float* o = C + (size_t)r * ldc + c;
          if (EPI == EPI_STORE || EPI == EPI_RELU) {
            if (bias) {
              if (full) {
                const float4 b4 = *reinterpret_cast<const float4*>(bias + c);
                v[0] += b4.x; v[1] += b4.y; v[2] += b4.z; v[3] += b4.w;
              } else {
#pragma unroll
                for (int u = 0; u < 4; ++u)
                  if (c + u < N) v[u] += bias[c + u];
              }
            }
            if (EPI == EPI_RELU) {
#pragma unroll
              for (int u = 0; u < 4; ++u) v[u] = isnan(v[u]) ? v[u] : fmaxf(v[u], 0.f);
            }
            if (full) {
              *reinterpret_cast<float4*>(o) = make_float4(v[0], v[1], v[2], v[3]);
            } else {
#pragma unroll
              for (int u = 0; u < 4; ++u)
                if (c + u < N) o[u] = v[u];
            }
          } else {
            if (rsc) {
              const float sc = rsc[r];
#pragma unroll
              for (int u = 0; u < 4; ++u) { v[u] *= sc; v[u] = v[u] == 0.f ? 0.f : v[u]; }
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) v[u] = lowp<PREC>(v[u]);
            const float* m = R + (size_t)r * ldm + c;
            if (full) {
              const float4 m4 = *reinterpret_cast<const float4*>(m);
              *reinterpret_cast<float4*>(o) = make_float4(m4.x > 0.f ? v[0] : 0.f, m4.y > 0.f ? v[1] : 0.f,
                                                          m4.z > 0.f ? v[2] : 0.f, m4.w > 0.f ? v[3] : 0.f);
            } else {
#pragma unroll
              for (int u = 0; u < 4; ++u)
                if (c + u < N) o[u] = m[u] > 0.f ? v[u] : 0.f;
            }
          }
        }
    }
  }
  if (!PNQ && !SQ && kw == 0) {
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int b = 0; b < NT8 / PJ; ++b)
#pragma unroll
        for (int pp = 0; pp < PJ; ++pp)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r = m0 + wm * WTM + row_off<A_T>(i, h, g);
          const int c = n0 + wn * WTN + (PN ? b * 8 * JW + 2 * t * JW : b * 8 + 2 * t) + 2 * pp;  // even
          if (r >= M || c >= N) continue;
          const bool pr = c + 1 < N, pv = pr && v2;
          const int x0 = 2 * pp, x1 = 2 * pp + 1;
          float v0 = acc[i][b * PJ + (PN ? x0 % JW : 0)][2 * h + (PN ? x0 / JW : 0)];
          float v1 = acc[i][b * PJ + (PN ? x1 % JW : 0)][2 * h + (PN ? x1 / JW : 1)];
          if (EPI == EPI_STORE || EPI == EPI_RELU || EPI == EPI_QPART) {
            if (bias) {
              if (pv) {
                const float2 b2 = *reinterpret_cast<const float2*>(bias + c);
                v0 += b2.x; v1 += b2.y;
              } else {
                v0 += bias[c];
                if (pr) v1 += bias[c + 1];
              }
            }
            // relu that keeps NaN as XLA's max does (fmaxf(NaN, 0) alone gives 0)
            if (EPI != EPI_STORE) { v0 = isnan(v0) ? v0 : fmaxf(v0, 0.f); v1 = isnan(v1) ? v1 : fmaxf(v1, 0.f); }
            if (EPI == EPI_QPART) {
              const int sg = QSEG ? b * 8 * PJ / QSW : 0;
              dot2_add(part[i][h][sg], partc[i][h][sg], lowp<PREC>(v0), lowp<PREC>(w[c]));
              if (pr) dot2_add(part[i][h][sg], partc[i][h][sg], lowp<PREC>(v1), lowp<PREC>(w[c + 1]));
            }
            if (EPI != EPI_QPART || C) {
              float s0 = v0, s1 = v1;
              if (EPI == EPI_QPART && p.qm) {
                s0 = v0 > 0.f ? w[c] : 0.f;
                s1 = pr && v1 > 0.f ? w[c + 1] : 0.f;
              }
              float* o = C + (size_t)r * ldc + c;
              if (pv) *reinterpret_cast<float2*>(o) = make_float2(s0, s1);
              else { o[0] = s0; if (pr) o[1] = s1; }
            }
          } else if (EPI == EPI_MASK) {
            if (rsc) {
              const float sc = rsc[r];
              v0 *= sc; v1 *= sc;
              v0 = v0 == 0.f ? 0.f : v0; v1 = v1 == 0.f ? 0.f : v1;
            }
            v0 = lowp<PREC>(v0); v1 = lowp<PREC>(v1);
            const float* m = R + (size_t)r * ldm + c;
            float* o = C + (size_t)r * ldc + c;
            if (pv) {
              const float2 m2 = *reinterpret_cast<const float2*>(m);
              *reinterpret_cast<float2*>(o) = make_float2(m2.x > 0.f ? v0 : 0.f, m2.y > 0.f ? v1 : 0.f);
            } else {
              o[0] = m[0] > 0.f ? v0 : 0.f;
              if (pr) o[1] = m[1] > 0.f ? v1 : 0.f;
            }
          } else if (EPI == EPI_AHEAD) {
            const float lsm = p.lsmax;
#pragma unroll
            for (int q2 = 0; q2 < 2; ++q2) {
              if (q2 == 1 && !pr) break;
              const int cc = c + q2;
              const float v = q2 ? v1 : v0;
              const size_t ix = (size_t)r * N + cc;
              const float a = xa[ix], e = xe[ix], sd = xs[ix], lsr = xl[ix];
              const float da = dlp * (2.f * a / (1.f - a * a + 1e-6f)) + v;
              const float du = (da + da * a) * (1.f - a);
              const float dls = du * e * sd - dlp;
              const float y = fmaxf(-20.f, lsr);
              const float cg = bal(lsr, -20.f, y) * bal(y, lsm, fminf(lsm, y));
              C[(size_t)r * ldc + cc] = du;
              C[(size_t)r * ldc + N + cc] = dls * cg;
            }
          }
        }
  }
  if (EPI == EPI_QPART) {
    // [2][VW][BM] (sums, error terms) over the VW = WARPS_N * NSEG warp segments along n; the main loop (or
    // the split-K sum) ended with a barrier
    float* red = smem;
    constexpr int VW = WARPS_N * NSEG, NP = BN / QPW, VG = VW / NP;  // 2 * VW * BM floats: smem_bytes
    if (kw == 0) {
#pragma unroll
      for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int sg = 0; sg < NSEG; ++sg) {
            float s = part[i][h][sg], c = partc[i][h][sg];
            dot2_merge(s, c, __shfl_xor_sync(0xffffffffu, s, 1), __shfl_xor_sync(0xffffffffu, c, 1));
            dot2_merge(s, c, __shfl_xor_sync(0xffffffffu, s, 2), __shfl_xor_sync(0xffffffffu, c, 2));
            const int ix = (wn * NSEG + sg) * BM + wm * WTM + row_off<A_T>(i, h, g);
            if (t == 0) { red[ix] = s; red[VW * BM + ix] = c; }
          }
    }
    __syncthreads();
    if (tid < BM && m0 + tid < M) {
#pragma unroll
      for (int pq = 0; pq < NP; ++pq) {
        if (QSEG && n0 + pq * QPW >= N) break;
        float s = red[pq * VG * BM + tid], c = red[(VW + pq * VG) * BM + tid];
#pragma unroll
        for (int q = 1; q < VG; ++q)
          dot2_merge(s, c, red[(pq * VG + q) * BM + tid], red[(VW + pq * VG + q) * BM + tid]);
        d.cs[ln * d.scs + ((size_t)blockIdx.x * NP + pq) * M + m0 + tid] = isfinite(s) ? s + c : s;
      }
    }
  }
  if (docs && tid < BN && n0 + tid < N) d.cs[ln * d.scs + n0 + tid] = isfinite(csacc) ? csacc + csc : csacc;
}

// Dynamic shared memory above 48 KB needs the per-kernel opt-in (vmaxrl_sac_gg_init, called once by
// gg_ops.setup after loading the library, outside any graph capture).  SMEM_MAX: the per-block limit of
// sm_86 / sm_89 (99 KB), which sm_80 and sm_90 exceed, so one table serves them all.
constexpr size_t SMEM_MAX = 101376;

template <bool A_T, bool B_T, int PREC, int EPI, int VM, int SA = 0>
cudaError_t launch(cudaStream_t s, const Params& p, dim3 grid) {
  constexpr size_t smem = smem_bytes<A_T, B_T, PREC>();
  static_assert(smem <= SMEM_MAX, "smem");
  gg_kernel<A_T, B_T, PREC, EPI, VM, SA><<<grid, NTHR, smem, s>>>(p);
  return cudaGetLastError();
}

template <bool A_T, bool B_T, int PREC, int EPI, int VM, int SA = 0>
cudaError_t optin_one() {
  constexpr size_t smem = smem_bytes<A_T, B_T, PREC>();
  cudaError_t e = cudaSuccess;
  if (smem > 48 * 1024)
    e = cudaFuncSetAttribute(gg_kernel<A_T, B_T, PREC, EPI, VM, SA>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
  if (e == cudaSuccess && VMAXRL_GG_CARVE >= 0)
    e = cudaFuncSetAttribute(gg_kernel<A_T, B_T, PREC, EPI, VM, SA>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, VMAXRL_GG_CARVE);
  return e;
}

// The kernels dispatch() launches for one layout / epilogue pair (VM 0..4) at one precision, when that
// precision is compiled in.
template <bool A_T, bool B_T, int PREC, int EPI>
cudaError_t optin_prec() {
  if constexpr (((PRECS >> PREC) & 1) == 0) {
    return cudaSuccess;
  } else {
    cudaError_t e = optin_one<A_T, B_T, PREC, EPI, 0>();
    if (e == cudaSuccess) e = optin_one<A_T, B_T, PREC, EPI, 1>();
    if (e == cudaSuccess) e = optin_one<A_T, B_T, PREC, EPI, 2>();
    if (e == cudaSuccess) e = optin_one<A_T, B_T, PREC, EPI, 3>();
    if (e == cudaSuccess) e = optin_one<A_T, B_T, PREC, EPI, 4>();
    return e;
  }
}
template <bool A_T, bool B_T, int PREC, int EPI, int SA>
cudaError_t optin_split_prec() {
  if constexpr (((PRECS >> PREC) & 1) == 0) return cudaSuccess;
  else return optin_one<A_T, B_T, PREC, EPI, 4, SA>();
}

template <bool A_T, bool B_T, int EPI>
cudaError_t optin() {
  cudaError_t e = optin_prec<A_T, B_T, 0, EPI>();
  if (e == cudaSuccess) e = optin_prec<A_T, B_T, 1, EPI>();
  if (e == cudaSuccess) e = optin_prec<A_T, B_T, 2, EPI>();
  return e;
}
template <bool A_T, bool B_T, int EPI, int SA>
cudaError_t optin_split() {
  cudaError_t e = optin_split_prec<A_T, B_T, 0, EPI, SA>();
  if (e == cudaSuccess) e = optin_split_prec<A_T, B_T, 1, EPI, SA>();
  if (e == cudaSuccess) e = optin_split_prec<A_T, B_T, 2, EPI, SA>();
  return e;
}

template <int PREC, int VM>
cudaError_t dispatch(cudaStream_t s, const Params& p, dim3 grid, int layout, int epi, int sa) {
  if (sa) {
    if constexpr (VM == 4) {
      if (sa == 1 && layout == 0 && epi == EPI_RELU) return launch<false, false, PREC, EPI_RELU, 4, 1>(s, p, grid);
      if (sa == 2 && layout == 2 && epi == EPI_STORE) return launch<true, false, PREC, EPI_STORE, 4, 2>(s, p, grid);
    }
    return cudaErrorInvalidValue;
  }
  if (layout == 0) {
    if (epi == EPI_STORE) return launch<false, false, PREC, EPI_STORE, VM>(s, p, grid);
    if (epi == EPI_RELU) return launch<false, false, PREC, EPI_RELU, VM>(s, p, grid);
    if (epi == EPI_QPART) return launch<false, false, PREC, EPI_QPART, VM>(s, p, grid);
  } else if (layout == 1) {
    if (epi == EPI_STORE) return launch<false, true, PREC, EPI_STORE, VM>(s, p, grid);
    if (epi == EPI_MASK) return launch<false, true, PREC, EPI_MASK, VM>(s, p, grid);
    if (epi == EPI_AHEAD) return launch<false, true, PREC, EPI_AHEAD, VM>(s, p, grid);
  } else if (layout == 2) {
    if (epi == EPI_STORE) return launch<true, false, PREC, EPI_STORE, VM>(s, p, grid);
  }
  return cudaErrorInvalidValue;
}

// Status codes of run_raw besides the cudaError_t values (>= 0).
enum { RAW_BAD_DESC = -1, RAW_BAD_KILL = -2, RAW_BAD_SPLIT = -3, RAW_PREC_NOT_BUILT = -4 };

template <int P>
int run_prec(cudaStream_t s, const Params& p, dim3 grid, int vm, int ly, int ep, int sa) {
  if constexpr (((PRECS >> P) & 1) == 0) {
    return RAW_PREC_NOT_BUILT;
  } else {
    switch (vm) {
      case 0: return (int)dispatch<P, 0>(s, p, grid, ly, ep, sa);
      case 1: return (int)dispatch<P, 1>(s, p, grid, ly, ep, sa);
      case 2: return (int)dispatch<P, 2>(s, p, grid, ly, ep, sa);
      case 3: return (int)dispatch<P, 3>(s, p, grid, ly, ep, sa);
      default: return (int)dispatch<P, 4>(s, p, grid, ly, ep, sa);
    }
  }
}

inline bool al16(const void* q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; }
inline bool al8(const void* q) { return (reinterpret_cast<uintptr_t>(q) & 7u) == 0; }

// desc: per group NF int64 fields
//   0 a_arg 1 a_off 2 lda 3 b_arg 4 b_off 5 ldb 6 bias_arg 7 bias_off 8 mask_arg 9 mask_off 10 ldm
//   11 aux_arg 12 aux_off 13 c_ret 14 c_off 15 ldc 16 cs_ret 17 cs_off 18 M 19 N 20 K
//   21 a2_arg 22 a2_off 23 lda2 24 asp (split A; "nn" relu with every group split, or "tn" store)
// then NX pairs (x_arg, x_off).  Index -1 = absent.  Offsets in elements, within one lane.
// One call on raw buffers (the handler's work after it has read the buffers; also the entry a peer
// configuration's handler forwards to, see GG).  Returns 0, a RAW_* code or a cudaError_t.
inline int run_raw(cudaStream_t stream, const float* const* ap, const long long* as_, float* const* rp,
                   const long long* rs, long long L, const int64_t* desc, long long ndesc, int64_t layout,
                   int64_t epi, int64_t prec, int64_t sumg, int64_t bsz, float lsmax, const Kill* kp) {
  const int G = (int)((ndesc - 2 * NX) / NF);
  if (G < 1 || G > MAXG || (long long)G * NF + 2 * NX != ndesc) return RAW_BAD_DESC;
  Params p{};
  p.G = G; p.L = (int)L; p.sumg = (int)sumg; p.bsz = (int)bsz; p.lsmax = lsmax;
  p.qm = epi == 5 ? 1 : 0;
  const bool A_T = layout == 2, B_T = layout == 1;
  int gx = 1, gy = 1;
  int vm = -1, nsp = 0;
  for (int gi = 0; gi < G; ++gi) {
    auto f = [&](int k) { return desc[gi * NF + k]; };
    GDesc& d = p.g[gi];
    d.A = ap[f(0)] + f(1); d.sA = as_[f(0)]; d.lda = (int)f(2);
    d.B = ap[f(3)] + f(4); d.sB = as_[f(3)]; d.ldb = (int)f(5);
    if (f(6) >= 0) { d.bias = ap[f(6)] + f(7); d.sbias = as_[f(6)]; }
    if (f(8) >= 0) { d.mask = ap[f(8)] + f(9); d.smask = as_[f(8)]; d.ldm = (int)f(10); }
    if (f(11) >= 0) { d.aux = ap[f(11)] + f(12); d.saux = as_[f(11)]; }
    if (f(13) >= 0) { d.C = rp[f(13)] + f(14); d.sC = rs[f(13)]; d.ldc = (int)f(15); }
    if (f(16) >= 0) { d.cs = rp[f(16)] + f(17); d.scs = rs[f(16)]; }
    d.M = (int)f(18); d.N = (int)f(19); d.K = (int)f(20);
    d.mtiles = (d.M + BM - 1) / BM; d.ntiles = (d.N + BN - 1) / BN;
    const int ca = A_T ? d.M : d.K, cb = B_T ? d.K : d.N;
    d.v4 = ((d.lda % 4 == 0) && (ca % 4 == 0) && al16(d.A) && (d.sA % 4 == 0) ? 1 : 0) |
           ((d.ldb % 4 == 0) && (cb % 4 == 0) && al16(d.B) && (d.sB % 4 == 0) ? 2 : 0);
    if (f(21) >= 0) {
      d.A2 = ap[f(21)] + f(22); d.sA2 = as_[f(21)]; d.lda2 = (int)f(23); d.asp = (int)f(24);
      d.v4 &= 2;
      ++nsp;
      if (d.v4 != 2 || d.asp <= 0 || d.asp >= ca || sumg || B_T) return RAW_BAD_SPLIT;
    }
    vm = vm < 0 || vm == d.v4 ? d.v4 : 4;
    d.v2 = (!d.C || (al8(d.C) && d.ldc % 2 == 0 && d.sC % 2 == 0)) &&
           (!d.mask || (al8(d.mask) && d.ldm % 2 == 0 && d.smask % 2 == 0)) &&
           (!d.bias || (al8(d.bias) && d.sbias % 2 == 0));
    gx = d.ntiles > gx ? d.ntiles : gx;
    gy = d.mtiles > gy ? d.mtiles : gy;
  }
  int sa = 0;
  if (nsp) {
    // SA=1: every group split in "nn" relu (layout 0); SA=2: one or more groups split in "tn" store (layout 2).
    // Checking layout avoids misrouting a 1-group "tn" split call (nsp == G == 1) to SA=1.
    sa = (layout == 0 && nsp == G) ? 1 : 2;
    vm = 4;
  }
  for (int k = 0; k < NX; ++k) {
    int64_t idx = desc[G * NF + 2 * k], off = desc[G * NF + 2 * k + 1];
    if (idx >= 0) { p.x[k] = ap[idx] + off; p.sx[k] = as_[idx]; }
  }
  if (kp && (kp->nkill || kp->kmode)) {
    // ahead only; own-A-row discards need one column tile and contiguous rows (lda == K)
    bool ok = epi == EPI_AHEAD && !A_T && kp->nkill >= 0 && kp->nkill <= MAXKILL && kp->kmode >= 0 && kp->kmode < 4;
    if (kp->kmode & 1) {
      ok = ok && gx == 1;
      for (int gi = 0; gi < G; ++gi) ok = ok && p.g[gi].lda == p.g[gi].K;
    }
    if (!ok) return RAW_BAD_KILL;
    p.k = *kp;
  }
  dim3 grid(gx, gy, (unsigned)(sumg ? L : L * G));
  const int ly = (int)layout, ep = epi == 5 ? (int)EPI_QPART : (int)epi;
  if (prec == 0) return run_prec<0>(stream, p, grid, vm, ly, ep, sa);
  if (prec == 1) return run_prec<1>(stream, p, grid, vm, ly, ep, sa);
  if (prec == 2) return run_prec<2>(stream, p, grid, vm, ly, ep, sa);
  return RAW_PREC_NOT_BUILT;
}

// Peer configurations (other builds of this file, one per gg_ops.CFGS row): their vmaxrl_sac_gg_raw, set by
// gg_ops.setup through vmaxrl_sac_gg_set_peer.
typedef int (*RawFn)(cudaStream_t, const float* const*, const long long*, float* const*, const long long*,
                     long long, const int64_t*, long long, int64_t, int64_t, int64_t, int64_t, int64_t, float,
                     const Kill*);
constexpr int MAXPEER = 256;
RawFn g_peer[MAXPEER] = {};

// alt: pairs (L, cfg); the call runs on configuration cfg when its lane count is L (gg_ops.SITE_CFG_L: every
// such pick gives the same values as this configuration on the site), else on this one.
ffi::Error GG(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
              ffi::Span<const int64_t> desc, int64_t layout, int64_t epi, int64_t prec, int64_t sumg,
              int64_t nargs, int64_t nrets, int64_t lane0, int64_t bsz, ffi::Span<const int64_t> alt,
              int64_t nkill, int64_t kmode, float lsmax) {
  constexpr int MAXB = 40;
  const float* ap[MAXB];
  long long as_[MAXB];
  float* rp[MAXB];
  long long rs[MAXB];
  if (nargs > MAXB || nrets > MAXB || nargs < 1 || lane0 < 1)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: buffer count");
  long long L = 0;
  for (int i = 0; i < nargs; ++i) {
    auto b = args.get<ffi::AnyBuffer>(i);
    if (!b.has_value()) return b.error();
    if (i == 0) L = (long long)b->element_count() / lane0;
    if (L < 1) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: lane count");
    ap[i] = static_cast<const float*>(b->untyped_data());
    as_[i] = (long long)b->element_count() / L;
  }
  for (int i = 0; i < nrets; ++i) {
    auto r = rets.get<ffi::AnyBuffer>(i);
    if (!r.has_value()) return r.error();
    rp[i] = static_cast<float*>((*r)->untyped_data());
    rs[i] = (long long)(*r)->element_count() / L;
  }
  // nkill dead buffers after the nargs operands (float32, checked in gg_ops.gg), whole buffers
  Kill kl{};
  if (nkill < 0 || nkill > MAXKILL || (long long)args.size() != nargs + nkill)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: kill count");
  kl.nkill = (int)nkill; kl.kmode = (int)kmode;
  for (int k = 0; k < (int)nkill; ++k) {
    auto b = args.get<ffi::AnyBuffer>(nargs + k);
    if (!b.has_value()) return b.error();
    const uintptr_t lo = reinterpret_cast<uintptr_t>(b->untyped_data()), hi = lo + 4u * (uintptr_t)b->element_count();
    const uintptr_t a0 = (lo + 127u) & ~(uintptr_t)127u, a1 = hi & ~(uintptr_t)127u;
    kl.kl[k] = a0;
    kl.kn0[k + 1] = kl.kn0[k] + (a1 > a0 ? (long long)((a1 - a0) / 128u) : 0);
  }
  RawFn fn = nullptr;
  for (size_t k = 0; k + 1 < alt.size(); k += 2)
    if (alt[k] == L) {
      const int64_t c = alt[k + 1];
      if (c < 0 || c >= MAXPEER || !g_peer[c])
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: alt configuration not set");
      fn = g_peer[c];
      break;
    }
  const int e = fn ? fn(stream, ap, as_, rp, rs, L, desc.begin(), (long long)desc.size(), layout, epi, prec, sumg,
                        bsz, lsmax, &kl)
                   : run_raw(stream, ap, as_, rp, rs, L, desc.begin(), (long long)desc.size(), layout, epi, prec,
                             sumg, bsz, lsmax, &kl);
  if (e == RAW_BAD_DESC) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: desc size");
  if (e == RAW_BAD_KILL) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: kill list on this call");
  if (e == RAW_BAD_SPLIT) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: split group not supported");
  if (e == RAW_PREC_NOT_BUILT)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_gg: precision not built into this library");
  if (e != 0)
    return ffi::Error(ffi::ErrorCode::kInternal, std::string("vmaxrl_sac_gg: ") + cudaGetErrorString((cudaError_t)e));
  return ffi::Error::Success();
}

// The layout / epilogue pairs dispatch() launches.
inline int init_all() {
  cudaError_t e = optin<false, false, EPI_STORE>();
  if (e == cudaSuccess) e = optin<false, false, EPI_RELU>();
  if (e == cudaSuccess) e = optin<false, false, EPI_QPART>();
  if (e == cudaSuccess) e = optin<false, true, EPI_STORE>();
  if (e == cudaSuccess) e = optin<false, true, EPI_MASK>();
  if (e == cudaSuccess) e = optin<false, true, EPI_AHEAD>();
  if (e == cudaSuccess) e = optin<true, false, EPI_STORE>();
  if (e == cudaSuccess) e = optin_split<false, false, EPI_RELU, 1>();
  if (e == cudaSuccess) e = optin_split<true, false, EPI_STORE, 2>();
  return (int)e;
}

}  // namespace vmaxrl_sac_gg

// Opt every kernel of this configuration whose ring exceeds 48 KB into its dynamic shared memory size on the
// current device.  Returns a cudaError_t (0 = success).
extern "C" int vmaxrl_sac_gg_init() { return vmaxrl_sac_gg::init_all(); }
// The precisions compiled into this library (bit p = PREC p).
extern "C" int vmaxrl_sac_gg_precs() { return vmaxrl_sac_gg::PRECS; }
extern "C" int vmaxrl_sac_gg_raw(cudaStream_t stream, const float* const* ap, const long long* as_, float* const* rp,
                                 const long long* rs, long long L, const int64_t* desc, long long ndesc,
                                 int64_t layout, int64_t epi, int64_t prec, int64_t sumg, int64_t bsz, float lsmax,
                                 const vmaxrl_sac_gg::Kill* kp) {
  return vmaxrl_sac_gg::run_raw(stream, ap, as_, rp, rs, L, desc, ndesc, layout, epi, prec, sumg, bsz, lsmax, kp);
}
extern "C" int vmaxrl_sac_gg_set_peer(int cfg, void* fn) {
  if (cfg < 0 || cfg >= vmaxrl_sac_gg::MAXPEER) return 1;
  vmaxrl_sac_gg::g_peer[cfg] = reinterpret_cast<vmaxrl_sac_gg::RawFn>(fn);
  return 0;
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(VmaxrlSacGG, vmaxrl_sac_gg::GG,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<ffi::Span<const int64_t>>("desc")
                                  .Attr<int64_t>("layout")
                                  .Attr<int64_t>("epi")
                                  .Attr<int64_t>("prec")
                                  .Attr<int64_t>("sumg")
                                  .Attr<int64_t>("nargs")
                                  .Attr<int64_t>("nrets")
                                  .Attr<int64_t>("lane0")
                                  .Attr<int64_t>("bsz")
                                  .Attr<ffi::Span<const int64_t>>("alt")
                                  .Attr<int64_t>("nkill")
                                  .Attr<int64_t>("kmode")
                                  .Attr<float>("lsmax"),
                              {ffi::Traits::kCmdBufferCompatible});
