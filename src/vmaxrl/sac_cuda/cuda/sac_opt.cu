// sac_opt.cu -- optax chain(clip_by_global_norm(max_norm), adam(lr)) + apply_updates (+ the Polyak target
// update) over every leaf of one parameter tree, every lane, in TWO launches behind the jax FFI (one call).
//
// Statements reproduced (per element, float32), in the form XLA's fused code computes them (no fma; every
// division div.full.f32, every sqrt sqrt.approx.f32, and the algebraic simplifier's (a / b) / c -> a / (b * c)
// applied to the Adam step):
//   gn   = sqrt(sum over leaves (in tree order) of sum(g*g))        (sac_norm partials, see below)
//   g'   = gn < maxn ? g : (g / gn) * maxn
//   m'   = c1 * g' + b1 * m                       c1 = f32(1 - b1)
//   v'   = c2 * (g' * g') + b2 * v                c2 = f32(1 - b2)
//   u    = m' / (bc1 * (sqrt(v' / bc2) + eps))    bc1, bc2 = 1 - b ** count_inc
//   p'   = p + nlr * u                            nlr = f32(-lr)
//   t'   = ct * t + tau * p'                      ct = f32(1 - tau)            (optional)
// count_inc = optax's safe_increment(count) (count < INT_MAX ? count + 1 : INT_MAX), written by sac_norm into
// the count in place (aliased by the caller); bc1, bc2 = 1 - b ** float(count_inc) as XLA computes optax's
// bias correction (s32 -> f32 round to nearest, libdevice powf, subtract).  Every operation rounds separately
// (__fmul_rn / __fadd_rn: no contraction).
// Global norm: per lane, every leaf is cut into chunks of CHN elements; block (chunk, lane) of sac_norm writes
// its chunk's sum of squares (fixed thread order, fixed shuffle / shared tree) into part[lane][chunk]; every
// warp of sac_adam folds its lane's partials (lane l of the warp: chunks l, l + 32, ... in order, then an xor
// butterfly).  XLA's per-leaf reduction order differs (the norm only scales the clipped case).
// Deterministic: no atomics; lanes never read each other.
#include <cstdint>
#include <cstring>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace vmaxrl_sac_opt {

constexpr int MAXLEAF = 16, NT = 256, MAXCH = 256, MAXKILL = 16;

struct Leaf {
  const float* g; const float* p; const float* m; const float* v; const float* t;
  float* po; float* mo; float* vo; float* to;
  float* cp;  // also store p' here (leaves of one element per lane only; memory [copy][lane])
  long long n;
  int v4;
};

struct Params {
  Leaf lf[MAXLEAF];
  int nleaf;
  int cn0[MAXLEAF + 1];  // norm chunks: prefix over leaves
  int ca0[MAXLEAF + 1];  // adam chunks: prefix over leaves
  int chn, cha;          // chunk sizes (elements, multiples of 4 * NT)
  const int* cin; int* cnt;  // per lane Adam count in, count_inc out
  float* part;           // [L, cn0[nleaf]]
  float maxn, c1, b1, c2, b2, eps, nlr, ct, tau;
  int has_t;
  int nkill;                            // dead buffers to drop from L2 (operands after the leaves)
  int kat;                              // 0 the norm kernel drops them first, 1 the adam kernel
  uintptr_t kl[MAXKILL];                // first whole 128-byte line of each
  long long kn0[MAXKILL + 1];           // prefix over their whole-line counts
  const float* ax[3]; float* ao[2];     // aux: per lane sum(lp), sum(d0^2), sum(d1^2) in; entropy, c_loss out
  float ce, cc;                         // the scalings XLA folds them with (1/B into the negate form, 0.5/B)
  // aux 2: the SAC temperature's own optax adam(lr) step, per lane: in d(loss)/d(alpha) (the sum XLA forms),
  // log_alpha, mu, nu, count; out log_alpha', mu', nu', count_inc, and the info alpha = exp(log_alpha')
  const float* fg; const float* fla; const float* fmu; const float* fnu; const int* fc;
  float* flao; float* fmuo; float* fnuo; int* fco; float* falo;
};

__device__ __forceinline__ int find_leaf(const int* pre, int n, int b) {
  int i = 0;
  while (i + 1 < n && b >= pre[i + 1]) ++i;
  return i;
}

__device__ __forceinline__ float block_sum(float x, float* sh) {
  for (int o = 16; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sh[w] = x;
  __syncthreads();
  if (w == 0) {
    x = l < NT / 32 ? sh[l] : 0.f;
    for (int o = 16; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
  }
  return x;
}

// discard.global.L2 on every whole 128-byte line of the kill buffers, spread over all threads of the norm grid
// (kat 0) or the adam grid (kat 1).  The caller passes only buffers whose every reader precedes this call (data
// dependence through the gradients); no value read or written by any kernel changes.
__device__ __forceinline__ void discard_kill(const Params& p) {
  const long long nl = p.kn0[p.nkill];
  const long long t0 =
      (((long long)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * NT + threadIdx.x;
  const long long st = (long long)gridDim.x * gridDim.y * gridDim.z * NT;
  int k = 0;
  for (long long i = t0; i < nl; i += st) {
    while (i >= p.kn0[k + 1]) ++k;
    const uintptr_t a = p.kl[k] + 128u * (uintptr_t)(i - p.kn0[k]);
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
  }
}

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sqrt_approx(float a) {
  float r;
  asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ __forceinline__ void adam1(const Params& p, float gs, bool clip, float bc1, float bc2, float g,
                                      float pp, float m, float v, float t, float& po, float& mo, float& vo,
                                      float& to) {
  const float gg = clip ? g : __fmul_rn(div_full(g, gs), p.maxn);
  const float m2 = __fadd_rn(__fmul_rn(p.c1, gg), __fmul_rn(p.b1, m));
  const float gq = __fmul_rn(gg, gg);
  const float v2 = __fadd_rn(__fmul_rn(p.c2, gq), __fmul_rn(p.b2, v));
  const float u = div_full(m2, __fmul_rn(bc1, __fadd_rn(sqrt_approx(div_full(v2, bc2)), p.eps)));
  const float p2 = __fadd_rn(pp, __fmul_rn(p.nlr, u));
  if (p.has_t) to = __fadd_rn(__fmul_rn(p.ct, t), __fmul_rn(p.tau, p2));
  po = p2; mo = m2; vo = v2;
}

// The temperature step of the SAC update, the statements of XLA's fusion of
//   g = d/dla -mean(exp(la) * (lp + te)) = gsum * exp(la);  optax adam(lr).update;  apply_updates;  exp(la')
// (exp, the count's safe_increment, 1 - b ** f32(count_inc) by powf, then adam1's forms unclipped), with the
// critic call's own constants (the temperature's optimizer is adam(lr) with the same lr, b1, b2, eps).  Read
// and written by thread 0 of block (0, lane) only; operands aliased to the results in place.
__device__ void alpha_adam(const Params& p, int lane) {
  const float la = p.fla[lane];
  const int c = p.fc[lane];
  const int ci = c < 2147483647 ? c + 1 : 2147483647;
  const float cf = __int2float_rn(ci);
  const float bc1 = __fsub_rn(1.f, powf(p.b1, cf)), bc2 = __fsub_rn(1.f, powf(p.b2, cf));
  float po, mo, vo, to;
  adam1(p, 1.f, true, bc1, bc2, __fmul_rn(p.fg[lane], expf(la)), la, p.fmu[lane], p.fnu[lane], 0.f, po, mo, vo, to);
  p.flao[lane] = po; p.fmuo[lane] = mo; p.fnuo[lane] = vo; p.fco[lane] = ci;
  p.falo[lane] = expf(po);
}

// Block (0, lane) also writes the lane's count_inc (nothing in this kernel reads it; cnt aliases cin, sac_adam
// reads it after).  AUX >= 1: block (0, lane) also writes the lane's SAC info entropy = -(sum(lp) * ce) and
// c_loss = (sum(d0^2) + sum(d1^2)) * cc, the forms of XLA's own kernels for them (B a power of two).
// AUX 2: and the temperature's Adam step (alpha_adam; nothing else in either kernel reads its values).
template <int AUX>
__global__ void __launch_bounds__(NT) sac_norm(const __grid_constant__ Params p) {
  __shared__ float sh[NT / 32];
  if (p.nkill && !p.kat) discard_kill(p);
  const int lane = blockIdx.y, b = blockIdx.x;
  if (b == 0 && threadIdx.x == 0) {
    const int c = p.cin[lane];
    p.cnt[lane] = c < 2147483647 ? c + 1 : 2147483647;
    if constexpr (AUX >= 1) {
      p.ao[0][lane] = -__fmul_rn(p.ax[0][lane], p.ce);
      p.ao[1][lane] = __fmul_rn(__fadd_rn(p.ax[1][lane], p.ax[2][lane]), p.cc);
      if constexpr (AUX == 2) alpha_adam(p, lane);
    }
  }
  const int li = find_leaf(p.cn0, p.nleaf, b);
  const Leaf& L = p.lf[li];
  const long long s = (long long)(b - p.cn0[li]) * p.chn;
  const long long e = s + p.chn < L.n ? s + p.chn : L.n;
  const float* g = L.g + lane * L.n;
  float acc = 0.f;
  if (L.v4) {
    for (long long i = s + 4 * threadIdx.x; i < e; i += 4 * NT) {
      const float4 x = *reinterpret_cast<const float4*>(g + i);
      acc = __fadd_rn(acc, __fadd_rn(__fadd_rn(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)),
                                     __fadd_rn(__fmul_rn(x.z, x.z), __fmul_rn(x.w, x.w))));
    }
  } else {
    for (long long i = s + threadIdx.x; i < e; i += NT) acc = __fadd_rn(acc, __fmul_rn(g[i], g[i]));
  }
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) p.part[(long long)lane * p.cn0[p.nleaf] + b] = acc;
}

// The lane's global norm, folded by every warp redundantly (no shared memory, no barrier): lane l of the warp
// sums partials l, l + 32, ... in order, then an xor butterfly; float addition is commutative, so every lane of
// every warp ends with the same value.
__device__ __forceinline__ float lane_norm(const Params& p, int lane) {
  const int nc = p.cn0[p.nleaf];
  const float* part = p.part + (long long)lane * nc;
  float x = 0.f;
  for (int k = threadIdx.x & 31; k < nc; k += 32) x = __fadd_rn(x, part[k]);
  for (int o = 16; o > 0; o >>= 1) x = __fadd_rn(x, __shfl_xor_sync(0xffffffffu, x, o));
  return sqrt_approx(x);
}

// The lane's bias corrections 1 - b ** float(count_inc).
__device__ __forceinline__ void lane_bc(const Params& p, int lane, float& bc1, float& bc2) {
  const float c = __int2float_rn(p.cnt[lane]);
  bc1 = __fsub_rn(1.f, powf(p.b1, c));
  bc2 = __fsub_rn(1.f, powf(p.b2, c));
}

__device__ __forceinline__ float4 ld4(const float* q) { return *reinterpret_cast<const float4*>(q); }
__device__ __forceinline__ void st4(float* q, float4 x) { *reinterpret_cast<float4*>(q) = x; }

__device__ __forceinline__ void step4(const Params& p, const Leaf& L, long long j, float gs, bool clip, float bc1,
                                      float bc2, float4 g, float4 q, float4 m, float4 v, float4 t) {
  float4 qo, mo, vo, to;
  adam1(p, gs, clip, bc1, bc2, g.x, q.x, m.x, v.x, t.x, qo.x, mo.x, vo.x, to.x);
  adam1(p, gs, clip, bc1, bc2, g.y, q.y, m.y, v.y, t.y, qo.y, mo.y, vo.y, to.y);
  adam1(p, gs, clip, bc1, bc2, g.z, q.z, m.z, v.z, t.z, qo.z, mo.z, vo.z, to.z);
  adam1(p, gs, clip, bc1, bc2, g.w, q.w, m.w, v.w, t.w, qo.w, mo.w, vo.w, to.w);
  st4(L.po + j, qo); st4(L.mo + j, mo); st4(L.vo + j, vo);
  if (p.has_t) st4(L.to + j, to);
}

// After the block's last use of g, a barrier, then discard.global.L2 on every 128-byte line of g that lies
// wholly inside this block's element range of a leaf of at least DGMIN elements per lane (the weight
// gradients).  g is dead after this kernel (written by the weight-gradient GEMM, read by sac_norm and here
// only), so its dirty lines need no write-back.  No value read or written changes.
constexpr long long DGMIN = 4096;
__device__ __forceinline__ void discard_g(const Leaf& L, long long o, long long s, long long e) {
  if (L.n < DGMIN) return;
  __syncthreads();
  const uintptr_t lo = reinterpret_cast<uintptr_t>(L.g + o + s), hi = reinterpret_cast<uintptr_t>(L.g + o + e);
  const uintptr_t a0 = (lo + 127u) & ~(uintptr_t)127u;
  for (uintptr_t a = a0 + 128u * threadIdx.x; a + 128u <= hi; a += 128u * NT)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(a) : "memory");
}

// Block (chunk, lane): CHA elements of one leaf.  The first float4 step's loads are issued before the norm
// fold, then a plain loop; leaves that are not 16-byte aligned (or of a size not a multiple of 4) take the
// scalar loop.
__global__ void __launch_bounds__(NT) sac_adam(const __grid_constant__ Params p) {
  if (p.nkill && p.kat) discard_kill(p);
  const int lane = blockIdx.y, b = blockIdx.x;
  const int li = find_leaf(p.ca0, p.nleaf, b);
  const Leaf& L = p.lf[li];
  const long long s = (long long)(b - p.ca0[li]) * p.cha;
  const long long e = s + p.cha < L.n ? s + p.cha : L.n;
  const long long o = lane * L.n;
  const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
  constexpr int ST = 4 * NT;
  if (L.v4) {
    const long long i0 = s + 4 * threadIdx.x;
    const bool pre = i0 < e;
    float4 g0 = z, q0 = z, m0 = z, v0 = z, t0 = z;
    if (pre) {
      const long long j = o + i0;
      g0 = ld4(L.g + j); q0 = ld4(L.p + j); m0 = ld4(L.m + j); v0 = ld4(L.v + j);
      if (p.has_t) t0 = ld4(L.t + j);
    }
    const float gs = lane_norm(p, lane);
    const bool clip = gs < p.maxn;  // optax's trigger: keep g as is
    float bc1, bc2;
    lane_bc(p, lane, bc1, bc2);
    if (pre) step4(p, L, o + i0, gs, clip, bc1, bc2, g0, q0, m0, v0, t0);
    for (long long i = i0 + ST; i < e; i += ST) {
      const long long j = o + i;
      step4(p, L, j, gs, clip, bc1, bc2, ld4(L.g + j), ld4(L.p + j), ld4(L.m + j), ld4(L.v + j),
            p.has_t ? ld4(L.t + j) : z);
    }
  } else {
    const float gs = lane_norm(p, lane);
    const bool clip = gs < p.maxn;
    float bc1, bc2;
    lane_bc(p, lane, bc1, bc2);
    for (long long i = s + threadIdx.x; i < e; i += NT) {
      float t = p.has_t ? L.t[o + i] : 0.f, qo, mo, vo, to;
      adam1(p, gs, clip, bc1, bc2, L.g[o + i], L.p[o + i], L.m[o + i], L.v[o + i], t, qo, mo, vo, to);
      L.po[o + i] = qo; L.mo[o + i] = mo; L.vo[o + i] = vo;
      if (p.has_t) L.to[o + i] = to;
      if (L.cp) L.cp[o + i] = qo;
    }
  }
  discard_g(L, o, s, e);
}

inline bool al16(const void* q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; }

// Args: 0 the s32 Adam count per lane, whose count_inc is ret nr * nleaf + 1 (aliased to it by the caller); then
// per leaf g, p, m, v (, t); then (aux >= 1) three f32 per lane: sum(lp), sum(d0^2), sum(d1^2); then (aux 2) five
// more per lane: gsum, log_alpha, mu, nu (f32) and count (s32); then nkill dead buffers.
// Rets: per leaf p', m', v' (, t'); part [nchunks] per lane (the norm partials, scratch); count_inc (s32 per lane);
// (cpm) the copies; (aux >= 1) entropy, c_loss; (aux 2) log_alpha', count_inc, mu', nu', alpha (count_inc s32,
// the others f32).
// sizes: per-lane element count per leaf.  cpm (leaf bitmask): the new p of each marked leaf (one element per
// lane, so the scalar path) is also stored into the copies ret, f32 [L, popcount(cpm)] with the lanes minor
// (memory [copy][lane]), in leaf order.  cst: maxn, c1, b1, c2, b2, eps, nlr, ct, tau (, ce, cc with aux), each
// as the float32 bit pattern in an int64.
ffi::Error Opt(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets,
               ffi::Span<const int64_t> sizes, ffi::Span<const int64_t> cst, int64_t has_t, int64_t chn,
               int64_t cha, int64_t nkill, int64_t kat, int64_t cpm, int64_t aux) {
  const int nl = (int)sizes.size();
  const int na = has_t ? 5 : 4, nr = has_t ? 4 : 3;
  const int nax = aux ? 1 : 0, alf = aux == 2 ? 1 : 0;
  if (nl < 1 || nl > MAXLEAF || nkill < 0 || nkill > MAXKILL || (int)args.size() != 1 + na * nl + 3 * nax + 5 * alf + nkill ||
      (int)rets.size() != nr * nl + 2 + (cpm ? 1 : 0) + 2 * nax + 5 * alf ||
      cpm < 0 || cpm >= (1ll << nl) || aux < 0 || aux > 2 ||
      cst.size() != 9 + 2 * (size_t)nax || chn < 4 * NT || chn % (4 * NT) || cha < 4 * NT || cha % (4 * NT))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: arity / attrs");
  auto a0 = args.get<ffi::AnyBuffer>(0);
  if (!a0.has_value()) return a0.error();
  if (a0->element_type() != ffi::DataType::S32)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: the Adam count must be s32");
  Params p{};
  const long long L = (long long)a0->element_count();
  if (L < 1) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: count shape");
  {
    auto rc = rets.get<ffi::AnyBuffer>(nr * nl + 1);
    if (!rc.has_value()) return rc.error();
    if ((*rc)->element_type() != ffi::DataType::S32 || (long long)(*rc)->element_count() != L)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: count_inc shape");
    p.cin = static_cast<const int*>(a0->untyped_data()); p.cnt = static_cast<int*>((*rc)->untyped_data());
  }
  p.nleaf = nl; p.has_t = (int)has_t; p.chn = (int)chn; p.cha = (int)cha;
  float cf[11];
  for (int i = 0; i < (int)cst.size(); ++i) {
    const uint32_t u = (uint32_t)cst[i];
    std::memcpy(&cf[i], &u, 4);
  }
  p.maxn = cf[0]; p.c1 = cf[1]; p.b1 = cf[2]; p.c2 = cf[3]; p.b2 = cf[4]; p.eps = cf[5];
  p.nlr = cf[6]; p.ct = cf[7]; p.tau = cf[8];
  if (aux) {
    p.ce = cf[9]; p.cc = cf[10];
    for (int k = 0; k < 3; ++k) {
      auto b = args.get<ffi::AnyBuffer>(1 + na * nl + k);
      if (!b.has_value()) return b.error();
      if (b->element_type() != ffi::DataType::F32 || (long long)b->element_count() != L)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: aux in shape");
      p.ax[k] = static_cast<const float*>(b->untyped_data());
    }
    for (int k = 0; k < 2; ++k) {
      auto r = rets.get<ffi::AnyBuffer>((int)rets.size() - 2 - 5 * alf + k);
      if (!r.has_value()) return r.error();
      if ((*r)->element_type() != ffi::DataType::F32 || (long long)(*r)->element_count() != L)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: aux out shape");
      p.ao[k] = static_cast<float*>((*r)->untyped_data());
    }
  }
  if (alf) {
    const void* fi[5];
    void* fo[5];
    for (int k = 0; k < 5; ++k) {
      auto b = args.get<ffi::AnyBuffer>(1 + na * nl + 3 + k);
      auto r = rets.get<ffi::AnyBuffer>((int)rets.size() - 5 + k);
      if (!b.has_value()) return b.error();
      if (!r.has_value()) return r.error();
      const ffi::DataType wi = k == 4 ? ffi::DataType::S32 : ffi::DataType::F32;
      const ffi::DataType wo = k == 1 ? ffi::DataType::S32 : ffi::DataType::F32;
      if (b->element_type() != wi || (*r)->element_type() != wo || (long long)b->element_count() != L ||
          (long long)(*r)->element_count() != L)
        return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: temperature step shape");
      fi[k] = b->untyped_data();
      fo[k] = (*r)->untyped_data();
    }
    p.fg = static_cast<const float*>(fi[0]); p.fla = static_cast<const float*>(fi[1]);
    p.fmu = static_cast<const float*>(fi[2]); p.fnu = static_cast<const float*>(fi[3]);
    p.fc = static_cast<const int*>(fi[4]);
    p.flao = static_cast<float*>(fo[0]); p.fco = static_cast<int*>(fo[1]); p.fmuo = static_cast<float*>(fo[2]);
    p.fnuo = static_cast<float*>(fo[3]); p.falo = static_cast<float*>(fo[4]);
  }
  p.cn0[0] = 0; p.ca0[0] = 0;
  for (int i = 0; i < nl; ++i) {
    Leaf& f = p.lf[i];
    f.n = sizes[i];
    const float* in[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    float* out[4] = {nullptr, nullptr, nullptr, nullptr};
    bool ok = f.n > 0;
    for (int k = 0; k < na; ++k) {
      auto b = args.get<ffi::AnyBuffer>(1 + i * na + k);
      if (!b.has_value()) return b.error();
      if ((long long)b->element_count() != L * f.n) ok = false;
      in[k] = static_cast<const float*>(b->untyped_data());
    }
    for (int k = 0; k < nr; ++k) {
      auto r = rets.get<ffi::AnyBuffer>(i * nr + k);
      if (!r.has_value()) return r.error();
      if ((long long)(*r)->element_count() != L * f.n) ok = false;
      out[k] = static_cast<float*>((*r)->untyped_data());
    }
    if (!ok) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: leaf size");
    f.g = in[0]; f.p = in[1]; f.m = in[2]; f.v = in[3]; f.t = in[4];
    f.po = out[0]; f.mo = out[1]; f.vo = out[2]; f.to = out[3];
    bool v4 = f.n % 4 == 0;
    for (int k = 0; k < na; ++k) v4 = v4 && al16(in[k]);
    for (int k = 0; k < nr; ++k) v4 = v4 && al16(out[k]);
    f.v4 = v4 ? 1 : 0;
    p.cn0[i + 1] = p.cn0[i] + (int)((f.n + chn - 1) / chn);
    p.ca0[i + 1] = p.ca0[i] + (int)((f.n + cha - 1) / cha);
  }
  if (cpm) {
    auto rc = rets.get<ffi::AnyBuffer>(nr * nl + 2);
    if (!rc.has_value()) return rc.error();
    float* cp = static_cast<float*>((*rc)->untyped_data());
    long long nc = 0;
    for (int i = 0; i < nl; ++i)
      if ((cpm >> i) & 1) {
        if (p.lf[i].n != 1 || p.lf[i].v4)
          return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: copy leaf size");
        p.lf[i].cp = cp + nc * L;
        ++nc;
      }
    if ((*rc)->element_type() != ffi::DataType::F32 || (long long)(*rc)->element_count() != L * nc)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: copy shape");
  }
  p.nkill = (int)nkill; p.kat = kat ? 1 : 0; p.kn0[0] = 0;
  for (int k = 0; k < (int)nkill; ++k) {
    auto b = args.get<ffi::AnyBuffer>(1 + na * nl + 3 * nax + 5 * alf + k);
    if (!b.has_value()) return b.error();
    // float32 only (checked in opt_ops.clip_adam)
    const uintptr_t lo = reinterpret_cast<uintptr_t>(b->untyped_data()), hi = lo + 4u * (uintptr_t)b->element_count();
    const uintptr_t k0 = (lo + 127u) & ~(uintptr_t)127u, k1 = hi & ~(uintptr_t)127u;
    p.kl[k] = k0;
    p.kn0[k + 1] = p.kn0[k] + (k1 > k0 ? (long long)((k1 - k0) / 128u) : 0);
  }
  if (p.cn0[nl] > MAXCH) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: too many norm chunks");
  auto pr = rets.get<ffi::AnyBuffer>(nr * nl);
  if (!pr.has_value()) return pr.error();
  if ((long long)(*pr)->element_count() != L * p.cn0[nl])
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_opt: part size");
  p.part = static_cast<float*>((*pr)->untyped_data());
  const dim3 gn(p.cn0[nl], (unsigned)L);
  if (aux == 2) sac_norm<2><<<gn, NT, 0, stream>>>(p);
  else if (aux) sac_norm<1><<<gn, NT, 0, stream>>>(p);
  else sac_norm<0><<<gn, NT, 0, stream>>>(p);
  cudaError_t e = cudaGetLastError();
  if (e == cudaSuccess) {
    sac_adam<<<dim3((unsigned)p.ca0[nl], (unsigned)L), NT, 0, stream>>>(p);
    e = cudaGetLastError();
  }
  if (e != cudaSuccess)
    return ffi::Error(ffi::ErrorCode::kInternal, std::string("vmaxrl_sac_opt: ") + cudaGetErrorString(e));
  return ffi::Error::Success();
}

}  // namespace vmaxrl_sac_opt

XLA_FFI_DEFINE_HANDLER_SYMBOL(VmaxrlSacOpt, vmaxrl_sac_opt::Opt,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<ffi::Span<const int64_t>>("sizes")
                                  .Attr<ffi::Span<const int64_t>>("cst")
                                  .Attr<int64_t>("has_t")
                                  .Attr<int64_t>("chn")
                                  .Attr<int64_t>("cha")
                                  .Attr<int64_t>("nkill")
                                  .Attr<int64_t>("kat")
                                  .Attr<int64_t>("cpm")
                                  .Attr<int64_t>("aux"),
                              {ffi::Traits::kCmdBufferCompatible});
