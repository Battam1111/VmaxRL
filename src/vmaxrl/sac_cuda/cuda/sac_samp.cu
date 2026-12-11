// sac_samp.cu -- the replay sampling at the top of the SAC update in ONE FFI call behind the jax FFI: the key
// split, randint, the row gathers of obs / action / reward / next_obs / done and the two uniform draws under
// jax.random.normal (otherwise about ten small XLA kernels between two updates).
//
// Statements reproduced (raw uint32[2] threefry keys, jax_threefry_partitionable False), per lane:
//   rng, ks, kt, ka = jax.random.split(key, 4)        threefry(key, iota(8)): x0 = 0..3, x1 = 4..7;
//                                                     rng = (o0[0], o0[1]), ks = (o0[2], o0[3]),
//                                                     kt = (o1[0], o1[1]), ka = (o1[2], o1[3])
//   k1, k2 = split(ks)                                threefry(ks, iota(4)): k1 = (o0[0], o0[1]), k2 = (o1[0], o1[1])
//   hi, lo = random_bits(k1, 32, (B,)), (k2, ...)     threefry(k, iota(B)) on the halves of iota(B) (odd: one 0
//                                                     appended): element e < h from o0 of pair e, else o1 of pair e - h
//   span = size <= 0 ? 1 : u32(size); mult = (65536 % span) * (65536 % span) % span   (uint32, wrapping)
//   idx = ((hi % span) * mult + lo % span) % span      (uint32, wrapping), as int32
//   rows: obs[idx], action[idx], reward[idx], next_obs[idx], done[idx] (exact copies; idx clamped to the capacity
//   as XLA's gather clamps, never active since idx < size <= capacity)
//   u = max(lo_u, (bitcast((bits >> 9) | 0x3F800000) - 1) * 2 + lo_u), lo_u = nextafter(-1, 0), bits = random_bits(kt or
//   ka, 32, (B, A)): the uniform of jax.random.normal; every step is exact (no rounding), so contraction cannot
//   change it.  sqrt(2) * erf_inv(u) stays in jax (XLA fuses it into its consumer).
// Launch 1, block (j, lane): pairs [j * pp, (j + 1) * pp) of the B / 2 index pairs (rows p and p + h of each), and
// its share of the uniform pairs.  Every block derives the keys itself (two threefry rounds of four and two pairs).
// Launch 2 (sac_samp_key, one thread per lane, after launch 1 on the same stream, so after every block has read
// rng): writes rng' over rng in place (the caller aliases rng to rng'), and grad_step + 1 over grad_step, and the
// optional per-lane extras below.  No atomics.
#include <cstdint>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace vmaxrl_sac_samp {

constexpr int NT = 128;
constexpr int MAXR = NT;  // one thread per row in the bit and index phases
constexpr int US = 8;     // loads in flight per thread in the gather loop

struct Params {
  const uint32_t* rng;
  const int32_t* size;
  const float *obs, *act, *rew, *nobs, *done;
  float *obs_o, *act_o, *rew_o, *nobs_o, *done_o, *u1, *u2;
  long long N;  // capacity
  int O, A, B, nblk, pp;
};

__device__ __forceinline__ uint32_t rotl(uint32_t v, int r) { return (v << r) | (v >> (32 - r)); }

#define VMAXRL_TF_ROUND(r) x0 += x1; x1 = rotl(x1, r); x1 ^= x0;

// threefry2x32 (20 rounds) of the counter pair (x0, x1) under key (k0, k1)
__device__ __forceinline__ void tf(uint32_t k0, uint32_t k1, uint32_t x0, uint32_t x1, uint32_t& o0, uint32_t& o1) {
  const uint32_t k2 = k0 ^ k1 ^ 0x1BD11BDAu;
  x0 += k0; x1 += k1;
  VMAXRL_TF_ROUND(13) VMAXRL_TF_ROUND(15) VMAXRL_TF_ROUND(26) VMAXRL_TF_ROUND(6)
  x0 += k1; x1 += k2 + 1u;
  VMAXRL_TF_ROUND(17) VMAXRL_TF_ROUND(29) VMAXRL_TF_ROUND(16) VMAXRL_TF_ROUND(24)
  x0 += k2; x1 += k0 + 2u;
  VMAXRL_TF_ROUND(13) VMAXRL_TF_ROUND(15) VMAXRL_TF_ROUND(26) VMAXRL_TF_ROUND(6)
  x0 += k0; x1 += k1 + 3u;
  VMAXRL_TF_ROUND(17) VMAXRL_TF_ROUND(29) VMAXRL_TF_ROUND(16) VMAXRL_TF_ROUND(24)
  x0 += k1; x1 += k2 + 4u;
  VMAXRL_TF_ROUND(13) VMAXRL_TF_ROUND(15) VMAXRL_TF_ROUND(26) VMAXRL_TF_ROUND(6)
  x0 += k2; x1 += k0 + 5u;
  o0 = x0; o1 = x1;
}
#undef VMAXRL_TF_ROUND

// Per-lane copies of the key launch: the q heads' layer-2 biases of the first critic forward (one value per lane
// each), stacked into one result [L, n] with the lanes minor (memory [n][L], the layout the consumer fusion wants).
struct Copies {
  const float* in[8];
  float* out;
  int n;
};

// rng' = (o0 of counts (0, 4), o0 of (1, 5)) in place; grad_step + 1 in place (two's complement wrap, as XLA's
// s32 add); with la, alpha = exp(log_alpha) (libdevice expf, as XLA's exp); the copies.
__global__ void sac_samp_key(uint32_t* rng, int32_t* gs, Copies cp, const float* la, float* al, int L) {
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= L) return;
  gs[lane] = (int32_t)((uint32_t)gs[lane] + 1u);
  if (la) al[lane] = expf(la[lane]);
  for (int g = 0; g < cp.n; ++g) cp.out[(long long)g * L + lane] = cp.in[g][lane];
  const uint32_t r0 = rng[2 * lane], r1 = rng[2 * lane + 1];
  uint32_t a0, a1, b0, b1;
  tf(r0, r1, 0u, 4u, a0, a1);
  tf(r0, r1, 1u, 5u, b0, b1);
  rng[2 * lane] = a0; rng[2 * lane + 1] = b0;
}

// pair p of random_bits(key, 32, (n,)): counts x0 = p, x1 = p + h (0 for the padding of an odd n)
__device__ __forceinline__ void bits_pair(uint32_t k0, uint32_t k1, int p, int n, uint32_t& o0, uint32_t& o1) {
  const int h = (n + 1) / 2;
  tf(k0, k1, (uint32_t)p, p + h < n ? (uint32_t)(p + h) : 0u, o0, o1);
}

__device__ __forceinline__ float unif(uint32_t b) {
  const float lo = -0.99999994f;
  const float f = __fsub_rn(__uint_as_float((b >> 9) | 0x3F800000u), 1.0f);
  return fmaxf(lo, __fadd_rn(__fmul_rn(f, 2.0f), lo));
}

__global__ void __launch_bounds__(NT) sac_samp(Params p) {
  __shared__ uint32_t s_key[8];   // o0[0..3], o1[0..3] of split(key, 4)
  __shared__ uint32_t s_k12[4];   // k1 (2), k2 (2)
  __shared__ uint32_t s_hi[MAXR], s_lo[MAXR];
  __shared__ long long s_row[MAXR];
  __shared__ int s_dst[MAXR];
  const int t = threadIdx.x, j = blockIdx.x, lane = blockIdx.y;
  if (t < 4) {
    uint32_t o0, o1;
    tf(p.rng[2 * lane], p.rng[2 * lane + 1], (uint32_t)t, (uint32_t)(t + 4), o0, o1);
    s_key[t] = o0; s_key[4 + t] = o1;
  }
  __syncthreads();
  if (t < 2) {
    uint32_t o0, o1;
    tf(s_key[2], s_key[3], (uint32_t)t, (uint32_t)(t + 2), o0, o1);
    s_k12[t] = o0; s_k12[2 + t] = o1;
  }
  __syncthreads();
  const int B = p.B, hB = (B + 1) / 2;
  const int p0 = j * p.pp, np = max(0, min(hB, p0 + p.pp) - p0);
  // rows of this block: k < np -> row p0 + k (o0 of pair p0 + k); k >= np -> row p0 + k - np + hB (o1)
  if (t < 2 * np) {
    const bool lo = t >= np;
    const int k = lo ? t - np : t;
    uint32_t o0, o1;
    bits_pair(s_k12[lo ? 2 : 0], s_k12[lo ? 3 : 1], p0 + k, B, o0, o1);
    uint32_t* d = lo ? s_lo : s_hi;
    d[k] = o0; d[np + k] = o1;
  }
  __syncthreads();
  if (t < 2 * np) {
    const int r = t < np ? p0 + t : p0 + t - np + hB;
    const int sz = p.size[lane];
    const uint32_t span = sz <= 0 ? 1u : (uint32_t)sz;
    uint32_t m = 65536u % span;
    m = (m * m) % span;
    const uint32_t off = ((s_hi[t] % span) * m + s_lo[t] % span) % span;
    long long ix = (long long)(int32_t)off;
    ix = ix < 0 ? 0 : (ix >= p.N ? p.N - 1 : ix);
    s_row[t] = r < B ? (long long)lane * p.N + ix : -1;
    s_dst[t] = lane * B + r;
  }
  __syncthreads();
  // gathers: one loop over the rows' concatenated fields (obs O, next_obs O, action A, reward, done), US loads
  // through the read-only path before their stores, so a thread keeps US loads in flight
  const int nr = 2 * np, O = p.O, A = p.A, W = 2 * O + A + 2;
  for (int b = t; b < nr * W; b += NT * US) {
    float v[US];
    long long d[US];
    int f[US];
#pragma unroll
    for (int u = 0; u < US; ++u) {
      const int i = b + u * NT;
      f[u] = -1;
      if (i < nr * W) {
        const int k = i / W, c = i - k * W;
        const long long s = s_row[k], r = s_dst[k];
        if (s >= 0) {
          if (c < O) { f[u] = 0; v[u] = __ldg(p.obs + s * O + c); d[u] = r * O + c; }
          else if (c < 2 * O) { f[u] = 1; v[u] = __ldg(p.nobs + s * O + c - O); d[u] = r * O + c - O; }
          else if (c < 2 * O + A) { f[u] = 2; v[u] = __ldg(p.act + s * A + c - 2 * O); d[u] = r * A + c - 2 * O; }
          else if (c == 2 * O + A) { f[u] = 3; v[u] = __ldg(p.rew + s); d[u] = r; }
          else { f[u] = 4; v[u] = __ldg(p.done + s); d[u] = r; }
        }
      }
    }
#pragma unroll
    for (int u = 0; u < US; ++u) {
      float* o = f[u] == 0 ? p.obs_o : f[u] == 1 ? p.nobs_o : f[u] == 2 ? p.act_o : f[u] == 3 ? p.rew_o : p.done_o;
      if (f[u] >= 0) o[d[u]] = v[u];
    }
  }
  // uniforms: n = B * A per draw, pairs [0, h) split evenly over the blocks of the lane
  const int n = B * A, h = (n + 1) / 2, up = (h + p.nblk - 1) / p.nblk;
  const int q0 = j * up, q1 = min(h, q0 + up);
  for (int i = q0 + t; i < 2 * q1 - q0; i += NT) {
    const bool second = i >= q1;
    const int q = second ? i - q1 + q0 : i;
    uint32_t o0, o1;
    bits_pair(s_key[second ? 6 : 4], s_key[second ? 7 : 5], q, n, o0, o1);
    float* u = (second ? p.u2 : p.u1) + (long long)lane * n;
    u[q] = unif(o0);
    if (q + h < n) u[q + h] = unif(o1);
  }
}

// Args: rng uint32 [L, 2], size int32 [L], obs [L, N, O], action [L, N, A], reward [L, N], next_obs [L, N, O],
// done [L, N] (float32), grad_step int32 [L]; then nal (0 or 1) f32 args log_alpha [L]; then ncp (0 to 8) f32 args
// of L values each.  Rets: rng' uint32 [L, 2] (aliased to rng), obs_b [L, B, O], act_b [L, B, A], rew_b [L, B],
// nobs_b [L, B, O], done_b [L, B], u1 [L, B, A], u2 [L, B, A], grad_step + 1 int32 [L] (aliased to grad_step);
// then (nal) alpha = exp(log_alpha) f32 [L]; then (ncp) the copies f32 [L, ncp], lanes minor.  nblk: blocks per lane.
ffi::Error Samp(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t nblk, int64_t nal,
                int64_t ncp) {
  if (nblk < 1 || nblk > 1024) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: nblk");
  if (ncp < 0 || ncp > 8) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: ncp in [0, 8]");
  if (nal < 0 || nal > 1) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: nal in [0, 1]");
  if ((long long)args.size() != 8 + nal + ncp || (long long)rets.size() != 9 + nal + (ncp ? 1 : 0))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: operand count");
  Copies cp{};
  cp.n = (int)ncp;
  long long ncpi[8] = {0}, ncpo = 0;
  for (int g = 0; g < (int)ncp; ++g) {
    auto b = args.get<ffi::AnyBuffer>(8 + (int)nal + g);
    if (!b.has_value()) return b.error();
    if (b->element_type() != ffi::DataType::F32)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: copy dtype");
    cp.in[g] = static_cast<const float*>(b->untyped_data());
    ncpi[g] = (long long)b->element_count();
  }
  if (ncp) {
    auto r = rets.get<ffi::AnyBuffer>(9 + (int)nal);
    if (!r.has_value()) return r.error();
    if ((*r)->element_type() != ffi::DataType::F32)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: copies ret dtype");
    cp.out = static_cast<float*>((*r)->untyped_data());
    ncpo = (long long)(*r)->element_count();
  }
  const float* la = nullptr;
  float* al = nullptr;
  long long nla = 0, nalo = 0;
  if (nal) {
    auto b = args.get<ffi::AnyBuffer>(8);
    auto r = rets.get<ffi::AnyBuffer>(9);
    if (!b.has_value()) return b.error();
    if (!r.has_value()) return r.error();
    if (b->element_type() != ffi::DataType::F32 || (*r)->element_type() != ffi::DataType::F32)
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: log_alpha / alpha dtype");
    la = static_cast<const float*>(b->untyped_data());
    al = static_cast<float*>((*r)->untyped_data());
    nla = (long long)b->element_count();
    nalo = (long long)(*r)->element_count();
  }
  int32_t* gs = nullptr;
  long long ngs = 0;
  {
    auto g = args.get<ffi::AnyBuffer>(7);
    auto go = rets.get<ffi::AnyBuffer>(8);
    if (!g.has_value()) return g.error();
    if (!go.has_value()) return go.error();
    if (g->element_type() != ffi::DataType::S32 || (*go)->element_type() != ffi::DataType::S32 ||
        g->untyped_data() != (*go)->untyped_data() || g->element_count() != (*go)->element_count())
      return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: grad_step must be s32 per lane and aliased");
    gs = static_cast<int32_t*>((*go)->untyped_data());
    ngs = (long long)g->element_count();
  }
  const void* in[7];
  long long ni[7];
  for (int k = 0; k < 7; ++k) {
    auto b = args.get<ffi::AnyBuffer>(k);
    if (!b.has_value()) return b.error();
    const ffi::DataType want = k == 0 ? ffi::DataType::U32 : (k == 1 ? ffi::DataType::S32 : ffi::DataType::F32);
    if (b->element_type() != want) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: arg dtype");
    in[k] = b->untyped_data();
    ni[k] = (long long)b->element_count();
  }
  void* out[8];
  long long no[8];
  for (int k = 0; k < 8; ++k) {
    auto r = rets.get<ffi::AnyBuffer>(k);
    if (!r.has_value()) return r.error();
    const ffi::DataType want = k == 0 ? ffi::DataType::U32 : ffi::DataType::F32;
    if ((*r)->element_type() != want) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: ret dtype");
    out[k] = (*r)->untyped_data();
    no[k] = (long long)(*r)->element_count();
  }
  if (out[0] != in[0]) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: rng must be aliased");
  const long long L = ni[0] / 2;
  if (L < 1 || ni[0] != 2 * L || ni[1] != L || ni[4] % L || ni[4] / L < 1 || ngs != L)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: lanes");
  for (int g = 0; g < (int)ncp; ++g)
    if (ncpi[g] != L) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: copies want one value per lane");
  if (ncp && ncpo != L * ncp) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: copies ret shape");
  if (nal && (nla != L || nalo != L))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: log_alpha / alpha want one value per lane");
  const long long N = ni[4] / L;
  if (ni[6] != L * N || ni[2] % (L * N) || ni[3] % (L * N) || ni[5] != ni[2] || no[3] % L)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: buffer shapes");
  const long long O = ni[2] / (L * N), A = ni[3] / (L * N), B = no[3] / L;
  if (O < 1 || A < 1 || B < 1 || no[0] != 2 * L || no[1] != L * B * O || no[2] != L * B * A || no[4] != L * B * O ||
      no[5] != L * B || no[6] != L * B * A || no[7] != L * B * A || B * A > (1LL << 30) || L > 65535)
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: output shapes");
  Params p{};
  p.rng = static_cast<const uint32_t*>(in[0]);
  p.size = static_cast<const int32_t*>(in[1]);
  p.obs = static_cast<const float*>(in[2]); p.act = static_cast<const float*>(in[3]);
  p.rew = static_cast<const float*>(in[4]); p.nobs = static_cast<const float*>(in[5]);
  p.done = static_cast<const float*>(in[6]);
  p.obs_o = static_cast<float*>(out[1]); p.act_o = static_cast<float*>(out[2]);
  p.rew_o = static_cast<float*>(out[3]); p.nobs_o = static_cast<float*>(out[4]);
  p.done_o = static_cast<float*>(out[5]); p.u1 = static_cast<float*>(out[6]); p.u2 = static_cast<float*>(out[7]);
  p.N = N; p.O = (int)O; p.A = (int)A; p.B = (int)B; p.nblk = (int)nblk;
  const int hB = (int)((B + 1) / 2);
  p.pp = (hB + (int)nblk - 1) / (int)nblk;
  if (2 * p.pp > MAXR) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_samp: too few blocks for B");
  sac_samp<<<dim3((unsigned)nblk, (unsigned)L), NT, 0, stream>>>(p);
  sac_samp_key<<<(unsigned)((L + 63) / 64), 64, 0, stream>>>(static_cast<uint32_t*>(out[0]), gs, cp, la, al, (int)L);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess)
    return ffi::Error(ffi::ErrorCode::kInternal, std::string("vmaxrl_sac_samp: ") + cudaGetErrorString(e));
  return ffi::Error::Success();
}

}  // namespace vmaxrl_sac_samp

XLA_FFI_DEFINE_HANDLER_SYMBOL(VmaxrlSacSamp, vmaxrl_sac_samp::Samp,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("nblk")
                                  .Attr<int64_t>("nal")
                                  .Attr<int64_t>("ncp"),
                              {ffi::Traits::kCmdBufferCompatible});
