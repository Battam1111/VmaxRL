// sac_lsr.cu -- the critic loss backward's two reductions of the SAC update in ONE launch behind the jax FFI:
// the sums of d^2 and of dq per q head, dz1 = where(h1c > 0, dq * W2, 0) and dW2 = sum over b of h1c * dq
// (otherwise two XLA reduction kernels).
//
// Statements reproduced, per lane and q head h (B rows, H columns), with dq = d * (1 / B) (B = 256):
//   dz1[h, b, n] = h1c[h, b, n] > 0 ? dq[h, b] * W2_h[n] : 0
//   dW2_h[n]    = sum_b h1c[h, b, n] * dq[h, b]
//   db2_h       = sum_b dq[h, b];  ss_h = sum_b d[h, b] * d[h, b]
// Every product is one rounded multiply and every sum one rounded add (no contraction: __fmul_rn / __fadd_rn), in
// the order XLA's two fusions use at B = 256:
//   dW2 (32 x 32 threads per 32 columns): partial t = (((0 + x[t]) + x[32 + t]) + ...) + x[224 + t], then the
//   32 partials by a shuffle-down tree (16, 8, 4, 2, 1; lane 0's chain).
//   row sums (32 threads): partial t = sum over s = 0..B/64-1, v = 0, 1 of x[(32 s + t) * 2 + v], from 0, in that
//   order, then the same tree.
// lowp = 1 (the bfloat16 compute mode, where the q head is a bfloat16 layer): the q head's backward as that mode
// computes it, with r() the rounding to bfloat16: dz1 = h1c > 0 ? r(r(dq) * r(W2)) : 0 and dW2 = sum r(h1c) * r(dq);
// db2 and ss as above (the bias and the loss stay float32).
// Block (column tile, h, lane): 1024 threads, thread (warp w, lane c) owns column tile * 32 + c and rows w, w + 32,
// ..., B - 32 + w.  Tile 0's warps 0 and 1 also form ss_h and db2_h.  No atomics, no dependency between blocks.
//
// VmaxrlSacLsr2: the same launch also forms d itself, each block for its own h into shared memory, from the
// critic forward's q partial sums and the TD-target operands:
//   q_k[b] = (((P[k, 0, b] + P[k, 1, b]) + ...) + P[k, T - 1, b]) + b2[k]      (k = 0, 1 target, 2, 3 online)
//   lp[b]  = (s1[b] * -0.5) - s2[b]                                             (the log-probability of the next action)
//   t[b]   = rew[b] + ((1 - done[b]) * gamma) * (min(q_0[b], q_1[b]) - alpha * lp[b])
//   d[h, b] = q_{2 + h}[b] - t[b]
// min as XLA's minimum (the left one when it is <= the right one or NaN).  b2 arrives with the lanes minor
// (memory [4][L]), the layout the sampling call writes it in.
#include <cstdint>
#include <string>

#include <cuda_bf16.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace vmaxrl_sac_lsr {

constexpr int NT = 1024;

struct Params {
  const float* h1c;  // [L, 2, B, H]
  const float* d;    // [L, 2, B]
  const float* w0;   // [L, H]
  const float* w1;   // [L, H]
  float* dz1;        // [L, 2, B, H]
  float* gw0;        // [L, H]
  float* gw1;        // [L, H]
  float* gb0;        // [L]
  float* gb1;        // [L]
  float* ss0;        // [L]
  float* ss1;        // [L]
  int B, H;
  float scale;       // 1 / B
  // VmaxrlSacLsr2 only (d == nullptr):
  const float* parts;  // [L, 4, T, B]
  const float* b2;     // [4][L] (lanes minor)
  const float* rew;    // [L, B]
  const float* done;   // [L, B]
  const float* s1;     // [L, B]
  const float* s2;     // [L, B]
  const float* alpha;  // [L]
  int NTp;
  float gamma;
};

__device__ __forceinline__ float tree32(float v) {
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, s));
  return v;
}

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template <bool TD, bool LP>
__global__ void __launch_bounds__(NT) sac_lsr(Params p) {
  const int tile = blockIdx.x, h = blockIdx.y, g = blockIdx.z;
  const int c = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int B = p.B, H = p.H, n = tile * 32 + c;
  const size_t gh = (size_t)g * 2 + h;
  const float* hb = p.h1c + gh * B * H;
  float* zb = p.dz1 + gh * B * H;
  const float* db;
  __shared__ float dsh[TD ? 256 : 1];
  if constexpr (TD) {
    const int b = threadIdx.x;
    if (b < B) {
      const int L = gridDim.z, T = p.NTp;
      const float* pp = p.parts + (size_t)g * 4 * T * B + b;
      float q[3];
      const int ks[3] = {0, 1, 2 + h};
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const float* pk = pp + (size_t)ks[i] * T * B;
        float a = pk[0];
        for (int t = 1; t < T; ++t) a = __fadd_rn(a, pk[(size_t)t * B]);
        q[i] = __fadd_rn(a, p.b2[(size_t)ks[i] * L + g]);
      }
      const float mn = (q[0] <= q[1] || q[0] != q[0]) ? q[0] : q[1];
      const size_t gb = (size_t)g * B + b;
      const float lp = __fsub_rn(__fmul_rn(p.s1[gb], -0.5f), p.s2[gb]);
      const float in = __fsub_rn(mn, __fmul_rn(p.alpha[g], lp));
      const float cf = __fmul_rn(__fsub_rn(1.f, p.done[gb]), p.gamma);
      dsh[b] = __fsub_rn(q[2], __fadd_rn(p.rew[gb], __fmul_rn(cf, in)));
    }
    __syncthreads();
    db = dsh;
  } else {
    db = p.d + gh * B;
  }
  const float wn = (h ? p.w1 : p.w0)[(size_t)g * H + n];
  float acc = 0.f;
  for (int b = w; b < B; b += 32) {
    const float dq = __fmul_rn(db[b], p.scale);
    const float x = hb[(size_t)b * H + n];
    if constexpr (LP) {
      const float rq = rbf(dq);
      acc = __fadd_rn(acc, __fmul_rn(rbf(x), rq));
      zb[(size_t)b * H + n] = x > 0.f ? rbf(__fmul_rn(rq, rbf(wn))) : 0.f;
    } else {
      acc = __fadd_rn(acc, __fmul_rn(x, dq));
      zb[(size_t)b * H + n] = x > 0.f ? __fmul_rn(dq, wn) : 0.f;
    }
  }
  __shared__ float part[32][33];
  part[w][c] = acc;
  __syncthreads();
  const float col = tree32(part[c][w]);
  if (c == 0) (h ? p.gw1 : p.gw0)[(size_t)g * H + tile * 32 + w] = col;
  if (tile == 0 && w < 2) {
    float a = 0.f;
    for (int s = 0; s < B / 64; ++s)
#pragma unroll
      for (int v = 0; v < 2; ++v) {
        const float x = db[(s * 32 + c) * 2 + v];
        a = __fadd_rn(a, w == 0 ? __fmul_rn(x, x) : __fmul_rn(x, p.scale));
      }
    a = tree32(a);
    if (c == 0) {
      if (w == 0) (h ? p.ss1 : p.ss0)[g] = a;
      else (h ? p.gb1 : p.gb0)[g] = a;
    }
  }
}

static ffi::Error Collect(ffi::RemainingArgs& args, ffi::RemainingRets& rets, size_t na, const void** in,
                          long long* ni, void** out, long long* no) {
  if (args.size() != na || rets.size() != 7) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr: operand count");
  for (size_t k = 0; k < na; ++k) {
    auto b = args.get<ffi::AnyBuffer>(k);
    if (!b.has_value()) return b.error();
    if (b->element_type() != ffi::DataType::F32) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr: arg dtype");
    in[k] = b->untyped_data();
    ni[k] = (long long)b->element_count();
  }
  for (int k = 0; k < 7; ++k) {
    auto r = rets.get<ffi::AnyBuffer>(k);
    if (!r.has_value()) return r.error();
    if ((*r)->element_type() != ffi::DataType::F32) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr: ret dtype");
    out[k] = (*r)->untyped_data();
    no[k] = (long long)(*r)->element_count();
  }
  return ffi::Error::Success();
}

static void SetOuts(Params& p, void** out) {
  p.dz1 = static_cast<float*>(out[0]);
  p.gw0 = static_cast<float*>(out[1]);
  p.gw1 = static_cast<float*>(out[2]);
  p.gb0 = static_cast<float*>(out[3]);
  p.gb1 = static_cast<float*>(out[4]);
  p.ss0 = static_cast<float*>(out[5]);
  p.ss1 = static_cast<float*>(out[6]);
}

static bool OutsOk(const long long* no, long long L, long long B, long long H) {
  return no[0] == L * 2 * B * H && no[1] == L * H && no[2] == L * H && no[3] == L && no[4] == L && no[5] == L &&
         no[6] == L;
}

static ffi::Error Launch(const Params& p, long long L, cudaStream_t stream, bool td, bool lp) {
  const dim3 grid((unsigned)(p.H / 32), 2u, (unsigned)L);
  if (td && lp) sac_lsr<true, true><<<grid, NT, 0, stream>>>(p);
  else if (td) sac_lsr<true, false><<<grid, NT, 0, stream>>>(p);
  else if (lp) sac_lsr<false, true><<<grid, NT, 0, stream>>>(p);
  else sac_lsr<false, false><<<grid, NT, 0, stream>>>(p);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return ffi::Error(ffi::ErrorCode::kInternal, std::string("vmaxrl_sac_lsr: ") + cudaGetErrorString(e));
  return ffi::Error::Success();
}

static bool DimsOk(int64_t B, int64_t H) { return B == 256 && H >= 32 && H % 32 == 0 && H <= 32 * 65535; }

// Args: h1c [L, 2, B, H], d [L, 2, B], w0 [L, H], w1 [L, H] (float32).  Rets: dz1 [L, 2, B, H], dW2_0 [L, H],
// dW2_1 [L, H], db2_0 [L], db2_1 [L], ss_0 [L], ss_1 [L].  Attrs B, H, lowp.
ffi::Error Lsr(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t B, int64_t H,
               int64_t lowp) {
  if (!DimsOk(B, H))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr: B must be 256 (the probed order) and H a multiple of 32");
  const void* in[4];
  long long ni[4];
  void* out[7];
  long long no[7];
  ffi::Error er = Collect(args, rets, 4, in, ni, out, no);
  if (er.failure()) return er;
  const long long L = ni[1] / (2 * B);
  if (L < 1 || L > 65535 || ni[1] != L * 2 * B || ni[0] != L * 2 * B * H || ni[2] != L * H || ni[3] != L * H ||
      !OutsOk(no, L, B, H))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr: shapes");
  Params p{};
  p.h1c = static_cast<const float*>(in[0]);
  p.d = static_cast<const float*>(in[1]);
  p.w0 = static_cast<const float*>(in[2]);
  p.w1 = static_cast<const float*>(in[3]);
  SetOuts(p, out);
  p.B = (int)B;
  p.H = (int)H;
  p.scale = 1.0f / (float)B;
  return Launch(p, L, stream, false, lowp != 0);
}

// Args: h1c [L, 2, B, H], parts [L, 4, T, B], b2 [4][L] (lanes minor), rew [L, B], done [L, B], s1 [L, B],
// s2 [L, B], alpha [L], w0 [L, H], w1 [L, H] (float32).  Rets as VmaxrlSacLsr.  Attrs B, H, gamma, lowp.
ffi::Error Lsr2(cudaStream_t stream, ffi::RemainingArgs args, ffi::RemainingRets rets, int64_t B, int64_t H,
                float gamma, int64_t lowp) {
  if (!DimsOk(B, H))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr2: B must be 256 (the probed order) and H a multiple of 32");
  const void* in[10];
  long long ni[10];
  void* out[7];
  long long no[7];
  ffi::Error er = Collect(args, rets, 10, in, ni, out, no);
  if (er.failure()) return er;
  const long long L = ni[7];
  if (L < 1 || L > 65535) return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr2: lanes");
  const long long T = ni[1] / (L * 4 * B);
  if (T < 1 || ni[1] != L * 4 * T * B || ni[0] != L * 2 * B * H || ni[2] != 4 * L || ni[3] != L * B ||
      ni[4] != L * B || ni[5] != L * B || ni[6] != L * B || ni[8] != L * H || ni[9] != L * H || !OutsOk(no, L, B, H))
    return ffi::Error(ffi::ErrorCode::kInvalidArgument, "vmaxrl_sac_lsr2: shapes");
  Params p{};
  p.h1c = static_cast<const float*>(in[0]);
  p.parts = static_cast<const float*>(in[1]);
  p.b2 = static_cast<const float*>(in[2]);
  p.rew = static_cast<const float*>(in[3]);
  p.done = static_cast<const float*>(in[4]);
  p.s1 = static_cast<const float*>(in[5]);
  p.s2 = static_cast<const float*>(in[6]);
  p.alpha = static_cast<const float*>(in[7]);
  p.w0 = static_cast<const float*>(in[8]);
  p.w1 = static_cast<const float*>(in[9]);
  SetOuts(p, out);
  p.B = (int)B;
  p.H = (int)H;
  p.scale = 1.0f / (float)B;
  p.NTp = (int)T;
  p.gamma = gamma;
  return Launch(p, L, stream, true, lowp != 0);
}

}  // namespace vmaxrl_sac_lsr

XLA_FFI_DEFINE_HANDLER_SYMBOL(VmaxrlSacLsr, vmaxrl_sac_lsr::Lsr,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("B")
                                  .Attr<int64_t>("H")
                                  .Attr<int64_t>("lowp"),
                              {ffi::Traits::kCmdBufferCompatible});

XLA_FFI_DEFINE_HANDLER_SYMBOL(VmaxrlSacLsr2, vmaxrl_sac_lsr::Lsr2,
                              ffi::Ffi::Bind()
                                  .Ctx<ffi::PlatformStream<cudaStream_t>>()
                                  .RemainingArgs()
                                  .RemainingRets()
                                  .Attr<int64_t>("B")
                                  .Attr<int64_t>("H")
                                  .Attr<float>("gamma")
                                  .Attr<int64_t>("lowp"),
                              {ffi::Traits::kCmdBufferCompatible});
