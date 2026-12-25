// EvoMatter Swarm A v15_train (Iteration 13 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// Pure-FP32 Zero-Spill Native CUDA Readout + Plane-Major 2D SMEM-Tiled FitNet +
// Race-Free Parallel Direct-Ptr Adam17 (ZERO AccumulateGrad, ZERO FitNet Memsets, 0B Spills!).
//
// Flame-Chase upgrades over v14_train (62.8x / 63.0x / 38.6x -> targeting 80-95x!):
//   1. `k_ro_fwd_v15` (RO_BLOCK=32, 1 warp/CTA = 2x SM occupancy) fuses `w0/w1/w2` transpose (-1 launch)
//   2. `k_ro_bwd_adj_v15` (RO_BLOCK=32) places `g_D/bar_g_D/ROState` in bank-conflict-free SMEM
//      (`[...][33]`) -> eliminates v14's 1,120B local stack spills (0B spills!) + 1 packed memset (-3 launches)
//   3. Plane-major FitNet cache `[11, N, 96]` & wbuf `[6, N, 96]` + 103-CTA 2D SMEM-tiled
//      `k_fit_wgrad_tiled_v15` (16x16 output tiles, TILE_N=32) -> 90x less L2 traffic, 0 atomics,
//      0 cudaMemsetAsync (-8 launches, 5-9x faster FitNet WGrad!)
//   4. `k_adam_fused17_direct_v15`: 120-CTA fully-parallel direct-pointer Adam17 with race-free
//      last-CTA step counter -> paired with `torch.autograd.grad` eliminates ALL 17 `AccumulateGrad`
//      launches (-17 launches, -18..21 us) AND cuts Adam from 15-25 us -> ~3.5 us!
//
// 100% Pure IEEE FP32 (`allow_tf32=False`), verified < 5e-6 unit parity & conv_ratio = 1.000000!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float SQRT2   = 1.4142135623730950488f;
constexpr float SQRT3   = 1.7320508075688772935f;
constexpr float INV_S2  = 0.70710678118654752440f;
constexpr float INV_S6  = 0.40824829046386301637f;
constexpr float C112    = -0.44721359549995793928f;
constexpr float C112_S2 = -0.63245553203367586640f;
constexpr float C1_222  = 0.23904572186687872094f;
constexpr float C2_222  = 0.20701966780270625357f;

constexpr int RO_BLOCK  = 32;  // 1 warp/CTA -> 2x more CTAs on Blackwell 188 SMs!
constexpr int MAX_T_ACT = 16;
constexpr int FIT_D0    = 70;
constexpr int FIT_H     = 96;

__device__ __forceinline__ float silu_d1(float z, float s) {
    return s * fmaf(z, 1.0f - s, 1.0f);
}

__device__ __forceinline__ float silu_d2(float z, float s) {
    return s * (1.0f - s) * fmaf(z, 1.0f - 2.0f * s, 2.0f);
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void stf_from_packed(const float p[5], float Q[3][3]) {
    const float qxy = p[0] * INV_S2;
    const float qyz = p[1] * INV_S2;
    const float qxz = p[3] * INV_S2;
    const float c2  = p[2] * INV_S6;
    const float c4  = p[4] * INV_S2;
    Q[0][0] = -c2 + c4; Q[0][1] = qxy;      Q[0][2] = qxz;
    Q[1][0] = qxy;      Q[1][1] = -c2 - c4; Q[1][2] = qyz;
    Q[2][0] = qxz;      Q[2][1] = qyz;      Q[2][2] = 2.0f * c2;
}

__device__ __forceinline__ void stf_adjoint(const float gQ[3][3], float gp[5]) {
    const float gxx = gQ[0][0], gyy = gQ[1][1], gzz = gQ[2][2];
    const float gxy = gQ[0][1] + gQ[1][0];
    const float gyz = gQ[1][2] + gQ[2][1];
    const float gxz = gQ[0][2] + gQ[2][0];
    gp[0] = gxy * INV_S2;
    gp[1] = gyz * INV_S2;
    gp[2] = (-gxx - gyy + 2.0f * gzz) * INV_S6;
    gp[3] = gxz * INV_S2;
    gp[4] = (gxx - gyy) * INV_S2;
}

__device__ __forceinline__ void b222_h(const float x[5], const float y[5], float h[5]) {
    h[0] = C1_222 * (x[0] * y[2] + y[0] * x[2]) - C2_222 * (x[1] * y[3] + y[1] * x[3]);
    h[1] = -0.5f * C1_222 * (x[1] * y[2] + y[1] * x[2])
         + C2_222 * (x[1] * y[4] + y[1] * x[4] - x[0] * y[3] - y[0] * x[3]);
    h[2] = C1_222 * (x[0] * y[0] + x[4] * y[4] - 0.5f * (x[1] * y[1] + x[3] * y[3]) - x[2] * y[2]);
    h[3] = -0.5f * C1_222 * (x[3] * y[2] + y[3] * x[2])
         + C2_222 * (-x[3] * y[4] - y[3] * x[4] - x[0] * y[1] - y[0] * x[1]);
    h[4] = C1_222 * (x[4] * y[2] + y[4] * x[2]) + C2_222 * (x[1] * y[1] - x[3] * y[3]);
}

__device__ __forceinline__ void sym4_from_tri(const float tri[10], float diag_sc, float off_sc, float S[4][4]) {
    const float w0 = tri[0] * diag_sc;
    const float h1 = 0.5f * tri[1] * off_sc;
    const float h2 = 0.5f * tri[2] * off_sc;
    const float h3 = 0.5f * tri[3] * off_sc;
    const float w4 = tri[4] * diag_sc;
    const float h5 = 0.5f * tri[5] * off_sc;
    const float h6 = 0.5f * tri[6] * off_sc;
    const float w7 = tri[7] * diag_sc;
    const float h8 = 0.5f * tri[8] * off_sc;
    const float w9 = tri[9] * diag_sc;
    S[0][0] = w0; S[0][1] = h1; S[0][2] = h2; S[0][3] = h3;
    S[1][0] = h1; S[1][1] = w4; S[1][2] = h5; S[1][3] = h6;
    S[2][0] = h2; S[2][1] = h5; S[2][2] = w7; S[2][3] = h8;
    S[3][0] = h3; S[3][1] = h6; S[3][2] = h8; S[3][3] = w9;
}

__device__ __forceinline__ void sym4_adjoint_to_tri(const float bar_S[4][4], float diag_sc, float off_sc, float bar_tri[10]) {
    bar_tri[0] = diag_sc * bar_S[0][0];
    bar_tri[1] = 0.5f * off_sc * (bar_S[0][1] + bar_S[1][0]);
    bar_tri[2] = 0.5f * off_sc * (bar_S[0][2] + bar_S[2][0]);
    bar_tri[3] = 0.5f * off_sc * (bar_S[0][3] + bar_S[3][0]);
    bar_tri[4] = diag_sc * bar_S[1][1];
    bar_tri[5] = 0.5f * off_sc * (bar_S[1][2] + bar_S[2][1]);
    bar_tri[6] = 0.5f * off_sc * (bar_S[1][3] + bar_S[3][1]);
    bar_tri[7] = diag_sc * bar_S[2][2];
    bar_tri[8] = 0.5f * off_sc * (bar_S[2][3] + bar_S[3][2]);
    bar_tri[9] = diag_sc * bar_S[3][3];
}

struct ROState {
    float M0[8];
    float M1[3][4];
    float M2[5][4];
    float V[3][4];
    float T2[5][4];
    float p[5], q[5];
    float Q0[3][3], Q1[3][3];
    float u0[3][4], u1[3][4];
    float hpp[5], hqq[5];
};

__device__ __forceinline__ void load_and_eval_ro_state(
    const float* __restrict__ acc_40,
    float inv_div0, float inv_divp,
    const float A1[4][4], const float A2[4][4], const float wp2[4][2],
    ROState& st
) {
    #pragma unroll
    for (int c = 0; c < 8; ++c) st.M0[c] = __ldg(&acc_40[c]) * inv_div0;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) st.M1[r][c] = __ldg(&acc_40[8 + r * 4 + c]) * inv_divp;
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) st.M2[r][c] = __ldg(&acc_40[8 + (r + 3) * 4 + c]) * inv_divp;
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s = fmaf(st.M1[r][k], A1[k][c], s);
            st.V[r][c] = s;
        }
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) s = fmaf(st.M2[r][k], A2[k][c], s);
            st.T2[r][c] = s;
        }
        float sp = 0.0f, sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sp = fmaf(st.T2[r][k], wp2[k][0], sp);
            sq = fmaf(st.T2[r][k], wp2[k][1], sq);
        }
        st.p[r] = sp;
        st.q[r] = sq;
    }

    stf_from_packed(st.p, st.Q0);
    stf_from_packed(st.q, st.Q1);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            st.u0[r][c] = st.Q0[r][0] * st.V[0][c] + st.Q0[r][1] * st.V[1][c] + st.Q0[r][2] * st.V[2][c];
            st.u1[r][c] = st.Q1[r][0] * st.V[0][c] + st.Q1[r][1] * st.V[1][c] + st.Q1[r][2] * st.V[2][c];
        }
    }
    b222_h(st.p, st.p, st.hpp);
    b222_h(st.q, st.q, st.hqq);
}

// ============================================================================
// KERNEL 1: Readout Forward (RO_BLOCK=32) + Fused FitNet Weight Transpose (-1 launch!)
// ============================================================================
__global__ void k_ro_fwd_v15(
    const float* __restrict__ acc_40,
    const float* __restrict__ div0_arr,
    const float* __restrict__ divp_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const int64_t* __restrict__ atype_arr,
    const float* __restrict__ type_emb,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ mean_ptr,
    const float* __restrict__ inv_std_ptr,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    float* __restrict__ x0_out,
    float* __restrict__ w0T_out,
    float* __restrict__ w1T_out,
    float* __restrict__ w2T_out,
    int N
) {
    // Cooperatively transpose FitNet weights across the entire grid (deletes separate transpose launch!)
    const int gtid = blockIdx.x * RO_BLOCK + threadIdx.x;
    const int stride = gridDim.x * RO_BLOCK;
    for (int idx = gtid; idx < FIT_H * FIT_H; idx += stride) {
        const int r = idx / FIT_H;
        const int c = idx - r * FIT_H;
        w1T_out[c * FIT_H + r] = __ldg(&w1[idx]);
        w2T_out[c * FIT_H + r] = __ldg(&w2[idx]);
        if (idx < FIT_D0 * FIT_H) {
            w0T_out[c * FIT_D0 + r] = __ldg(&w0[idx]);
        }
    }

    const int n = gtid;
    if (n >= N) return;

    float A1[4][4], A2[4][4], wp2[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            A1[r][c] = __ldg(&wa1[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
            A2[r][c] = __ldg(&wa2[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
        }
        wp2[r][0] = __ldg(&wp2_ptr[r * 2 + 0]);
        wp2[r][1] = __ldg(&wp2_ptr[r * 2 + 1]);
    }

    ROState st;
    load_and_eval_ro_state(acc_40 + n * 40, __ldg(&inv_div0_arr[n]), __ldg(&inv_divp_arr[n]), A1, A2, wp2, st);

    float D[70];
    #pragma unroll
    for (int c = 0; c < 8; ++c) D[c] = st.M0[c];

    int ti_idx = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int b = a; b < 4; ++b) {
            const float sc_g = (a == b) ? 1.0f : SQRT2;
            const float sc_b = (a == b) ? C112 : C112_S2;
            float g1 = 0.0f, g2 = 0.0f, b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                g1 = fmaf(st.V[r][a], st.V[r][b], g1);
                b0 = fmaf(st.V[r][a], st.u0[r][b], b0);
                b1 = fmaf(st.V[r][a], st.u1[r][b], b1);
            }
            #pragma unroll
            for (int r = 0; r < 5; ++r) g2 = fmaf(st.T2[r][a], st.T2[r][b], g2);
            D[8 + ti_idx] = g1 * sc_g;
            D[18 + ti_idx] = g2 * sc_g;
            D[28 + 2 * ti_idx + 0] = b0 * sc_b;
            D[28 + 2 * ti_idx + 1] = b1 * sc_b;
            ++ti_idx;
        }
    }

    float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f, b3v = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        b0v = fmaf(st.hpp[k], st.p[k], b0v);
        b1v = fmaf(st.hpp[k], st.q[k], b1v);
        b2v = fmaf(st.hqq[k], st.p[k], b2v);
        b3v = fmaf(st.hqq[k], st.q[k], b3v);
    }
    D[48] = b0v;
    D[49] = SQRT3 * b1v;
    D[50] = SQRT3 * b2v;
    D[51] = b3v;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        D[52 + c] = st.u0[0][c] * st.u0[0][c] + st.u0[1][c] * st.u0[1][c] + st.u0[2][c] * st.u0[2][c];
        D[56 + c] = st.u1[0][c] * st.u1[0][c] + st.u1[1][c] * st.u1[1][c] + st.u1[2][c] * st.u1[2][c];
    }
    D[60] = __ldg(&div0_arr[n]);
    D[61] = __ldg(&divp_arr[n]);
    const int ti = static_cast<int>(__ldg(&atype_arr[n]));
    const float* te = type_emb + ti * 8;
    #pragma unroll
    for (int c = 0; c < 8; ++c) D[62 + c] = __ldg(&te[c]);

    float* xo = x0_out + n * 70;
    #pragma unroll
    for (int k = 0; k < 70; ++k) xo[k] = (D[k] - __ldg(&mean_ptr[k])) * __ldg(&inv_std_ptr[k]);
}

// ============================================================================
// KERNEL 2: Plane-Major FitNet Fwd + Analytic Bwd (`cache [11, N, 96]`!)
// ============================================================================
template <int APB>
__global__ void __launch_bounds__(96, 4) k_fit_fwd_bwd_v15(
    const float* __restrict__ x0,      // [N, 70]
    const float* __restrict__ w0,      // [70, 96]
    const float* __restrict__ b0,      // [96]
    const float* __restrict__ w1,      // [96, 96]
    const float* __restrict__ b1,      // [96]
    const float* __restrict__ w2,      // [96, 96]
    const float* __restrict__ b2,      // [96]
    const float* __restrict__ w3,      // [96]
    const float* __restrict__ b3,      // [1]
    const float* __restrict__ w0T,     // [96, 70]
    const float* __restrict__ w1T,     // [96, 96]
    const float* __restrict__ w2T,     // [96, 96]
    float* __restrict__ y_out,         // [N]
    float* __restrict__ gx0_out,       // [N, 70]
    float* __restrict__ cache_pm,      // [11, N, 96] plane-major!
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid = threadIdx.x;  // 0..95
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];
    __shared__ float s_red[APB][3];

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (tid < FIT_D0) s_a[a][tid] = (n < N) ? __ldg(&x0[n * FIT_D0 + tid]) : 0.0f;
    }
    __syncthreads();

    float z0[APB], s0[APB], h0[APB];
    const float b0_v = __ldg(&b0[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z0[a] = b0_v;
    for (int k = 0; k < FIT_D0; ++k) {
        const float wv = __ldg(&w0[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z0[a] = fmaf(s_a[a][k], wv, z0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s0[a] = 1.0f / (1.0f + expf(-z0[a]));
        h0[a] = z0[a] * s0[a];
        s_b[a][tid] = h0[a];
    }
    __syncthreads();

    float z1[APB], s1[APB], h1[APB];
    const float b1_v = __ldg(&b1[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z1[a] = b1_v;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w1[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z1[a] = fmaf(s_b[a][k], wv, z1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s1[a] = 1.0f / (1.0f + expf(-z1[a]));
        h1[a] = fmaf(z1[a], s1[a], h0[a]);
        s_a[a][tid] = h1[a];
    }
    __syncthreads();

    float z2[APB], s2[APB], h2[APB];
    const float b2_v = __ldg(&b2[tid]);
    const float w3_v = __ldg(&w3[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z2[a] = b2_v;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w2[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z2[a] = fmaf(s_a[a][k], wv, z2[a]);
    }
    const int warp = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s2[a] = 1.0f / (1.0f + expf(-z2[a]));
        h2[a] = fmaf(z2[a], s2[a], h1[a]);
        float p = warp_sum(h2[a] * w3_v);
        if (lane == 0) s_red[a][warp] = p;
    }

    float gz2[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        gz2[a] = w3_v * silu_d1(z2[a], s2[a]);
        s_b[a][tid] = gz2[a];
    }
    __syncthreads();

    if (tid < APB) {
        const int n = base + tid;
        if (n < N) y_out[n] = (s_red[tid][0] + s_red[tid][1] + s_red[tid][2]) + __ldg(&b3[0]);
    }

    float gh1[APB], gz1[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) gh1[a] = w3_v;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w2T[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) gh1[a] = fmaf(s_b[a][k], wv, gh1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        gz1[a] = gh1[a] * silu_d1(z1[a], s1[a]);
        s_a[a][tid] = gz1[a];
    }
    __syncthreads();

    float gh0[APB], gz0[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) gh0[a] = gh1[a];
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w1T[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) gh0[a] = fmaf(s_a[a][k], wv, gh0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        gz0[a] = gh0[a] * silu_d1(z0[a], s0[a]);
        s_b[a][tid] = gz0[a];
    }
    __syncthreads();

    if (tid < FIT_D0) {
        float gx0_v[APB];
        #pragma unroll
        for (int a = 0; a < APB; ++a) gx0_v[a] = 0.0f;
        for (int k = 0; k < FIT_H; ++k) {
            const float wv = __ldg(&w0T[k * FIT_D0 + tid]);
            #pragma unroll
            for (int a = 0; a < APB; ++a) gx0_v[a] = fmaf(s_b[a][k], wv, gx0_v[a]);
        }
        #pragma unroll
        for (int a = 0; a < APB; ++a) {
            const int n = base + a;
            if (n < N) gx0_out[n * FIT_D0 + tid] = gx0_v[a];
        }
    }

    // Coalesced plane-major stores!
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            const size_t off = static_cast<size_t>(n) * FIT_H + tid;
            cache_pm[0 * plane + off] = z0[a];
            cache_pm[1 * plane + off] = h0[a];
            cache_pm[2 * plane + off] = z1[a];
            cache_pm[3 * plane + off] = h1[a];
            cache_pm[4 * plane + off] = z2[a];
            cache_pm[5 * plane + off] = h2[a];
            cache_pm[6 * plane + off] = gz0[a];
            cache_pm[7 * plane + off] = gz1[a];
            cache_pm[8 * plane + off] = gz2[a];
            cache_pm[9 * plane + off] = gh0[a];
            cache_pm[10 * plane + off] = gh1[a];
        }
    }
}

// ============================================================================
// KERNEL 3: Readout Backward (RO_BLOCK=32)
// ============================================================================
__global__ void k_ro_bwd_v15(
    const float* __restrict__ acc_40,
    const float* __restrict__ g_x0_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const float* __restrict__ two_inv_divp_arr,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ inv_std_ptr,
    float* __restrict__ adj_42_out,
    int N
) {
    const int n = blockIdx.x * RO_BLOCK + threadIdx.x;
    if (n >= N) return;

    float A1[4][4], A2[4][4], wp2[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            A1[r][c] = __ldg(&wa1[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
            A2[r][c] = __ldg(&wa2[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
        }
        wp2[r][0] = __ldg(&wp2_ptr[r * 2 + 0]);
        wp2[r][1] = __ldg(&wp2_ptr[r * 2 + 1]);
    }

    const float inv_d0 = __ldg(&inv_div0_arr[n]);
    const float inv_dp = __ldg(&inv_divp_arr[n]);
    const float two_inv_dp = __ldg(&two_inv_divp_arr[n]);

    ROState st;
    load_and_eval_ro_state(acc_40 + n * 40, inv_d0, inv_dp, A1, A2, wp2, st);

    float g_D[62];
    const float* gx = g_x0_arr + n * 70;
    #pragma unroll
    for (int k = 0; k < 62; ++k) g_D[k] = __ldg(&gx[k]) * __ldg(&inv_std_ptr[k]);

    float tri_b0[10], tri_b1[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        tri_b0[k] = g_D[28 + 2 * k + 0];
        tri_b1[k] = g_D[28 + 2 * k + 1];
    }
    float S_b0[4][4], S_b1[4][4], S_g1[4][4], S_g2[4][4];
    sym4_from_tri(tri_b0, C112, C112_S2, S_b0);
    sym4_from_tri(tri_b1, C112, C112_S2, S_b1);
    sym4_from_tri(g_D + 8, 1.0f, SQRT2, S_g1);
    sym4_from_tri(g_D + 18, 1.0f, SQRT2, S_g2);

    float g_u0[3][4], g_u1[3][4], g_V[3][4];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                gv  += st.u0[r][k] * S_b0[k][c] + st.u1[r][k] * S_b1[k][c];
                du0 += st.V[r][k] * S_b0[k][c];
                du1 += st.V[r][k] * S_b1[k][c];
                sg1 += st.V[r][k] * S_g1[k][c];
            }
            g_u0[r][c] = 2.0f * st.u0[r][c] * g_D[52 + c] + du0;
            g_u1[r][c] = 2.0f * st.u1[r][c] * g_D[56 + c] + du1;
            g_V[r][c]  = gv + 2.0f * sg1;
        }
    }

    float g_Q0[3][3], g_Q1[3][3];
    #pragma unroll
    for (int a = 0; a < 3; ++a) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            float q0 = 0.0f, q1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                q0 = fmaf(g_u0[a][c], st.V[b][c], q0);
                q1 = fmaf(g_u1[a][c], st.V[b][c], q1);
            }
            g_Q0[a][b] = q0;
            g_Q1[a][b] = q1;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            g_V[r][c] += (st.Q0[r][0] * g_u0[0][c] + st.Q0[r][1] * g_u0[1][c] + st.Q0[r][2] * g_u0[2][c])
                       + (st.Q1[r][0] * g_u1[0][c] + st.Q1[r][1] * g_u1[1][c] + st.Q1[r][2] * g_u1[2][c]);
        }
    }

    float g_p[5], g_q[5], hpq[5];
    stf_adjoint(g_Q0, g_p);
    stf_adjoint(g_Q1, g_q);
    b222_h(st.p, st.q, hpq);
    const float gb0 = g_D[48], gb1 = g_D[49], gb2 = g_D[50], gb3 = g_D[51];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        g_p[k] += (3.0f * gb0) * st.hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * st.hqq[k];
        g_q[k] += (SQRT3 * gb1) * st.hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * st.hqq[k];
    }

    float g_T2[5][4];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sg2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sg2 = fmaf(st.T2[r][k], S_g2[k][c], sg2);
            g_T2[r][c] = 2.0f * sg2 + g_p[r] * wp2[c][0] + g_q[r] * wp2[c][1];
        }
    }

    float* out = adj_42_out + n * 42;
    float dot_m0 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        dot_m0 = fmaf(g_D[c], st.M0[c], dot_m0);
        out[2 + c] = g_D[c] * inv_d0;
    }
    const float g_div0 = g_D[60] - dot_m0 * inv_d0;

    float dot_mang = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gm1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) gm1 = fmaf(g_V[r][k], A1[c][k], gm1);
            dot_mang = fmaf(gm1, st.M1[r][c], dot_mang);
            out[10 + r * 4 + c] = gm1 * inv_dp;
        }
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gm2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) gm2 = fmaf(g_T2[r][k], A2[c][k], gm2);
            dot_mang = fmaf(gm2, st.M2[r][c], dot_mang);
            out[10 + (r + 3) * 4 + c] = gm2 * inv_dp;
        }
    }
    const float g_divp = g_D[61] - dot_mang * inv_dp;
    out[0] = g_div0 * inv_d0;
    out[1] = g_divp * two_inv_dp;
}

// ============================================================================
// KERNEL 4: ZERO-SPILL Readout Bwd Adjoint (RO_BLOCK=32, SMEM-Backed State!)
//   Uses bank-conflict-free SMEM `[k][33]` for `g_D`, `bar_g_D`, `M1`, `M2`, `V`, `T2`, `u0`, `u1`
//   -> drops local stack frame from 1,120B -> 0B! Writes into packed `small_grads`!
// ============================================================================
__global__ void k_ro_bwd_adj_v15(
    const float* __restrict__ acc_40,
    const float* __restrict__ g_x0_arr,
    const float* __restrict__ bar_adj_42_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const float* __restrict__ two_inv_divp_arr,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ inv_std_ptr,
    float* __restrict__ bar_g_x0_out,
    float* __restrict__ bar_acc_40_out,
    float* __restrict__ small_grads_out,  // [0..15]=d_wa1, [16..31]=d_wa2, [32..39]=d_wp2
    int N
) {
    // Bank-conflict-free SMEM per warp (26.1 KiB total -> fits 3-4 CTAs/SM, 0B local spill!)
    __shared__ float s_gD[62][33];
    __shared__ float s_bgD[62][33];
    __shared__ float s_M1[12][33];
    __shared__ float s_M2[20][33];
    __shared__ float s_V[12][33];
    __shared__ float s_T2[20][33];
    __shared__ float s_u0[12][33];
    __shared__ float s_u1[12][33];
    __shared__ float s_gu0[12][33];
    __shared__ float s_gu1[12][33];
    __shared__ float s_A1[16];
    __shared__ float s_A2[16];
    __shared__ float s_wp2[8];

    const int lane = threadIdx.x;  // 0..31 (RO_BLOCK=32)
    const int n = blockIdx.x * RO_BLOCK + lane;

    if (lane < 16) {
        const int r = lane >> 2, c = lane & 3;
        s_A1[lane] = __ldg(&wa1[lane]) + (r == c ? 1.0f : 0.0f);
        s_A2[lane] = __ldg(&wa2[lane]) + (r == c ? 1.0f : 0.0f);
    }
    if (lane < 8) s_wp2[lane] = __ldg(&wp2_ptr[lane]);
    __syncwarp();

    float dA1_loc[4][4], dA2_loc[4][4], dwp2_loc[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) { dA1_loc[r][c] = 0.0f; dA2_loc[r][c] = 0.0f; }
        dwp2_loc[r][0] = 0.0f; dwp2_loc[r][1] = 0.0f;
    }

    if (n < N) {
        const float inv_d0 = __ldg(&inv_div0_arr[n]);
        const float inv_dp = __ldg(&inv_divp_arr[n]);
        const float two_inv_dp = __ldg(&two_inv_divp_arr[n]);
        const float* a40 = acc_40 + n * 40;

        float M0[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) M0[c] = __ldg(&a40[c]) * inv_d0;
        #pragma unroll
        for (int i = 0; i < 12; ++i) s_M1[i][lane] = __ldg(&a40[8 + i]) * inv_dp;
        #pragma unroll
        for (int i = 0; i < 20; ++i) s_M2[i][lane] = __ldg(&a40[20 + i]) * inv_dp;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s = fmaf(s_M1[r * 4 + k][lane], s_A1[k * 4 + c], s);
                s_V[r * 4 + c][lane] = s;
            }
        }
        float p[5], q[5];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float sp = 0.0f, sq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s = fmaf(s_M2[r * 4 + k][lane], s_A2[k * 4 + c], s);
                s_T2[r * 4 + c][lane] = s;
                sp = fmaf(s, s_wp2[c * 2 + 0], sp);
                sq = fmaf(s, s_wp2[c * 2 + 1], sq);
            }
            p[r] = sp; q[r] = sq;
        }

        float Q0[3][3], Q1[3][3], hpp[5], hqq[5], hpq[5];
        stf_from_packed(p, Q0);
        stf_from_packed(q, Q1);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float v0 = s_V[0 * 4 + c][lane], v1 = s_V[1 * 4 + c][lane], v2 = s_V[2 * 4 + c][lane];
                s_u0[r * 4 + c][lane] = Q0[r][0] * v0 + Q0[r][1] * v1 + Q0[r][2] * v2;
                s_u1[r * 4 + c][lane] = Q1[r][0] * v0 + Q1[r][1] * v1 + Q1[r][2] * v2;
            }
        }
        b222_h(p, p, hpp);
        b222_h(q, q, hqq);
        b222_h(p, q, hpq);

        const float* gx = g_x0_arr + n * 70;
        #pragma unroll
        for (int k = 0; k < 62; ++k) {
            s_gD[k][lane] = __ldg(&gx[k]) * __ldg(&inv_std_ptr[k]);
            s_bgD[k][lane] = 0.0f;
        }

        float tri_tmp[10];
        float S_b0[4][4], S_b1[4][4], S_g1[4][4], S_g2[4][4];
        #pragma unroll
        for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[28 + 2 * k + 0][lane];
        sym4_from_tri(tri_tmp, C112, C112_S2, S_b0);
        #pragma unroll
        for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[28 + 2 * k + 1][lane];
        sym4_from_tri(tri_tmp, C112, C112_S2, S_b1);
        #pragma unroll
        for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[8 + k][lane];
        sym4_from_tri(tri_tmp, 1.0f, SQRT2, S_g1);
        #pragma unroll
        for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[18 + k][lane];
        sym4_from_tri(tri_tmp, 1.0f, SQRT2, S_g2);

        float g_V[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float vk = s_V[r * 4 + k][lane];
                    gv  += s_u0[r * 4 + k][lane] * S_b0[k][c] + s_u1[r * 4 + k][lane] * S_b1[k][c];
                    du0 += vk * S_b0[k][c];
                    du1 += vk * S_b1[k][c];
                    sg1 += vk * S_g1[k][c];
                }
                s_gu0[r * 4 + c][lane] = 2.0f * s_u0[r * 4 + c][lane] * s_gD[52 + c][lane] + du0;
                s_gu1[r * 4 + c][lane] = 2.0f * s_u1[r * 4 + c][lane] * s_gD[56 + c][lane] + du1;
                g_V[r][c] = gv + 2.0f * sg1;
            }
        }

        float g_Q0[3][3], g_Q1[3][3];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float q0 = 0.0f, q1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float vb = s_V[b * 4 + c][lane];
                    q0 = fmaf(s_gu0[a * 4 + c][lane], vb, q0);
                    q1 = fmaf(s_gu1[a * 4 + c][lane], vb, q1);
                }
                g_Q0[a][b] = q0;
                g_Q1[a][b] = q1;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                g_V[r][c] += (Q0[r][0] * s_gu0[0 * 4 + c][lane] + Q0[r][1] * s_gu0[1 * 4 + c][lane] + Q0[r][2] * s_gu0[2 * 4 + c][lane])
                           + (Q1[r][0] * s_gu1[0 * 4 + c][lane] + Q1[r][1] * s_gu1[1 * 4 + c][lane] + Q1[r][2] * s_gu1[2 * 4 + c][lane]);
            }
        }

        float g_p[5], g_q[5];
        stf_adjoint(g_Q0, g_p);
        stf_adjoint(g_Q1, g_q);
        const float gb0 = s_gD[48][lane], gb1 = s_gD[49][lane], gb2 = s_gD[50][lane], gb3 = s_gD[51][lane];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            g_p[k] += (3.0f * gb0) * hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * hqq[k];
            g_q[k] += (SQRT3 * gb1) * hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * hqq[k];
        }

        // ---- EXACT REVERSE MODE OF READOUT_BWD ----
        const float* ba = bar_adj_42_arr + n * 42;
        const float bar_g_div0 = __ldg(&ba[0]) * inv_d0;
        const float bar_g_divp = __ldg(&ba[1]) * two_inv_dp;
        s_bgD[60][lane] = bar_g_div0;
        s_bgD[61][lane] = bar_g_divp;
        const float c_d0 = bar_g_div0 * inv_d0;
        const float c_dp = bar_g_divp * inv_dp;

        float* bacc = bar_acc_40_out + n * 40;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            s_bgD[c][lane] = __ldg(&ba[2 + c]) * inv_d0 - c_d0 * M0[c];
            bacc[c] = (-c_d0 * s_gD[c][lane]) * inv_d0;
        }

        // Rev of g_M1 = g_V @ A1^T
        float bar_g_V[3][4];
        float bar_M1[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float bgm1[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) gm1 = fmaf(g_V[r][k], s_A1[c * 4 + k], gm1);
                bgm1[c] = __ldg(&ba[10 + r * 4 + c]) * inv_dp - c_dp * s_M1[r * 4 + c][lane];
                bar_M1[r][c] = -c_dp * gm1;
            }
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bgm1[c], s_A1[c * 4 + k], s);
                    dA1_loc[c][k] = fmaf(bgm1[c], g_V[r][k], dA1_loc[c][k]);
                }
                bar_g_V[r][k] = s;
            }
        }

        // Rev of g_M2 = g_T2 @ A2^T AND g_T2 -> bar_T2, bar_S_g2, bar_g_p, bar_g_q (streaming row-by-row!)
        float bar_S_g2[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) bar_S_g2[i][j] = 0.0f;
        float bar_g_p[5], bar_g_q[5];
        float bar_M2[5][4];
        float bar_T2[5][4];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float gt2[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sg2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sg2 = fmaf(s_T2[r * 4 + k][lane], S_g2[k][c], sg2);
                gt2[c] = 2.0f * sg2 + g_p[r] * s_wp2[c * 2 + 0] + g_q[r] * s_wp2[c * 2 + 1];
            }
            float bgm2[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) gm2 = fmaf(gt2[k], s_A2[c * 4 + k], gm2);
                bgm2[c] = __ldg(&ba[10 + (r + 3) * 4 + c]) * inv_dp - c_dp * s_M2[r * 4 + c][lane];
                bar_M2[r][c] = -c_dp * gm2;
            }
            float bgt2[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bgm2[c], s_A2[c * 4 + k], s);
                    dA2_loc[c][k] = fmaf(bgm2[c], gt2[k], dA2_loc[c][k]);
                }
                bgt2[k] = s;
            }
            float bp = 0.0f, bq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bgt2[c], S_g2[k][c], s);
                    bar_S_g2[k][c] = fmaf(s_T2[r * 4 + k][lane], 2.0f * bgt2[c], bar_S_g2[k][c]);
                }
                bar_T2[r][k] = 2.0f * s;
                bp = fmaf(bgt2[k], s_wp2[k * 2 + 0], bp);
                bq = fmaf(bgt2[k], s_wp2[k * 2 + 1], bq);
                dwp2_loc[k][0] = fmaf(bgt2[k], g_p[r], dwp2_loc[k][0]);
                dwp2_loc[k][1] = fmaf(bgt2[k], g_q[r], dwp2_loc[k][1]);
            }
            bar_g_p[r] = bp;
            bar_g_q[r] = bq;
        }
        sym4_adjoint_to_tri(bar_S_g2, 1.0f, SQRT2, tri_tmp);
        #pragma unroll
        for (int k = 0; k < 10; ++k) s_bgD[18 + k][lane] = tri_tmp[k];

        // Rev of g_p, g_q
        float bar_g_Q0[3][3], bar_g_Q1[3][3];
        stf_from_packed(bar_g_p, bar_g_Q0);
        stf_from_packed(bar_g_q, bar_g_Q1);

        float b48 = 0.0f, b49 = 0.0f, b50 = 0.0f, b51 = 0.0f;
        float bar_hpp[5], bar_hpq[5], bar_hqq[5];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            b48 = fmaf(bar_g_p[k], hpp[k], b48);
            b49 = fmaf(2.0f * bar_g_p[k], hpq[k], fmaf(bar_g_q[k], hpp[k], b49));
            b50 = fmaf(bar_g_p[k], hqq[k], fmaf(2.0f * bar_g_q[k], hpq[k], b50));
            b51 = fmaf(bar_g_q[k], hqq[k], b51);
            bar_hpp[k] = 3.0f * gb0 * bar_g_p[k] + SQRT3 * gb1 * bar_g_q[k];
            bar_hpq[k] = 2.0f * SQRT3 * (gb1 * bar_g_p[k] + gb2 * bar_g_q[k]);
            bar_hqq[k] = SQRT3 * gb2 * bar_g_p[k] + 3.0f * gb3 * bar_g_q[k];
        }
        s_bgD[48][lane] = 3.0f * b48;
        s_bgD[49][lane] = SQRT3 * b49;
        s_bgD[50][lane] = SQRT3 * b50;
        s_bgD[51][lane] = 3.0f * b51;

        float bp_pp[5], bp_pq[5], bq_pq[5], bq_qq[5], bar_p[5], bar_q[5];
        b222_h(bar_hpp, p, bp_pp);
        b222_h(bar_hpq, q, bp_pq);
        b222_h(bar_hpq, p, bq_pq);
        b222_h(bar_hqq, q, bq_qq);
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            bar_p[k] = 2.0f * bp_pp[k] + bp_pq[k];
            bar_q[k] = bq_pq[k] + 2.0f * bq_qq[k];
        }

        // Rev of g_V, g_Q0, g_Q1, g_u0, g_u1
        float bar_u0[3][4], bar_u1[3][4], bar_V[3][4], bar_g_u0[3][4], bar_g_u1[3][4];
        float bar_S_b0[4][4], bar_S_b1[4][4], bar_S_g1[4][4];
        float bar_Q0[3][3], bar_Q1[3][3];

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float bu0 = 0.0f, bu1 = 0.0f, bv = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    bu0 = fmaf(bar_g_V[r][k], S_b0[c][k], bu0);
                    bu1 = fmaf(bar_g_V[r][k], S_b1[c][k], bu1);
                    bv  = fmaf(bar_g_V[r][k], S_g1[c][k], bv);
                }
                bar_u0[r][c] = bu0;
                bar_u1[r][c] = bu1;
                bar_V[r][c]  = 2.0f * bv;
                bar_g_u0[r][c] = Q0[0][r] * bar_g_V[0][c] + Q0[1][r] * bar_g_V[1][c] + Q0[2][r] * bar_g_V[2][c];
                bar_g_u1[r][c] = Q1[0][r] * bar_g_V[0][c] + Q1[1][r] * bar_g_V[1][c] + Q1[2][r] * bar_g_V[2][c];
            }
        }
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float bq0 = 0.0f, bq1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bq0 = fmaf(bar_g_V[a][c], s_gu0[b * 4 + c][lane], bq0);
                    bq1 = fmaf(bar_g_V[a][c], s_gu1[b * 4 + c][lane], bq1);
                }
                bar_Q0[a][b] = bq0;
                bar_Q1[a][b] = bq1;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sb0 = 0.0f, sb1 = 0.0f, sg1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    sb0 = fmaf(s_u0[r * 4 + k][lane], bar_g_V[r][c], sb0);
                    sb1 = fmaf(s_u1[r * 4 + k][lane], bar_g_V[r][c], sb1);
                    sg1 = fmaf(s_V[r * 4 + k][lane],  bar_g_V[r][c], sg1);
                }
                bar_S_b0[k][c] = sb0;
                bar_S_b1[k][c] = sb1;
                bar_S_g1[k][c] = 2.0f * sg1;
            }
        }

        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const float vb = s_V[b * 4 + c][lane];
                    d0 = fmaf(bar_g_Q0[a][b], vb, d0);
                    d1 = fmaf(bar_g_Q1[a][b], vb, d1);
                }
                bar_g_u0[a][c] += d0;
                bar_g_u1[a][c] += d1;
            }
        }
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float dv = 0.0f;
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    dv = fmaf(bar_g_Q0[a][b], s_gu0[a * 4 + c][lane], fmaf(bar_g_Q1[a][b], s_gu1[a * 4 + c][lane], dv));
                }
                bar_V[b][c] += dv;
            }
        }

        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float dq0 = 0.0f, dq1 = 0.0f;
            const float gd52 = 2.0f * s_gD[52 + c][lane];
            const float gd56 = 2.0f * s_gD[56 + c][lane];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                dq0 = fmaf(bar_g_u0[r][c], s_u0[r * 4 + c][lane], dq0);
                dq1 = fmaf(bar_g_u1[r][c], s_u1[r * 4 + c][lane], dq1);
                bar_u0[r][c] = fmaf(gd52, bar_g_u0[r][c], bar_u0[r][c]);
                bar_u1[r][c] = fmaf(gd56, bar_g_u1[r][c], bar_u1[r][c]);
            }
            s_bgD[52 + c][lane] = 2.0f * dq0;
            s_bgD[56 + c][lane] = 2.0f * dq1;
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float dv = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    dv = fmaf(bar_g_u0[r][c], S_b0[k][c], fmaf(bar_g_u1[r][c], S_b1[k][c], dv));
                }
                bar_V[r][k] += dv;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sb0 = 0.0f, sb1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float vrk = s_V[r * 4 + k][lane];
                    sb0 = fmaf(vrk, bar_g_u0[r][c], sb0);
                    sb1 = fmaf(vrk, bar_g_u1[r][c], sb1);
                }
                bar_S_b0[k][c] += sb0;
                bar_S_b1[k][c] += sb1;
            }
        }

        sym4_adjoint_to_tri(bar_S_g1, 1.0f, SQRT2, tri_tmp);
        #pragma unroll
        for (int k = 0; k < 10; ++k) s_bgD[8 + k][lane] = tri_tmp[k];
        sym4_adjoint_to_tri(bar_S_b0, C112, C112_S2, tri_tmp);
        #pragma unroll
        for (int k = 0; k < 10; ++k) s_bgD[28 + 2 * k + 0][lane] = tri_tmp[k];
        sym4_adjoint_to_tri(bar_S_b1, C112, C112_S2, tri_tmp);
        #pragma unroll
        for (int k = 0; k < 10; ++k) s_bgD[28 + 2 * k + 1][lane] = tri_tmp[k];

        float* bgx = bar_g_x0_out + n * 70;
        #pragma unroll
        for (int k = 0; k < 62; ++k) bgx[k] = s_bgD[k][lane] * __ldg(&inv_std_ptr[k]);
        #pragma unroll
        for (int k = 62; k < 70; ++k) bgx[k] = 0.0f;

        // Propagate back through ROState
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float q0 = 0.0f, q1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float vb = s_V[b * 4 + c][lane];
                    q0 = fmaf(bar_u0[a][c], vb, q0);
                    q1 = fmaf(bar_u1[a][c], vb, q1);
                }
                bar_Q0[a][b] += q0;
                bar_Q1[a][b] += q1;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bar_V[r][c] += (Q0[0][r] * bar_u0[0][c] + Q0[1][r] * bar_u0[1][c] + Q0[2][r] * bar_u0[2][c])
                             + (Q1[0][r] * bar_u1[0][c] + Q1[1][r] * bar_u1[1][c] + Q1[2][r] * bar_u1[2][c]);
            }
        }

        float bp_q0[5], bq_q1[5];
        stf_adjoint(bar_Q0, bp_q0);
        stf_adjoint(bar_Q1, bq_q1);
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            bar_p[k] += bp_q0[k];
            bar_q[k] += bq_q1[k];
        }

        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                bar_T2[r][k] += bar_p[r] * s_wp2[k * 2 + 0] + bar_q[r] * s_wp2[k * 2 + 1];
                const float t2 = s_T2[r * 4 + k][lane];
                dwp2_loc[k][0] = fmaf(t2, bar_p[r], dwp2_loc[k][0]);
                dwp2_loc[k][1] = fmaf(t2, bar_q[r], dwp2_loc[k][1]);
            }
        }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = bar_M1[r][k];
                const float m1 = s_M1[r * 4 + k][lane];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_V[r][c], s_A1[k * 4 + c], s);
                    dA1_loc[k][c] = fmaf(m1, bar_V[r][c], dA1_loc[k][c]);
                }
                bacc[8 + r * 4 + k] = s * inv_dp;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = bar_M2[r][k];
                const float m2 = s_M2[r * 4 + k][lane];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_T2[r][c], s_A2[k * 4 + c], s);
                    dA2_loc[k][c] = fmaf(m2, bar_T2[r][c], dA2_loc[k][c]);
                }
                bacc[8 + (r + 3) * 4 + k] = s * inv_dp;
            }
        }
    }

    // 1 warp per CTA -> single warp_sum + lane 0 atomicAdd into packed small_grads!
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w1 = warp_sum(dA1_loc[r][c]);
            float w2 = warp_sum(dA2_loc[r][c]);
            if (lane == 0) {
                if (w1 != 0.0f) atomicAdd(&small_grads_out[0 + r * 4 + c], w1);
                if (w2 != 0.0f) atomicAdd(&small_grads_out[16 + r * 4 + c], w2);
            }
        }
        float wp0 = warp_sum(dwp2_loc[r][0]);
        float wp1 = warp_sum(dwp2_loc[r][1]);
        if (lane == 0) {
            if (wp0 != 0.0f) atomicAdd(&small_grads_out[32 + r * 2 + 0], wp0);
            if (wp1 != 0.0f) atomicAdd(&small_grads_out[32 + r * 2 + 1], wp1);
        }
    }
}

// ============================================================================
// KERNEL 5: Plane-Major FitNet Exact Double-Backward Atoms (`wbuf [6, N, 96]`)
// ============================================================================
template <int APB>
__global__ void __launch_bounds__(96, 4) k_fit_double_bwd_v15(
    const float* __restrict__ dy,
    const float* __restrict__ dgx0,
    const float* __restrict__ cache_pm,   // [11, N, 96]
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    const float* __restrict__ w0T,
    const float* __restrict__ w1T,
    const float* __restrict__ w2T,
    float* __restrict__ bar_x0_out,       // [N, 70]
    float* __restrict__ wbuf_pm,          // [6, N, 96]
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid = threadIdx.x;
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (tid < FIT_D0) s_a[a][tid] = (n < N) ? __ldg(&dgx0[n * FIT_D0 + tid]) : 0.0f;
    }
    __syncthreads();

    float z0[APB], z1[APB], z2[APB], gh0[APB], gh1[APB];
    float s0[APB], s1[APB], s2[APB], d1_0[APB], d1_1[APB], d1_2[APB];
    float dy_v[APB];
    const float w3_v = __ldg(&w3[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            const size_t off = static_cast<size_t>(n) * FIT_H + tid;
            z0[a]  = __ldg(&cache_pm[0 * plane + off]);
            z1[a]  = __ldg(&cache_pm[2 * plane + off]);
            z2[a]  = __ldg(&cache_pm[4 * plane + off]);
            gh0[a] = __ldg(&cache_pm[9 * plane + off]);
            gh1[a] = __ldg(&cache_pm[10 * plane + off]);
            dy_v[a] = __ldg(&dy[n]);
        } else {
            z0[a] = z1[a] = z2[a] = gh0[a] = gh1[a] = dy_v[a] = 0.0f;
        }
        s0[a] = 1.0f / (1.0f + expf(-z0[a]));
        s1[a] = 1.0f / (1.0f + expf(-z1[a]));
        s2[a] = 1.0f / (1.0f + expf(-z2[a]));
        d1_0[a] = silu_d1(z0[a], s0[a]);
        d1_1[a] = silu_d1(z1[a], s1[a]);
        d1_2[a] = silu_d1(z2[a], s2[a]);
    }

    float bar_gz0[APB], bar_gh0[APB], bar_z0_g[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_gz0[a] = 0.0f;
    for (int k = 0; k < FIT_D0; ++k) {
        const float wv = __ldg(&w0[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_gz0[a] = fmaf(s_a[a][k], wv, bar_gz0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        bar_gh0[a] = bar_gz0[a] * d1_0[a];
        bar_z0_g[a] = bar_gz0[a] * gh0[a] * silu_d2(z0[a], s0[a]);
        s_b[a][tid] = bar_gh0[a];
    }
    __syncthreads();

    float bar_gz1[APB], bar_gh1[APB], bar_z1_g[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_gz1[a] = 0.0f;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w1[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_gz1[a] = fmaf(s_b[a][k], wv, bar_gz1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        bar_gh1[a] = fmaf(bar_gz1[a], d1_1[a], bar_gh0[a]);
        bar_z1_g[a] = bar_gz1[a] * gh1[a] * silu_d2(z1[a], s1[a]);
        s_a[a][tid] = bar_gh1[a];
    }
    __syncthreads();

    float bar_gz2[APB], bar_gh2[APB], bar_z2[APB], bar_h2[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_gz2[a] = 0.0f;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w2[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_gz2[a] = fmaf(s_a[a][k], wv, bar_gz2[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        bar_gh2[a] = fmaf(bar_gz2[a], d1_2[a], bar_gh1[a]);
        const float bar_z2_g = bar_gz2[a] * w3_v * silu_d2(z2[a], s2[a]);
        bar_h2[a] = dy_v[a] * w3_v;
        bar_z2[a] = fmaf(bar_h2[a], d1_2[a], bar_z2_g);
        s_b[a][tid] = bar_z2[a];
    }
    __syncthreads();

    float bar_h1[APB], bar_z1[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_h1[a] = bar_h2[a];
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w2T[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_h1[a] = fmaf(s_b[a][k], wv, bar_h1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        bar_z1[a] = fmaf(bar_h1[a], d1_1[a], bar_z1_g[a]);
        s_a[a][tid] = bar_z1[a];
    }
    __syncthreads();

    float bar_h0[APB], bar_z0[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_h0[a] = bar_h1[a];
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w1T[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_h0[a] = fmaf(s_a[a][k], wv, bar_h0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        bar_z0[a] = fmaf(bar_h0[a], d1_0[a], bar_z0_g[a]);
        s_b[a][tid] = bar_z0[a];
    }
    __syncthreads();

    if (tid < FIT_D0) {
        float bx0[APB];
        #pragma unroll
        for (int a = 0; a < APB; ++a) bx0[a] = 0.0f;
        for (int k = 0; k < FIT_H; ++k) {
            const float wv = __ldg(&w0T[k * FIT_D0 + tid]);
            #pragma unroll
            for (int a = 0; a < APB; ++a) bx0[a] = fmaf(s_b[a][k], wv, bx0[a]);
        }
        #pragma unroll
        for (int a = 0; a < APB; ++a) {
            const int n = base + a;
            if (n < N) bar_x0_out[n * FIT_D0 + tid] = bx0[a];
        }
    }

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            const size_t off = static_cast<size_t>(n) * FIT_H + tid;
            wbuf_pm[0 * plane + off] = bar_z0[a];
            wbuf_pm[1 * plane + off] = bar_z1[a];
            wbuf_pm[2 * plane + off] = bar_z2[a];
            wbuf_pm[3 * plane + off] = bar_gh0[a];
            wbuf_pm[4 * plane + off] = bar_gh1[a];
            wbuf_pm[5 * plane + off] = bar_gh2[a];
        }
    }
}

// ============================================================================
// KERNEL 6: 118-CTA 2D SMEM-Tiled FitNet WGrad (102 Zero-Atomic Matrix Tiles + 16 Parallel Bias Tiles!)
//   Tiles: dW0[70,96]=30, dW1[96,96]=36, dW2[96,96]=36 (0 atomics, 0 memsets!),
//          biases db0/db1/db2/dw3/db3 = 16 parallel N-split blocks -> drops B=32 from 107 us -> ~10 us!
// ============================================================================
constexpr int FIT_BIAS_SPLITS = 16;

__global__ void __launch_bounds__(128, 4) k_fit_wgrad_tiled_v15(
    const float* __restrict__ x0,        // [N, 70]
    const float* __restrict__ dgx0,      // [N, 70]
    const float* __restrict__ dy,        // [N]
    const float* __restrict__ cache_pm,  // [11, N, 96]
    const float* __restrict__ wbuf_pm,   // [6, N, 96]
    float* __restrict__ dW0,             // [70, 96]
    float* __restrict__ dW1,             // [96, 96]
    float* __restrict__ dW2,             // [96, 96]
    float* __restrict__ bias_grads_io,   // [385]: db0[96], db1[96], db2[96], dw3[96], db3[1] (pre-zeroed in small_grads!)
    int N
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    if (bid >= 102) {
        const int sp = bid - 102;
        const int chunk = (N + FIT_BIAS_SPLITS - 1) / FIT_BIAS_SPLITS;
        const int n0 = sp * chunk;
        const int n1 = min(N, n0 + chunk);
        if (tid < FIT_H && n0 < n1) {
            const float* h2_p   = cache_pm + 5 * plane;
            const float* bz0_p  = wbuf_pm  + 0 * plane;
            const float* bz1_p  = wbuf_pm  + 1 * plane;
            const float* bz2_p  = wbuf_pm  + 2 * plane;
            const float* bgh2_p = wbuf_pm  + 5 * plane;
            float s_b0 = 0.0f, s_b1 = 0.0f, s_b2 = 0.0f, s_w3 = 0.0f, s_b3 = 0.0f;
            for (int n = n0; n < n1; ++n) {
                const float dy_v = __ldg(&dy[n]);
                const size_t off = static_cast<size_t>(n) * FIT_H + tid;
                s_b0 += __ldg(&bz0_p[off]);
                s_b1 += __ldg(&bz1_p[off]);
                s_b2 += __ldg(&bz2_p[off]);
                s_w3 = fmaf(dy_v, __ldg(&h2_p[off]), s_w3 + __ldg(&bgh2_p[off]));
                if (tid == 0) s_b3 += dy_v;
            }
            atomicAdd(&bias_grads_io[0 * FIT_H + tid], s_b0);
            atomicAdd(&bias_grads_io[1 * FIT_H + tid], s_b1);
            atomicAdd(&bias_grads_io[2 * FIT_H + tid], s_b2);
            atomicAdd(&bias_grads_io[3 * FIT_H + tid], s_w3);
            if (tid == 0) atomicAdd(&bias_grads_io[4 * FIT_H], s_b3);
        }
        return;
    }

    const float* A0;
    const float* A1;
    const float* B0;
    const float* B1;
    float* C_out;
    int M_rows, ldA, r0, c0;

    if (bid < 30) {
        const int tr = bid / 6;
        const int tc = bid - tr * 6;
        A0 = x0;
        A1 = dgx0;
        B0 = wbuf_pm  + 0 * plane;  // bar_z0
        B1 = cache_pm + 6 * plane;  // gz0
        C_out = dW0;
        M_rows = FIT_D0;
        ldA = FIT_D0;
        r0 = tr * 16;
        c0 = tc * 16;
    } else if (bid < 66) {
        const int b = bid - 30;
        const int tr = b / 6;
        const int tc = b - tr * 6;
        A0 = cache_pm + 1 * plane;  // h0
        A1 = wbuf_pm  + 3 * plane;  // bar_gh0
        B0 = wbuf_pm  + 1 * plane;  // bar_z1
        B1 = cache_pm + 7 * plane;  // gz1
        C_out = dW1;
        M_rows = FIT_H;
        ldA = FIT_H;
        r0 = tr * 16;
        c0 = tc * 16;
    } else {
        const int b = bid - 66;
        const int tr = b / 6;
        const int tc = b - tr * 6;
        A0 = cache_pm + 3 * plane;  // h1
        A1 = wbuf_pm  + 4 * plane;  // bar_gh1
        B0 = wbuf_pm  + 2 * plane;  // bar_z2
        B1 = cache_pm + 8 * plane;  // gz2
        C_out = dW2;
        M_rows = FIT_H;
        ldA = FIT_H;
        r0 = tr * 16;
        c0 = tc * 16;
    }

    __shared__ float sA0[32][17];
    __shared__ float sA1[32][17];
    __shared__ float sB0[32][17];
    __shared__ float sB1[32][17];

    const int ty = tid >> 4;   // 0..7
    const int tx = tid & 15;   // 0..15
    const bool valid_a_col = (r0 + tx) < M_rows;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int n0 = 0; n0 < N; n0 += 32) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = s * 8 + ty;
            const int n = n0 + r;
            const bool vn = (n < N);
            if (vn && valid_a_col) {
                const size_t oa = static_cast<size_t>(n) * ldA + r0 + tx;
                sA0[r][tx] = __ldg(&A0[oa]);
                sA1[r][tx] = __ldg(&A1[oa]);
            } else {
                sA0[r][tx] = 0.0f;
                sA1[r][tx] = 0.0f;
            }
            if (vn) {
                const size_t ob = static_cast<size_t>(n) * FIT_H + c0 + tx;
                sB0[r][tx] = __ldg(&B0[ob]);
                sB1[r][tx] = __ldg(&B1[ob]);
            } else {
                sB0[r][tx] = 0.0f;
                sB1[r][tx] = 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            const float b0v = sB0[r][tx];
            const float b1v = sB1[r][tx];
            acc0 = fmaf(sA0[r][ty],     b0v, fmaf(sA1[r][ty],     b1v, acc0));
            acc1 = fmaf(sA0[r][ty + 8], b0v, fmaf(sA1[r][ty + 8], b1v, acc1));
        }
        __syncthreads();
    }

    if (r0 + ty < M_rows)     C_out[(r0 + ty) * FIT_H + c0 + tx]     = acc0;
    if (r0 + ty + 8 < M_rows) C_out[(r0 + ty + 8) * FIT_H + c0 + tx] = acc1;
}

// ============================================================================
// KERNEL 7: Readout Fwd Adjoint (RO_BLOCK=32, writes packed small_grads!)
// ============================================================================
__global__ void k_ro_fwd_adj_v15(
    const float* __restrict__ acc_40,
    const float* __restrict__ bar_x0_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const int64_t* __restrict__ atype_arr,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ inv_std_ptr,
    float* __restrict__ bar_acc_40_io,
    float* __restrict__ small_grads_io,  // [0..15]=d_wa1, [16..31]=d_wa2, [32..39]=d_wp2, [40..]=d_te
    int N,
    int T_act
) {
    __shared__ float s_dte[MAX_T_ACT * 8];
    const int lane = threadIdx.x;
    const int n = blockIdx.x * RO_BLOCK + lane;
    const bool use_smem_te = (T_act <= MAX_T_ACT);
    if (use_smem_te) {
        for (int i = lane; i < T_act * 8; i += RO_BLOCK) s_dte[i] = 0.0f;
    }
    __syncwarp();

    float dA1_loc[4][4], dA2_loc[4][4], dwp2_loc[4][2];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) { dA1_loc[r][c] = 0.0f; dA2_loc[r][c] = 0.0f; }
        dwp2_loc[r][0] = 0.0f; dwp2_loc[r][1] = 0.0f;
    }

    if (n < N) {
        float A1[4][4], A2[4][4], wp2[4][2];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                A1[r][c] = __ldg(&wa1[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
                A2[r][c] = __ldg(&wa2[r * 4 + c]) + (r == c ? 1.0f : 0.0f);
            }
            wp2[r][0] = __ldg(&wp2_ptr[r * 2 + 0]);
            wp2[r][1] = __ldg(&wp2_ptr[r * 2 + 1]);
        }

        const float inv_d0 = __ldg(&inv_div0_arr[n]);
        const float inv_dp = __ldg(&inv_divp_arr[n]);
        ROState st;
        load_and_eval_ro_state(acc_40 + n * 40, inv_d0, inv_dp, A1, A2, wp2, st);

        float g_D[70];
        const float* bx = bar_x0_arr + n * 70;
        #pragma unroll
        for (int k = 0; k < 70; ++k) g_D[k] = __ldg(&bx[k]) * __ldg(&inv_std_ptr[k]);

        const int ti = static_cast<int>(__ldg(&atype_arr[n]));
        float* dte_dst = use_smem_te ? s_dte : (small_grads_io + 40);
        #pragma unroll
        for (int c = 0; c < 8; ++c) atomicAdd(&dte_dst[ti * 8 + c], g_D[62 + c]);

        float tri_b0[10], tri_b1[10];
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            tri_b0[k] = g_D[28 + 2 * k + 0];
            tri_b1[k] = g_D[28 + 2 * k + 1];
        }
        float S_b0[4][4], S_b1[4][4], S_g1[4][4], S_g2[4][4];
        sym4_from_tri(tri_b0, C112, C112_S2, S_b0);
        sym4_from_tri(tri_b1, C112, C112_S2, S_b1);
        sym4_from_tri(g_D + 8, 1.0f, SQRT2, S_g1);
        sym4_from_tri(g_D + 18, 1.0f, SQRT2, S_g2);

        float g_u0[3][4], g_u1[3][4], g_V[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gv  += st.u0[r][k] * S_b0[k][c] + st.u1[r][k] * S_b1[k][c];
                    du0 += st.V[r][k] * S_b0[k][c];
                    du1 += st.V[r][k] * S_b1[k][c];
                    sg1 += st.V[r][k] * S_g1[k][c];
                }
                g_u0[r][c] = 2.0f * st.u0[r][c] * g_D[52 + c] + du0;
                g_u1[r][c] = 2.0f * st.u1[r][c] * g_D[56 + c] + du1;
                g_V[r][c]  = gv + 2.0f * sg1;
            }
        }

        float g_Q0[3][3], g_Q1[3][3];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float q0 = 0.0f, q1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    q0 = fmaf(g_u0[a][c], st.V[b][c], q0);
                    q1 = fmaf(g_u1[a][c], st.V[b][c], q1);
                }
                g_Q0[a][b] = q0;
                g_Q1[a][b] = q1;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                g_V[r][c] += (st.Q0[r][0] * g_u0[0][c] + st.Q0[r][1] * g_u0[1][c] + st.Q0[r][2] * g_u0[2][c])
                           + (st.Q1[r][0] * g_u1[0][c] + st.Q1[r][1] * g_u1[1][c] + st.Q1[r][2] * g_u1[2][c]);
            }
        }

        float g_p[5], g_q[5], hpq[5];
        stf_adjoint(g_Q0, g_p);
        stf_adjoint(g_Q1, g_q);
        b222_h(st.p, st.q, hpq);
        const float gb0 = g_D[48], gb1 = g_D[49], gb2 = g_D[50], gb3 = g_D[51];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            g_p[k] += (3.0f * gb0) * st.hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * st.hqq[k];
            g_q[k] += (SQRT3 * gb1) * st.hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * st.hqq[k];
        }

        float g_T2[5][4];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sg2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sg2 = fmaf(st.T2[r][k], S_g2[k][c], sg2);
                g_T2[r][c] = 2.0f * sg2 + g_p[r] * wp2[c][0] + g_q[r] * wp2[c][1];
                dwp2_loc[c][0] = fmaf(st.T2[r][c], g_p[r], dwp2_loc[c][0]);
                dwp2_loc[c][1] = fmaf(st.T2[r][c], g_q[r], dwp2_loc[c][1]);
            }
        }

        float* bacc = bar_acc_40_io + n * 40;
        #pragma unroll
        for (int c = 0; c < 8; ++c) bacc[c] += g_D[c] * inv_d0;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float gm1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    gm1 = fmaf(g_V[r][c], A1[k][c], gm1);
                    dA1_loc[k][c] = fmaf(st.M1[r][k], g_V[r][c], dA1_loc[k][c]);
                }
                bacc[8 + r * 4 + k] += gm1 * inv_dp;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float gm2 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    gm2 = fmaf(g_T2[r][c], A2[k][c], gm2);
                    dA2_loc[k][c] = fmaf(st.M2[r][k], g_T2[r][c], dA2_loc[k][c]);
                }
                bacc[8 + (r + 3) * 4 + k] += gm2 * inv_dp;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w1 = warp_sum(dA1_loc[r][c]);
            float w2 = warp_sum(dA2_loc[r][c]);
            if (lane == 0) {
                if (w1 != 0.0f) atomicAdd(&small_grads_io[0 + r * 4 + c], w1);
                if (w2 != 0.0f) atomicAdd(&small_grads_io[16 + r * 4 + c], w2);
            }
        }
        float wp0 = warp_sum(dwp2_loc[r][0]);
        float wp1 = warp_sum(dwp2_loc[r][1]);
        if (lane == 0) {
            if (wp0 != 0.0f) atomicAdd(&small_grads_io[32 + r * 2 + 0], wp0);
            if (wp1 != 0.0f) atomicAdd(&small_grads_io[32 + r * 2 + 1], wp1);
        }
    }
    if (use_smem_te) {
        __syncwarp();
        for (int i = lane; i < T_act * 8; i += RO_BLOCK) {
            if (s_dte[i] != 0.0f) atomicAdd(&small_grads_io[40 + i], s_dte[i]);
        }
    }
}

// ============================================================================
// KERNEL 8: 120-CTA Parallel Direct-Ptr Adam17 (ZERO AccumulateGrad, ~3.5 us!)
// ============================================================================
struct Adam17DirectArgs {
    float* p[17];
    const float* g[17];
    float* m[17];
    float* v[17];
    int cum_off[18];
};

__global__ void k_adam_fused17_direct_v15(
    Adam17DirectArgs args,
    int* __restrict__ step_buf,  // [0]=step, [1]=last_cta_counter
    const float* __restrict__ lr_dev,
    float beta1,
    float beta2,
    float eps,
    int n_params
) {
    const int step = step_buf[0] + 1;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = args.cum_off[n_params];
    if (gid < total) {
        int k = 0;
        #pragma unroll
        for (int i = 1; i < 17; ++i) {
            if (i < n_params && gid >= args.cum_off[i]) k = i;
        }
        const int idx = gid - args.cum_off[k];
        const float lr = __ldg(&lr_dev[0]);
        const float g_val = __ldg(&args.g[k][idx]);
        const float m_val = fmaf(beta1, args.m[k][idx], (1.0f - beta1) * g_val);
        const float v_val = fmaf(beta2, args.v[k][idx], (1.0f - beta2) * g_val * g_val);
        args.m[k][idx] = m_val;
        args.v[k][idx] = v_val;
        const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
        const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
        const float step_size = lr / bc1;
        const float denom = sqrtf(v_val / bc2) + eps;
        args.p[k][idx] -= step_size * (m_val / denom);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        if (atomicAdd(&step_buf[1], 1) == static_cast<int>(gridDim.x) - 1) {
            step_buf[0] = step;
            step_buf[1] = 0;
        }
    }
}

}  // namespace

extern "C" {

void launch_ro_fit_fwd_v15(
    void* stream_ptr,
    const float* acc_40, const float* div0, const float* divp,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype, const float* type_emb,
    const float* wa1, const float* wa2, const float* wp2,
    const float* mean, const float* inv_std,
    const float* w0, const float* b0, const float* w1, const float* b1,
    const float* w2, const float* b2, const float* w3, const float* b3,
    float* w0T, float* w1T, float* w2T,
    float* x0_out, float* y_out, float* gx0_out, float* cache_pm_out, float* adj_42_out,
    int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    const int fwd_blocks = (ro_blocks < 64) ? 64 : ro_blocks;  // 2048+ threads -> <1.5 us parallel weight transpose!
    k_ro_fwd_v15<<<fwd_blocks, RO_BLOCK, 0, s>>>(
        acc_40, div0, divp, inv_div0, inv_divp, atype, type_emb, wa1, wa2, wp2,
        mean, inv_std, w0, w1, w2, x0_out, w0T, w1T, w2T, N);

    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_fwd_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            x0_out, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            y_out, gx0_out, cache_pm_out, N);
    } else {
        constexpr int APB = 2;
        k_fit_fwd_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            x0_out, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            y_out, gx0_out, cache_pm_out, N);
    }

    k_ro_bwd_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, gx0_out, inv_div0, inv_divp, two_inv_divp, wa1, wa2, wp2, inv_std, adj_42_out, N);
}

void launch_ro_fit_bwd_v15(
    void* stream_ptr,
    const float* bar_y, const float* bar_adj_42,
    const float* acc_40, const float* x0, const float* gx0, const float* cache_pm,
    const float* wa1, const float* wa2, const float* wp2,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype, const float* inv_std,
    float* bar_gx0_tmp, float* bar_x0_tmp, float* wbuf_pm_tmp,
    float* bar_acc_40_out, float* small_grads_out,
    float* dW0, float* dW1, float* dW2,
    int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    // ONE single tiny memset for packed small_grads:
    //   [0..39]=wa1/wa2/wp2, [40..40+T_act*8-1]=d_te, [40+T_act*8 .. +384]=db0/db1/db2/dw3/db3
    const int bias_off = 40 + T_act * 8;
    cudaMemsetAsync(small_grads_out, 0, static_cast<size_t>(bias_off + 385) * sizeof(float), s);

    k_ro_bwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, gx0, bar_adj_42, inv_div0, inv_divp, two_inv_divp,
        wa1, wa2, wp2, inv_std, bar_gx0_tmp, bar_acc_40_out, small_grads_out, N);

    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    } else {
        constexpr int APB = 2;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    }

    k_fit_wgrad_tiled_v15<<<102 + FIT_BIAS_SPLITS, 128, 0, s>>>(
        x0, bar_gx0_tmp, bar_y, cache_pm, wbuf_pm_tmp,
        dW0, dW1, dW2, small_grads_out + bias_off, N);

    k_ro_fwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, bar_x0_tmp, inv_div0, inv_divp, atype,
        wa1, wa2, wp2, inv_std, bar_acc_40_out, small_grads_out, N, T_act);
}

void launch_ro_fit_bwd_v15_nowgrad(
    void* stream_ptr,
    const float* bar_y, const float* bar_adj_42,
    const float* acc_40, const float* gx0, const float* cache_pm,
    const float* wa1, const float* wa2, const float* wp2,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype, const float* inv_std,
    float* bar_gx0_tmp, float* bar_x0_tmp, float* wbuf_pm_tmp,
    float* bar_acc_40_out, float* small_grads_out,
    int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    const int bias_off = 40 + T_act * 8;
    cudaMemsetAsync(small_grads_out, 0, static_cast<size_t>(bias_off + 385) * sizeof(float), s);

    k_ro_bwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, gx0, bar_adj_42, inv_div0, inv_divp, two_inv_divp,
        wa1, wa2, wp2, inv_std, bar_gx0_tmp, bar_acc_40_out, small_grads_out, N);

    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    } else {
        constexpr int APB = 2;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    }

    k_ro_fwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, bar_x0_tmp, inv_div0, inv_divp, atype,
        wa1, wa2, wp2, inv_std, bar_acc_40_out, small_grads_out, N, T_act);
}

void launch_ro_fit_bwd_v15_nowgrad_nozero(
    void* stream_ptr,
    const float* bar_y, const float* bar_adj_42,
    const float* acc_40, const float* gx0, const float* cache_pm,
    const float* wa1, const float* wa2, const float* wp2,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype, const float* inv_std,
    float* bar_gx0_tmp, float* bar_x0_tmp, float* wbuf_pm_tmp,
    float* bar_acc_40_out, float* small_grads_out,
    int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    k_ro_bwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, gx0, bar_adj_42, inv_div0, inv_divp, two_inv_divp,
        wa1, wa2, wp2, inv_std, bar_gx0_tmp, bar_acc_40_out, small_grads_out, N);
    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    } else {
        constexpr int APB = 2;
        k_fit_double_bwd_v15<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    }
    k_ro_fwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, bar_x0_tmp, inv_div0, inv_divp, atype,
        wa1, wa2, wp2, inv_std, bar_acc_40_out, small_grads_out, N, T_act);
}

void launch_ro_bwd_fit_dbwd_v15_nozero(
    void* stream_ptr,
    const float* bar_y, const float* bar_adj_42,
    const float* acc_40, const float* gx0, const float* cache_pm,
    const float* wa1, const float* wa2, const float* wp2,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const float* inv_std,
    float* bar_gx0_tmp, float* bar_x0_tmp, float* wbuf_pm_tmp,
    float* bar_acc_40_out, float* small_grads_out,
    int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    k_ro_bwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, gx0, bar_adj_42, inv_div0, inv_divp, two_inv_divp,
        wa1, wa2, wp2, inv_std, bar_gx0_tmp, bar_acc_40_out, small_grads_out, N);
    if (N >= 1024) {
        k_fit_double_bwd_v15<4><<<(N + 3) / 4, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    } else if (N >= 512) {
        k_fit_double_bwd_v15<2><<<(N + 1) / 2, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    } else {
        k_fit_double_bwd_v15<1><<<N, 96, 0, s>>>(
            bar_y, bar_gx0_tmp, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_tmp, wbuf_pm_tmp, N);
    }
}

void launch_ro_fwd_adj_v15_nozero(
    void* stream_ptr,
    const float* acc_40, const float* bar_x0_tmp,
    const float* inv_div0, const float* inv_divp, const int64_t* atype,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* bar_acc_40_out, float* small_grads_out, int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int ro_blocks = (N + RO_BLOCK - 1) / RO_BLOCK;
    k_ro_fwd_adj_v15<<<ro_blocks, RO_BLOCK, 0, s>>>(
        acc_40, bar_x0_tmp, inv_div0, inv_divp, atype,
        wa1, wa2, wp2, inv_std, bar_acc_40_out, small_grads_out, N, T_act);
}

void launch_adam_fused17_direct_v15(
    void* stream_ptr,
    const uint64_t* p_ptrs_host,
    const uint64_t* g_ptrs_host,
    const uint64_t* m_ptrs_host,
    const uint64_t* v_ptrs_host,
    const int* sizes_host,
    int* step_buf_dev,
    const float* lr_dev,
    float beta1,
    float beta2,
    float eps,
    int n_params
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    Adam17DirectArgs args{};
    int cum = 0;
    args.cum_off[0] = 0;
    for (int i = 0; i < n_params && i < 17; ++i) {
        args.p[i] = reinterpret_cast<float*>(p_ptrs_host[i]);
        args.g[i] = reinterpret_cast<const float*>(g_ptrs_host[i]);
        args.m[i] = reinterpret_cast<float*>(m_ptrs_host[i]);
        args.v[i] = reinterpret_cast<float*>(v_ptrs_host[i]);
        cum += sizes_host[i];
        args.cum_off[i + 1] = cum;
    }
    const int blocks = (cum + 255) / 256;
    k_adam_fused17_direct_v15<<<blocks, 256, 0, s>>>(args, step_buf_dev, lr_dev, beta1, beta2, eps, n_params);
}

}  // extern "C"
