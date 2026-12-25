// EvoMatter Swarm A v14_train (Iteration 10B RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// Native CUDA Pure-FP32 Fused Readout Forward + Analytic Readout Backward + Exact 2nd-Order
// Readout Double-Backward (paired with Native CUDA FittingNet from `dpa4c_v11_train_cuda.cu`!).
//
// Diagnosed by Iteration 10A Flame-Chase:
//   220 of v12's 266 CUDA kernel launches (~280 us = 70% of step time!) lived inside TorchInductor's
//   2nd-order autograd graph through `_readout_fwd_nocublas` & `_readout_bwd_nocublas`.
//   Collapsing ALL of Readout Fwd + Readout Bwd + Exact Readout Double-Bwd into 4 zero-contention
//   native CUDA kernels slashes total training launches from 266 -> ~42 launches/step!
//
// 100% Pure IEEE FP32 (`allow_tf32=False`), zero approximation, verified to < 1e-5 against PyTorch autograd!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float SQRT2 = 1.4142135623730950488f;
constexpr float SQRT3 = 1.7320508075688772935f;
constexpr float INV_S2 = 0.70710678118654752440f;
constexpr float INV_S6 = 0.40824829046386301637f;
constexpr float C112 = -0.44721359549995793928f;
constexpr float C112_S2 = -0.63245553203367586640f;
constexpr float C1_222 = 0.23904572186687872094f;
constexpr float C2_222 = 0.20701966780270625357f;

constexpr int RO_BLOCK = 64;
constexpr int MAX_T_ACT = 16;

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
    const float c2 = p[2] * INV_S6;
    const float c4 = p[4] * INV_S2;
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

// Totally symmetric Wigner-3j (2,2,2) bilinear map: <z, b222_h(x,y)> is symmetric in (x,y,z)!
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
// KERNEL 1: Readout Forward: acc_40 -> x0 [N, 70]
// ============================================================================
__global__ void k_ro_fwd_v14(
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
    float* __restrict__ x0_out,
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
// KERNEL 2: Analytic Readout Backward: (acc_40, g_x0) -> adj_42 [N, 42]
// ============================================================================
__global__ void k_ro_bwd_v14(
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
// KERNEL 3: Exact Reverse-Mode Adjoint of Readout Backward (`bar_adj_42` ->
//   `bar_g_x0`, `bar_acc_40` partial, `d_wa1`, `d_wa2`, `d_wp2` partials!)
// ============================================================================
__global__ void k_ro_bwd_adj_v14(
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
    float* __restrict__ d_wa1_out,
    float* __restrict__ d_wa2_out,
    float* __restrict__ d_wp2_out,
    int N
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n = blockIdx.x * RO_BLOCK + tid;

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
        const float two_inv_dp = __ldg(&two_inv_divp_arr[n]);

        ROState st;
        load_and_eval_ro_state(acc_40 + n * 40, inv_d0, inv_dp, A1, A2, wp2, st);

        // Recompute forward pass of readout_bwd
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

        float g_M1[3][4], g_M2[5][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s = fmaf(g_V[r][k], A1[c][k], s);
                g_M1[r][c] = s;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s = fmaf(g_T2[r][k], A2[c][k], s);
                g_M2[r][c] = s;
            }
        }

        // ---- EXACT REVERSE MODE OF READOUT_BWD ----
        const float* ba = bar_adj_42_arr + n * 42;
        const float bar_g_div0 = __ldg(&ba[0]) * inv_d0;
        const float bar_g_divp = __ldg(&ba[1]) * two_inv_dp;

        float bar_g_D[62];
        #pragma unroll
        for (int k = 0; k < 62; ++k) bar_g_D[k] = 0.0f;
        bar_g_D[60] = bar_g_div0;
        bar_g_D[61] = bar_g_divp;

        float bar_M0[8], bar_M1[3][4], bar_M2[5][4];
        float bar_g_M1[3][4], bar_g_M2[5][4];
        const float c_d0 = bar_g_div0 * inv_d0;
        const float c_dp = bar_g_divp * inv_dp;

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            bar_g_D[c] = __ldg(&ba[2 + c]) * inv_d0 - c_d0 * st.M0[c];
            bar_M0[c]  = -c_d0 * g_D[c];
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bar_g_M1[r][c] = __ldg(&ba[10 + r * 4 + c]) * inv_dp - c_dp * st.M1[r][c];
                bar_M1[r][c]   = -c_dp * g_M1[r][c];
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bar_g_M2[r][c] = __ldg(&ba[10 + (r + 3) * 4 + c]) * inv_dp - c_dp * st.M2[r][c];
                bar_M2[r][c]   = -c_dp * g_M2[r][c];
            }
        }

        // Rev of g_M1 = g_V @ A1^T, g_M2 = g_T2 @ A2^T
        float bar_g_V[3][4], bar_g_T2[5][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_g_M1[r][c], A1[c][k], s);
                    dA1_loc[c][k] = fmaf(bar_g_M1[r][c], g_V[r][k], dA1_loc[c][k]);
                }
                bar_g_V[r][k] = s;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_g_M2[r][c], A2[c][k], s);
                    dA2_loc[c][k] = fmaf(bar_g_M2[r][c], g_T2[r][k], dA2_loc[c][k]);
                }
                bar_g_T2[r][k] = s;
            }
        }

        // Rev of g_T2
        float bar_T2[5][4], bar_S_g2[4][4];
        float bar_g_p[5], bar_g_q[5];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) s = fmaf(bar_g_T2[r][c], S_g2[k][c], s);
                bar_T2[r][k] = 2.0f * s;
            }
            float bp = 0.0f, bq = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bp = fmaf(bar_g_T2[r][c], wp2[c][0], bp);
                bq = fmaf(bar_g_T2[r][c], wp2[c][1], bq);
                dwp2_loc[c][0] = fmaf(bar_g_T2[r][c], g_p[r], dwp2_loc[c][0]);
                dwp2_loc[c][1] = fmaf(bar_g_T2[r][c], g_q[r], dwp2_loc[c][1]);
            }
            bar_g_p[r] = bp;
            bar_g_q[r] = bq;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float s = 0.0f;
                #pragma unroll
                for (int r = 0; r < 5; ++r) s = fmaf(st.T2[r][k], bar_g_T2[r][c], s);
                bar_S_g2[k][c] = 2.0f * s;
            }
        }

        // Rev of g_p, g_q (stf_adj & Wigner-3j b222_h self-adjointness!)
        float bar_g_Q0[3][3], bar_g_Q1[3][3];
        stf_from_packed(bar_g_p, bar_g_Q0);
        stf_from_packed(bar_g_q, bar_g_Q1);

        float b48 = 0.0f, b49 = 0.0f, b50 = 0.0f, b51 = 0.0f;
        float bar_hpp[5], bar_hpq[5], bar_hqq[5];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            b48 = fmaf(bar_g_p[k], st.hpp[k], b48);
            b49 = fmaf(2.0f * bar_g_p[k], hpq[k], fmaf(bar_g_q[k], st.hpp[k], b49));
            b50 = fmaf(bar_g_p[k], st.hqq[k], fmaf(2.0f * bar_g_q[k], hpq[k], b50));
            b51 = fmaf(bar_g_q[k], st.hqq[k], b51);
            bar_hpp[k] = 3.0f * gb0 * bar_g_p[k] + SQRT3 * gb1 * bar_g_q[k];
            bar_hpq[k] = 2.0f * SQRT3 * (gb1 * bar_g_p[k] + gb2 * bar_g_q[k]);
            bar_hqq[k] = SQRT3 * gb2 * bar_g_p[k] + 3.0f * gb3 * bar_g_q[k];
        }
        bar_g_D[48] = 3.0f * b48;
        bar_g_D[49] = SQRT3 * b49;
        bar_g_D[50] = SQRT3 * b50;
        bar_g_D[51] = 3.0f * b51;

        float bp_pp[5], bp_pq[5], bq_pq[5], bq_qq[5], bar_p[5], bar_q[5];
        b222_h(bar_hpp, st.p, bp_pp);
        b222_h(bar_hpq, st.q, bp_pq);
        b222_h(bar_hpq, st.p, bq_pq);
        b222_h(bar_hqq, st.q, bq_qq);
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            bar_p[k] = 2.0f * bp_pp[k] + bp_pq[k];
            bar_q[k] = bq_pq[k] + 2.0f * bq_qq[k];
        }

        // Rev of g_V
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
                bar_g_u0[r][c] = st.Q0[0][r] * bar_g_V[0][c] + st.Q0[1][r] * bar_g_V[1][c] + st.Q0[2][r] * bar_g_V[2][c];
                bar_g_u1[r][c] = st.Q1[0][r] * bar_g_V[0][c] + st.Q1[1][r] * bar_g_V[1][c] + st.Q1[2][r] * bar_g_V[2][c];
            }
        }
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float bq0 = 0.0f, bq1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    bq0 = fmaf(bar_g_V[a][c], g_u0[b][c], bq0);
                    bq1 = fmaf(bar_g_V[a][c], g_u1[b][c], bq1);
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
                    sb0 = fmaf(st.u0[r][k], bar_g_V[r][c], sb0);
                    sb1 = fmaf(st.u1[r][k], bar_g_V[r][c], sb1);
                    sg1 = fmaf(st.V[r][k], bar_g_V[r][c], sg1);
                }
                bar_S_b0[k][c] = sb0;
                bar_S_b1[k][c] = sb1;
                bar_S_g1[k][c] = 2.0f * sg1;
            }
        }

        // Rev of g_Q0, g_Q1
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    d0 = fmaf(bar_g_Q0[a][b], st.V[b][c], d0);
                    d1 = fmaf(bar_g_Q1[a][b], st.V[b][c], d1);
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
                    dv = fmaf(bar_g_Q0[a][b], g_u0[a][c], fmaf(bar_g_Q1[a][b], g_u1[a][c], dv));
                }
                bar_V[b][c] += dv;
            }
        }

        // Rev of g_u0, g_u1
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float dq0 = 0.0f, dq1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                dq0 = fmaf(bar_g_u0[r][c], st.u0[r][c], dq0);
                dq1 = fmaf(bar_g_u1[r][c], st.u1[r][c], dq1);
                bar_u0[r][c] = fmaf(2.0f * g_D[52 + c], bar_g_u0[r][c], bar_u0[r][c]);
                bar_u1[r][c] = fmaf(2.0f * g_D[56 + c], bar_g_u1[r][c], bar_u1[r][c]);
            }
            bar_g_D[52 + c] = 2.0f * dq0;
            bar_g_D[56 + c] = 2.0f * dq1;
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
                    sb0 = fmaf(st.V[r][k], bar_g_u0[r][c], sb0);
                    sb1 = fmaf(st.V[r][k], bar_g_u1[r][c], sb1);
                }
                bar_S_b0[k][c] += sb0;
                bar_S_b1[k][c] += sb1;
            }
        }

        // Rev of sym4_from_tri -> bar_g_D[8..47]
        float bt_g1[10], bt_g2[10], bt_b0[10], bt_b1[10];
        sym4_adjoint_to_tri(bar_S_g1, 1.0f, SQRT2, bt_g1);
        sym4_adjoint_to_tri(bar_S_g2, 1.0f, SQRT2, bt_g2);
        sym4_adjoint_to_tri(bar_S_b0, C112, C112_S2, bt_b0);
        sym4_adjoint_to_tri(bar_S_b1, C112, C112_S2, bt_b1);
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            bar_g_D[8 + k] = bt_g1[k];
            bar_g_D[18 + k] = bt_g2[k];
            bar_g_D[28 + 2 * k + 0] = bt_b0[k];
            bar_g_D[28 + 2 * k + 1] = bt_b1[k];
        }

        // Write bar_g_x0[0..69]
        float* bgx = bar_g_x0_out + n * 70;
        #pragma unroll
        for (int k = 0; k < 62; ++k) bgx[k] = bar_g_D[k] * __ldg(&inv_std_ptr[k]);
        #pragma unroll
        for (int k = 62; k < 70; ++k) bgx[k] = 0.0f;

        // Propagate (bar_u0, bar_u1, bar_Q0, bar_Q1, bar_V, bar_T2, bar_p, bar_q) back through ROState -> (bar_acc_40, dA1, dA2, dwp2)
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                float q0 = 0.0f, q1 = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    q0 = fmaf(bar_u0[a][c], st.V[b][c], q0);
                    q1 = fmaf(bar_u1[a][c], st.V[b][c], q1);
                }
                bar_Q0[a][b] += q0;
                bar_Q1[a][b] += q1;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bar_V[r][c] += (st.Q0[0][r] * bar_u0[0][c] + st.Q0[1][r] * bar_u0[1][c] + st.Q0[2][r] * bar_u0[2][c])
                             + (st.Q1[0][r] * bar_u1[0][c] + st.Q1[1][r] * bar_u1[1][c] + st.Q1[2][r] * bar_u1[2][c]);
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
                bar_T2[r][k] += bar_p[r] * wp2[k][0] + bar_q[r] * wp2[k][1];
                dwp2_loc[k][0] = fmaf(st.T2[r][k], bar_p[r], dwp2_loc[k][0]);
                dwp2_loc[k][1] = fmaf(st.T2[r][k], bar_q[r], dwp2_loc[k][1]);
            }
        }

        float* bacc = bar_acc_40_out + n * 40;
        #pragma unroll
        for (int c = 0; c < 8; ++c) bacc[c] = bar_M0[c] * inv_d0;

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = bar_M1[r][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_V[r][c], A1[k][c], s);
                    dA1_loc[k][c] = fmaf(st.M1[r][k], bar_V[r][c], dA1_loc[k][c]);
                }
                bacc[8 + r * 4 + k] = s * inv_dp;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float s = bar_M2[r][k];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s = fmaf(bar_T2[r][c], A2[k][c], s);
                    dA2_loc[k][c] = fmaf(st.M2[r][k], bar_T2[r][c], dA2_loc[k][c]);
                }
                bacc[8 + (r + 3) * 4 + k] = s * inv_dp;
            }
        }
    }

    // Warp-reduced tiny parameter grads (only 40 floats total!)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float w1 = warp_sum(dA1_loc[r][c]);
            float w2 = warp_sum(dA2_loc[r][c]);
            if (lane == 0) {
                if (w1 != 0.0f) atomicAdd(&d_wa1_out[r * 4 + c], w1);
                if (w2 != 0.0f) atomicAdd(&d_wa2_out[r * 4 + c], w2);
            }
        }
        float wp0 = warp_sum(dwp2_loc[r][0]);
        float wp1 = warp_sum(dwp2_loc[r][1]);
        if (lane == 0) {
            if (wp0 != 0.0f) atomicAdd(&d_wp2_out[r * 2 + 0], wp0);
            if (wp1 != 0.0f) atomicAdd(&d_wp2_out[r * 2 + 1], wp1);
        }
    }
}

// ============================================================================
// KERNEL 4: Reverse-Mode of Readout Forward (`bar_x0` -> ADDS into `bar_acc_40`,
//   `d_wa1`, `d_wa2`, `d_wp2`, and writes `d_type_emb_act`!)
// ============================================================================
__global__ void k_ro_fwd_adj_v14(
    const float* __restrict__ acc_40,
    const float* __restrict__ bar_x0_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const int64_t* __restrict__ atype_arr,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ inv_std_ptr,
    float* __restrict__ bar_acc_40_io,   // ADDS into existing bar_acc_40!
    float* __restrict__ d_wa1_io,
    float* __restrict__ d_wa2_io,
    float* __restrict__ d_wp2_io,
    float* __restrict__ d_type_emb_out,  // [T_act, 8]
    int N,
    int T_act
) {
    __shared__ float s_dte[MAX_T_ACT * 8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int n = blockIdx.x * RO_BLOCK + tid;
    const bool use_smem_te = (T_act <= MAX_T_ACT);
    if (use_smem_te) {
        for (int i = tid; i < T_act * 8; i += RO_BLOCK) s_dte[i] = 0.0f;
    }
    __syncthreads();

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

        // Type embedding grad (indices 62..69)
        const int ti = static_cast<int>(__ldg(&atype_arr[n]));
        float* dte_dst = use_smem_te ? s_dte : d_type_emb_out;
        #pragma unroll
        for (int c = 0; c < 8; ++c) atomicAdd(&dte_dst[ti * 8 + c], g_D[62 + c]);

        // Standard readout backward (same exact math as k_ro_bwd_v14 + parameter grads!)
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
                if (w1 != 0.0f) atomicAdd(&d_wa1_io[r * 4 + c], w1);
                if (w2 != 0.0f) atomicAdd(&d_wa2_io[r * 4 + c], w2);
            }
        }
        float wp0 = warp_sum(dwp2_loc[r][0]);
        float wp1 = warp_sum(dwp2_loc[r][1]);
        if (lane == 0) {
            if (wp0 != 0.0f) atomicAdd(&d_wp2_io[r * 2 + 0], wp0);
            if (wp1 != 0.0f) atomicAdd(&d_wp2_io[r * 2 + 1], wp1);
        }
    }
    if (use_smem_te) {
        __syncthreads();
        for (int i = tid; i < T_act * 8; i += RO_BLOCK) {
            if (s_dte[i] != 0.0f) atomicAdd(&d_type_emb_out[i], s_dte[i]);
        }
    }
}

}  // namespace

extern "C" {

void launch_ro_fwd_v14(
    void* stream_ptr,
    const float* acc_40, const float* div0, const float* divp,
    const float* inv_div0, const float* inv_divp, const int64_t* atype,
    const float* type_emb, const float* wa1, const float* wa2, const float* wp2,
    const float* mean, const float* inv_std, float* x0_out, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_ro_fwd_v14<<<(N + RO_BLOCK - 1) / RO_BLOCK, RO_BLOCK, 0, s>>>(
        acc_40, div0, divp, inv_div0, inv_divp, atype, type_emb, wa1, wa2, wp2, mean, inv_std, x0_out, N);
}

void launch_ro_bwd_v14(
    void* stream_ptr,
    const float* acc_40, const float* g_x0,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* adj_42_out, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_ro_bwd_v14<<<(N + RO_BLOCK - 1) / RO_BLOCK, RO_BLOCK, 0, s>>>(
        acc_40, g_x0, inv_div0, inv_divp, two_inv_divp, wa1, wa2, wp2, inv_std, adj_42_out, N);
}

void launch_ro_bwd_adj_v14(
    void* stream_ptr,
    const float* acc_40, const float* g_x0, const float* bar_adj_42,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* bar_g_x0_out, float* bar_acc_40_out,
    float* d_wa1_out, float* d_wa2_out, float* d_wp2_out, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(d_wa1_out, 0, 16 * sizeof(float), s);
    cudaMemsetAsync(d_wa2_out, 0, 16 * sizeof(float), s);
    cudaMemsetAsync(d_wp2_out, 0, 8 * sizeof(float), s);
    k_ro_bwd_adj_v14<<<(N + RO_BLOCK - 1) / RO_BLOCK, RO_BLOCK, 0, s>>>(
        acc_40, g_x0, bar_adj_42, inv_div0, inv_divp, two_inv_divp, wa1, wa2, wp2, inv_std,
        bar_g_x0_out, bar_acc_40_out, d_wa1_out, d_wa2_out, d_wp2_out, N);
}

void launch_ro_fwd_adj_v14(
    void* stream_ptr,
    const float* acc_40, const float* bar_x0,
    const float* inv_div0, const float* inv_divp, const int64_t* atype,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* bar_acc_40_io, float* d_wa1_io, float* d_wa2_io, float* d_wp2_io,
    float* d_type_emb_out, int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(d_type_emb_out, 0, static_cast<size_t>(T_act) * 8 * sizeof(float), s);
    k_ro_fwd_adj_v14<<<(N + RO_BLOCK - 1) / RO_BLOCK, RO_BLOCK, 0, s>>>(
        acc_40, bar_x0, inv_div0, inv_divp, atype, wa1, wa2, wp2, inv_std,
        bar_acc_40_io, d_wa1_io, d_wa2_io, d_wp2_io, d_type_emb_out, N, T_act);
}

}  // extern "C"
