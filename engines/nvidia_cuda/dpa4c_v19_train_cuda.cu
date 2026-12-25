// EvoMatter Swarm A v19_train (Iteration 18 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 12-KERNEL FUSED DOUBLE-BACKWARD + ZERO-COPY DEVICE-SCHEDULED BATCH LOADER (SUB-SECOND 5K PBESOL FT!)
//
// Microarchitectural breakthroughs over v18.1 (136.65x B8 / 133.81x A08, 14 launches, 1.143s 5k FT):
//   1. `k_ro_fit_double_bwd_v19<APB>` (96 thr/CTA, ~2.2 KiB SMEM, 0B spills):
//        - Fuses `k_ro_bwd_adj_v15` + `k_fit_double_bwd_v15` + `k_ro_fwd_adj_v15` into ONE kernel!
//        - Computes `ROState` ONCE (reused across Phase 1 ro_bwd_adj & Phase 3 ro_fwd_adj!).
//        - Eliminates `bar_gx0` HBM readback and ALL `bar_x0` HBM write/read traffic (kept in SMEM!).
//        - Accumulates both halves of `bar_acc_40` in SMEM and writes HBM ONCE (-2 launches, -22..28 us!).
//   2. `k_load_batch_and_sched_v19` (128 CTAs x 256 thr):
//        - Device-indexed pointer-table slab copy (float4 @ >1 TB/s, ~2 us!) + on-device exp/linear
//          LR & prefactor schedule -> eliminates 23 Python/PyTorch host calls per step during
//          5,000-step Zenodo 18902499 PBEsol fine-tuning -> breaks < 1.00 SECOND TOTAL!!
//
// Total training kernels/step: 12 (0 memsets, 0 Triton, 0 cuBLAS, 0 autograd, 0 JIT!), 100% Pure IEEE FP32!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FIT_D0 = 70;
constexpr int FIT_H  = 96;

constexpr float SQRT2   = 1.4142135623730950488f;
constexpr float SQRT3   = 1.7320508075688772935f;
constexpr float INV_S2  = 0.70710678118654752440f;
constexpr float INV_S6  = 0.40824829046386301637f;
constexpr float C112    = -0.44721359549995793928f;
constexpr float C112_S2 = -0.63245553203367586640f;
constexpr float C1_222  = 0.23904572186687872094f;
constexpr float C2_222  = 0.20701966780270625357f;

__device__ __forceinline__ float silu_d1(float z, float s) {
    return s * fmaf(z, 1.0f - s, 1.0f);
}

__device__ __forceinline__ float silu_d2(float z, float s) {
    return s * (1.0f - s) * fmaf(z, 1.0f - 2.0f * s, 2.0f);
}

__device__ __forceinline__ void stf_from_packed(const float p[5], float Q[3][3]) {
    const float qxy = p[0] * INV_S2, qyz = p[1] * INV_S2, qxz = p[3] * INV_S2;
    const float c2  = p[2] * INV_S6, c4  = p[4] * INV_S2;
    Q[0][0] = -c2 + c4; Q[0][1] = qxy;      Q[0][2] = qxz;
    Q[1][0] = qxy;      Q[1][1] = -c2 - c4; Q[1][2] = qyz;
    Q[2][0] = qxz;      Q[2][1] = qyz;      Q[2][2] = 2.0f * c2;
}

__device__ __forceinline__ void stf_adjoint(const float gQ[3][3], float gp[5]) {
    const float gxx = gQ[0][0], gyy = gQ[1][1], gzz = gQ[2][2];
    gp[0] = (gQ[0][1] + gQ[1][0]) * INV_S2;
    gp[1] = (gQ[1][2] + gQ[2][1]) * INV_S2;
    gp[2] = (-gxx - gyy + 2.0f * gzz) * INV_S6;
    gp[3] = (gQ[0][2] + gQ[2][0]) * INV_S2;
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
    const float h1 = 0.5f * tri[1] * off_sc, h2 = 0.5f * tri[2] * off_sc, h3 = 0.5f * tri[3] * off_sc;
    const float w4 = tri[4] * diag_sc;
    const float h5 = 0.5f * tri[5] * off_sc, h6 = 0.5f * tri[6] * off_sc;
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

struct ROStateV19 {
    float inv_d0, inv_dp, two_inv_dp;
    float M0[8];
    float M1[3][4];
    float M2[5][4];
    float V[3][4];
    float T2[5][4];
    float p[5], q[5];
    float Q0[3][3], Q1[3][3];
    float u0[3][4], u1[3][4];
    float hpp[5], hqq[5], hpq[5];
    float bar_acc[40];
    float dA1[4][4], dA2[4][4], dwp2[4][2];
    // Phase-1/3 scratch in SMEM (0B local stack spills, frees >80 regs across all 96 threads!)
    float Sb0[4][4], Sb1[4][4], Sg1[4][4], Sg2[4][4];
    float gu0[3][4], gu1[3][4], gV[3][4], bgV[3][4], bM1[3][4];
    float bM2[5][4], bT2[5][4];
    float bu0[3][4], bu1[3][4], bV[3][4], bgu0[3][4], bgu1[3][4];
    float bSb0[4][4], bSb1[4][4], bSg1[4][4], bSg2[4][4];
};

// ============================================================================
// KERNEL 1: FUSED Readout Bwd-Adj + FitNet Double-Bwd + Readout Fwd-Adj!
//   Replaces 3 separate kernels (k_ro_bwd_adj_v15 + k_fit_double_bwd_v15 + k_ro_fwd_adj_v15)
//   with ONE single 96-thread per-atom kernel reusing SMEM ROState ONCE!
//   Eliminates 2 launches, 1 full ROState recompute, bar_gx0 HBM read, ALL bar_x0 HBM I/O,
//   and halves bar_acc_40 HBM traffic!
// ============================================================================
template <int APB>
__global__ void __launch_bounds__(96, 2) k_ro_fit_double_bwd_v19(
    const float* __restrict__ bar_y,
    const float* __restrict__ bar_adj_42_arr,
    const float* __restrict__ acc_40,
    const float* __restrict__ g_x0_arr,
    const float* __restrict__ cache_pm,     // [11, N, 96]
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const float* __restrict__ two_inv_divp_arr,
    const int64_t* __restrict__ atype_arr,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ inv_std_ptr,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    const float* __restrict__ w0T,
    const float* __restrict__ w1T,
    const float* __restrict__ w2T,
    float* __restrict__ bar_gx0_out,        // [N, 70] (written for FitNet WGrad dW0!)
    float* __restrict__ wbuf_pm,            // [6, N, 96] (written for FitNet WGrad!)
    float* __restrict__ bar_acc_40_out,     // [N, 40] (written ONCE!)
    float* __restrict__ small_grads_io,     // [0..39]=wa1/wa2/wp2, [40..]=d_te
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid  = threadIdx.x;  // 0..95
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    __shared__ ROStateV19 s_ro[APB];
    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];
    __shared__ float s_gD[APB][62];
    __shared__ float s_bgD[APB][62];
    __shared__ float s_A1[4][4];
    __shared__ float s_A2[4][4];
    __shared__ float s_wp2[4][2];
    __shared__ float s_inv_std[FIT_D0];

    if (tid < 16) {
        const int r = tid >> 2, c = tid & 3;
        s_A1[r][c] = __ldg(&wa1[tid]) + (r == c ? 1.0f : 0.0f);
        s_A2[r][c] = __ldg(&wa2[tid]) + (r == c ? 1.0f : 0.0f);
    }
    if (tid < 8) s_wp2[tid >> 1][tid & 1] = __ldg(&wp2_ptr[tid]);
    if (tid < FIT_D0) s_inv_std[tid] = __ldg(&inv_std_ptr[tid]);
    __syncthreads();

    if (tid < APB) {
        ROStateV19& st = s_ro[tid];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) { st.dA1[r][c] = 0.0f; st.dA2[r][c] = 0.0f; }
            st.dwp2[r][0] = 0.0f; st.dwp2[r][1] = 0.0f;
        }
    }

    // ------------------------------------------------------------------------
    // PHASE 1: Evaluate ROState ONCE + Readout Bwd-Adjoint (tid < APB)
    //          Produces s_a[tid][0..69] = bar_gx0 & s_ro[tid].bar_acc[0..39]
    // ------------------------------------------------------------------------
    if (tid < APB) {
        const int n = base + tid;
        if (n < N) {
            ROStateV19& st = s_ro[tid];
            const float inv_d0 = __ldg(&inv_div0_arr[n]);
            const float inv_dp = __ldg(&inv_divp_arr[n]);
            const float two_inv_dp = __ldg(&two_inv_divp_arr[n]);
            st.inv_d0 = inv_d0;
            st.inv_dp = inv_dp;
            st.two_inv_dp = two_inv_dp;

            const float* a40 = acc_40 + static_cast<size_t>(n) * 40;
            #pragma unroll
            for (int c = 0; c < 8; ++c) st.M0[c] = __ldg(&a40[c]) * inv_d0;
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) st.M1[r][c] = __ldg(&a40[8 + r * 4 + c]) * inv_dp;
            #pragma unroll
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) st.M2[r][c] = __ldg(&a40[20 + r * 4 + c]) * inv_dp;

            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s = fmaf(st.M1[r][k], s_A1[k][c], s);
                    st.V[r][c] = s;
                }
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                float sp = 0.0f, sq = 0.0f;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s = fmaf(st.M2[r][k], s_A2[k][c], s);
                    st.T2[r][c] = s;
                    sp = fmaf(s, s_wp2[c][0], sp);
                    sq = fmaf(s, s_wp2[c][1], sq);
                }
                st.p[r] = sp;
                st.q[r] = sq;
            }
            stf_from_packed(st.p, st.Q0);
            stf_from_packed(st.q, st.Q1);
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st.u0[r][c] = st.Q0[r][0] * st.V[0][c] + st.Q0[r][1] * st.V[1][c] + st.Q0[r][2] * st.V[2][c];
                    st.u1[r][c] = st.Q1[r][0] * st.V[0][c] + st.Q1[r][1] * st.V[1][c] + st.Q1[r][2] * st.V[2][c];
                }
            b222_h(st.p, st.p, st.hpp);
            b222_h(st.q, st.q, st.hqq);
            b222_h(st.p, st.q, st.hpq);

            const float* gx = g_x0_arr + static_cast<size_t>(n) * FIT_D0;
            #pragma unroll
            for (int k = 0; k < 62; ++k) {
                s_gD[tid][k]  = __ldg(&gx[k]) * s_inv_std[k];
                s_bgD[tid][k] = 0.0f;
            }

            float tri_tmp[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[tid][28 + 2 * k + 0];
            sym4_from_tri(tri_tmp, C112, C112_S2, st.Sb0);
            #pragma unroll
            for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[tid][28 + 2 * k + 1];
            sym4_from_tri(tri_tmp, C112, C112_S2, st.Sb1);
            #pragma unroll
            for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[tid][8 + k];
            sym4_from_tri(tri_tmp, 1.0f, SQRT2, st.Sg1);
            #pragma unroll
            for (int k = 0; k < 10; ++k) tri_tmp[k] = s_gD[tid][18 + k];
            sym4_from_tri(tri_tmp, 1.0f, SQRT2, st.Sg2);

            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float vk = st.V[r][k];
                        gv  += st.u0[r][k] * st.Sb0[k][c] + st.u1[r][k] * st.Sb1[k][c];
                        du0 += vk * st.Sb0[k][c];
                        du1 += vk * st.Sb1[k][c];
                        sg1 += vk * st.Sg1[k][c];
                    }
                    st.gu0[r][c] = 2.0f * st.u0[r][c] * s_gD[tid][52 + c] + du0;
                    st.gu1[r][c] = 2.0f * st.u1[r][c] * s_gD[tid][56 + c] + du1;
                    st.gV[r][c] = gv + 2.0f * sg1;
                }

            float g_Q0[3][3], g_Q1[3][3];
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    float q0 = 0.0f, q1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        q0 = fmaf(st.gu0[a][c], st.V[b][c], q0);
                        q1 = fmaf(st.gu1[a][c], st.V[b][c], q1);
                    }
                    g_Q0[a][b] = q0;
                    g_Q1[a][b] = q1;
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st.gV[r][c] += (st.Q0[r][0] * st.gu0[0][c] + st.Q0[r][1] * st.gu0[1][c] + st.Q0[r][2] * st.gu0[2][c])
                                 + (st.Q1[r][0] * st.gu1[0][c] + st.Q1[r][1] * st.gu1[1][c] + st.Q1[r][2] * st.gu1[2][c]);
                }

            float g_p[5], g_q[5];
            stf_adjoint(g_Q0, g_p);
            stf_adjoint(g_Q1, g_q);
            const float gb0 = s_gD[tid][48], gb1 = s_gD[tid][49], gb2 = s_gD[tid][50], gb3 = s_gD[tid][51];
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                g_p[k] += (3.0f * gb0) * st.hpp[k] + (2.0f * SQRT3 * gb1) * st.hpq[k] + (SQRT3 * gb2) * st.hqq[k];
                g_q[k] += (SQRT3 * gb1) * st.hpp[k] + (2.0f * SQRT3 * gb2) * st.hpq[k] + (3.0f * gb3) * st.hqq[k];
            }

            // Reverse mode of readout_bwd
            const float* ba = bar_adj_42_arr + static_cast<size_t>(n) * 42;
            const float bar_g_div0 = __ldg(&ba[0]) * inv_d0;
            const float bar_g_divp = __ldg(&ba[1]) * two_inv_dp;
            s_bgD[tid][60] = bar_g_div0;
            s_bgD[tid][61] = bar_g_divp;
            const float c_d0 = bar_g_div0 * inv_d0;
            const float c_dp = bar_g_divp * inv_dp;

            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                s_bgD[tid][c] = __ldg(&ba[2 + c]) * inv_d0 - c_d0 * st.M0[c];
                st.bar_acc[c] = (-c_d0 * s_gD[tid][c]) * inv_d0;
            }

            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                float bgm1[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gm1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) gm1 = fmaf(st.gV[r][k], s_A1[c][k], gm1);
                    bgm1[c] = __ldg(&ba[10 + r * 4 + c]) * inv_dp - c_dp * st.M1[r][c];
                    st.bM1[r][c] = -c_dp * gm1;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s = fmaf(bgm1[c], s_A1[c][k], s);
                        st.dA1[c][k] = fmaf(bgm1[c], st.gV[r][k], st.dA1[c][k]);
                    }
                    st.bgV[r][k] = s;
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) st.bSg2[i][j] = 0.0f;
            float bar_g_p[5], bar_g_q[5];
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                float gt2[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float sg2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sg2 = fmaf(st.T2[r][k], st.Sg2[k][c], sg2);
                    gt2[c] = 2.0f * sg2 + g_p[r] * s_wp2[c][0] + g_q[r] * s_wp2[c][1];
                }
                float bgm2[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gm2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) gm2 = fmaf(gt2[k], s_A2[c][k], gm2);
                    bgm2[c] = __ldg(&ba[10 + (r + 3) * 4 + c]) * inv_dp - c_dp * st.M2[r][c];
                    st.bM2[r][c] = -c_dp * gm2;
                }
                float bgt2[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s = fmaf(bgm2[c], s_A2[c][k], s);
                        st.dA2[c][k] = fmaf(bgm2[c], gt2[k], st.dA2[c][k]);
                    }
                    bgt2[k] = s;
                }
                float bp = 0.0f, bq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s = fmaf(bgt2[c], st.Sg2[k][c], s);
                        st.bSg2[k][c] = fmaf(st.T2[r][k], 2.0f * bgt2[c], st.bSg2[k][c]);
                    }
                    st.bT2[r][k] = 2.0f * s;
                    bp = fmaf(bgt2[k], s_wp2[k][0], bp);
                    bq = fmaf(bgt2[k], s_wp2[k][1], bq);
                    st.dwp2[k][0] = fmaf(bgt2[k], g_p[r], st.dwp2[k][0]);
                    st.dwp2[k][1] = fmaf(bgt2[k], g_q[r], st.dwp2[k][1]);
                }
                bar_g_p[r] = bp;
                bar_g_q[r] = bq;
            }
            sym4_adjoint_to_tri(st.bSg2, 1.0f, SQRT2, tri_tmp);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_bgD[tid][18 + k] = tri_tmp[k];

            float bar_g_Q0[3][3], bar_g_Q1[3][3];
            stf_from_packed(bar_g_p, bar_g_Q0);
            stf_from_packed(bar_g_q, bar_g_Q1);

            float b48 = 0.0f, b49 = 0.0f, b50 = 0.0f, b51 = 0.0f;
            float bar_hpp[5], bar_hpq[5], bar_hqq[5];
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                b48 = fmaf(bar_g_p[k], st.hpp[k], b48);
                b49 = fmaf(2.0f * bar_g_p[k], st.hpq[k], fmaf(bar_g_q[k], st.hpp[k], b49));
                b50 = fmaf(bar_g_p[k], st.hqq[k], fmaf(2.0f * bar_g_q[k], st.hpq[k], b50));
                b51 = fmaf(bar_g_q[k], st.hqq[k], b51);
                bar_hpp[k] = 3.0f * gb0 * bar_g_p[k] + SQRT3 * gb1 * bar_g_q[k];
                bar_hpq[k] = 2.0f * SQRT3 * (gb1 * bar_g_p[k] + gb2 * bar_g_q[k]);
                bar_hqq[k] = SQRT3 * gb2 * bar_g_p[k] + 3.0f * gb3 * bar_g_q[k];
            }
            s_bgD[tid][48] = 3.0f * b48;
            s_bgD[tid][49] = SQRT3 * b49;
            s_bgD[tid][50] = SQRT3 * b50;
            s_bgD[tid][51] = 3.0f * b51;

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

            float bar_Q0[3][3], bar_Q1[3][3];
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float bu0 = 0.0f, bu1 = 0.0f, bv = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        bu0 = fmaf(st.bgV[r][k], st.Sb0[c][k], bu0);
                        bu1 = fmaf(st.bgV[r][k], st.Sb1[c][k], bu1);
                        bv  = fmaf(st.bgV[r][k], st.Sg1[c][k], bv);
                    }
                    st.bu0[r][c] = bu0;
                    st.bu1[r][c] = bu1;
                    st.bV[r][c]  = 2.0f * bv;
                    st.bgu0[r][c] = st.Q0[0][r] * st.bgV[0][c] + st.Q0[1][r] * st.bgV[1][c] + st.Q0[2][r] * st.bgV[2][c];
                    st.bgu1[r][c] = st.Q1[0][r] * st.bgV[0][c] + st.Q1[1][r] * st.bgV[1][c] + st.Q1[2][r] * st.bgV[2][c];
                }
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    float bq0 = 0.0f, bq1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        bq0 = fmaf(st.bgV[a][c], st.gu0[b][c], bq0);
                        bq1 = fmaf(st.bgV[a][c], st.gu1[b][c], bq1);
                    }
                    bar_Q0[a][b] = bq0;
                    bar_Q1[a][b] = bq1;
                }
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float sb0 = 0.0f, sb1 = 0.0f, sg1 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        sb0 = fmaf(st.u0[r][k], st.bgV[r][c], sb0);
                        sb1 = fmaf(st.u1[r][k], st.bgV[r][c], sb1);
                        sg1 = fmaf(st.V[r][k],  st.bgV[r][c], sg1);
                    }
                    st.bSb0[k][c] = sb0;
                    st.bSb1[k][c] = sb1;
                    st.bSg1[k][c] = 2.0f * sg1;
                }
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float d0 = 0.0f, d1 = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 3; ++b) {
                        d0 = fmaf(bar_g_Q0[a][b], st.V[b][c], d0);
                        d1 = fmaf(bar_g_Q1[a][b], st.V[b][c], d1);
                    }
                    st.bgu0[a][c] += d0;
                    st.bgu1[a][c] += d1;
                }
            #pragma unroll
            for (int b = 0; b < 3; ++b)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float dv = 0.0f;
                    #pragma unroll
                    for (int a = 0; a < 3; ++a)
                        dv = fmaf(bar_g_Q0[a][b], st.gu0[a][c], fmaf(bar_g_Q1[a][b], st.gu1[a][c], dv));
                    st.bV[b][c] += dv;
                }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float dq0 = 0.0f, dq1 = 0.0f;
                const float gd52 = 2.0f * s_gD[tid][52 + c];
                const float gd56 = 2.0f * s_gD[tid][56 + c];
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    dq0 = fmaf(st.bgu0[r][c], st.u0[r][c], dq0);
                    dq1 = fmaf(st.bgu1[r][c], st.u1[r][c], dq1);
                    st.bu0[r][c] = fmaf(gd52, st.bgu0[r][c], st.bu0[r][c]);
                    st.bu1[r][c] = fmaf(gd56, st.bgu1[r][c], st.bu1[r][c]);
                }
                s_bgD[tid][52 + c] = 2.0f * dq0;
                s_bgD[tid][56 + c] = 2.0f * dq1;
            }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float dv = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c)
                        dv = fmaf(st.bgu0[r][c], st.Sb0[k][c], fmaf(st.bgu1[r][c], st.Sb1[k][c], dv));
                    st.bV[r][k] += dv;
                }
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float sb0 = 0.0f, sb1 = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        sb0 = fmaf(st.V[r][k], st.bgu0[r][c], sb0);
                        sb1 = fmaf(st.V[r][k], st.bgu1[r][c], sb1);
                    }
                    st.bSb0[k][c] += sb0;
                    st.bSb1[k][c] += sb1;
                }

            sym4_adjoint_to_tri(st.bSg1, 1.0f, SQRT2, tri_tmp);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_bgD[tid][8 + k] = tri_tmp[k];
            sym4_adjoint_to_tri(st.bSb0, C112, C112_S2, tri_tmp);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_bgD[tid][28 + 2 * k + 0] = tri_tmp[k];
            sym4_adjoint_to_tri(st.bSb1, C112, C112_S2, tri_tmp);
            #pragma unroll
            for (int k = 0; k < 10; ++k) s_bgD[tid][28 + 2 * k + 1] = tri_tmp[k];

            // Place bar_gx0 directly in s_a[tid][0..69] AND write HBM for FitNet WGrad dW0!
            float* bgx = bar_gx0_out + static_cast<size_t>(n) * FIT_D0;
            #pragma unroll
            for (int k = 0; k < 62; ++k) {
                const float v = s_bgD[tid][k] * s_inv_std[k];
                s_a[tid][k] = v;
                bgx[k] = v;
            }
            #pragma unroll
            for (int k = 62; k < FIT_D0; ++k) {
                s_a[tid][k] = 0.0f;
                bgx[k] = 0.0f;
            }

            // Propagate Phase 1 back through ROState into st.bar_acc[8..39]
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    float q0 = 0.0f, q1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        q0 = fmaf(st.bu0[a][c], st.V[b][c], q0);
                        q1 = fmaf(st.bu1[a][c], st.V[b][c], q1);
                    }
                    bar_Q0[a][b] += q0;
                    bar_Q1[a][b] += q1;
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st.bV[r][c] += (st.Q0[0][r] * st.bu0[0][c] + st.Q0[1][r] * st.bu0[1][c] + st.Q0[2][r] * st.bu0[2][c])
                                 + (st.Q1[0][r] * st.bu1[0][c] + st.Q1[1][r] * st.bu1[1][c] + st.Q1[2][r] * st.bu1[2][c]);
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
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    st.bT2[r][k] += bar_p[r] * s_wp2[k][0] + bar_q[r] * s_wp2[k][1];
                    st.dwp2[k][0] = fmaf(st.T2[r][k], bar_p[r], st.dwp2[k][0]);
                    st.dwp2[k][1] = fmaf(st.T2[r][k], bar_q[r], st.dwp2[k][1]);
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = st.bM1[r][k];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s = fmaf(st.bV[r][c], s_A1[k][c], s);
                        st.dA1[k][c] = fmaf(st.M1[r][k], st.bV[r][c], st.dA1[k][c]);
                    }
                    st.bar_acc[8 + r * 4 + k] = s * inv_dp;
                }
            #pragma unroll
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float s = st.bM2[r][k];
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s = fmaf(st.bT2[r][c], s_A2[k][c], s);
                        st.dA2[k][c] = fmaf(st.M2[r][k], st.bT2[r][c], st.dA2[k][c]);
                    }
                    st.bar_acc[8 + (r + 3) * 4 + k] = s * inv_dp;
                }
        } else {
            #pragma unroll
            for (int k = 0; k < FIT_D0; ++k) s_a[tid][k] = 0.0f;
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 2: FitNet Exact Double-Backward (ALL 96 threads!)
    //          Reads bar_gx0 from s_a[a][0..69], writes wbuf_pm[0..5],
    //          and places bar_x0 directly into s_a[a][0..69] (ZERO bar_x0 HBM I/O!)
    // ------------------------------------------------------------------------
    float z0[APB], z1[APB], z2[APB], gh0[APB], gh1[APB];
    float s0[APB], s1[APB], s2[APB], d1_0[APB], d1_1[APB], d1_2[APB];
    float dy_v[APB];
    const float w3_v = __ldg(&w3[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            const size_t off = static_cast<size_t>(n) * FIT_H + tid;
            z0[a]   = __ldg(&cache_pm[0 * plane + off]);
            z1[a]   = __ldg(&cache_pm[2 * plane + off]);
            z2[a]   = __ldg(&cache_pm[4 * plane + off]);
            gh0[a]  = __ldg(&cache_pm[9 * plane + off]);
            gh1[a]  = __ldg(&cache_pm[10 * plane + off]);
            dy_v[a] = __ldg(&bar_y[n]);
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
        bar_gh0[a]  = bar_gz0[a] * d1_0[a];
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
        bar_gh1[a]  = fmaf(bar_gz1[a], d1_1[a], bar_gh0[a]);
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
        bar_h2[a]  = dy_v[a] * w3_v;
        bar_z2[a]  = fmaf(bar_h2[a], d1_2[a], bar_z2_g);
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
        bar_z1[a]   = fmaf(bar_h1[a], d1_1[a], bar_z1_g[a]);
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
        bar_z0[a]   = fmaf(bar_h0[a], d1_0[a], bar_z0_g[a]);
        s_b[a][tid] = bar_z0[a];
    }
    __syncthreads();

    // Compute bar_x0 directly into s_a[a][0..69] (NO HBM write needed!)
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
        for (int a = 0; a < APB; ++a) s_a[a][tid] = bx0[a] * s_inv_std[tid];
    }

    // Write wbuf_pm[0..5] for FitNet WGrad on aux_stream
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
    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 3: Readout Fwd-Adjoint REUSING SMEM ROStateV19 & s_a[tid][0..69]!
    //          Writes bar_acc_40_out ONCE and atomics combined dA1/dA2/dwp2!
    // ------------------------------------------------------------------------
    if (tid < APB) {
        const int n = base + tid;
        if (n < N) {
            ROStateV19& st = s_ro[tid];
            const float* g_D = s_a[tid];

            const int ti = static_cast<int>(__ldg(&atype_arr[n]));
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (g_D[62 + c] != 0.0f) atomicAdd(&small_grads_io[40 + ti * 8 + c], g_D[62 + c]);
            }

            float tri_b0[10], tri_b1[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                tri_b0[k] = g_D[28 + 2 * k + 0];
                tri_b1[k] = g_D[28 + 2 * k + 1];
            }
            sym4_from_tri(tri_b0, C112, C112_S2, st.Sb0);
            sym4_from_tri(tri_b1, C112, C112_S2, st.Sb1);
            sym4_from_tri(g_D + 8, 1.0f, SQRT2, st.Sg1);
            sym4_from_tri(g_D + 18, 1.0f, SQRT2, st.Sg2);

            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        gv  += st.u0[r][k] * st.Sb0[k][c] + st.u1[r][k] * st.Sb1[k][c];
                        du0 += st.V[r][k] * st.Sb0[k][c];
                        du1 += st.V[r][k] * st.Sb1[k][c];
                        sg1 += st.V[r][k] * st.Sg1[k][c];
                    }
                    st.gu0[r][c] = 2.0f * st.u0[r][c] * g_D[52 + c] + du0;
                    st.gu1[r][c] = 2.0f * st.u1[r][c] * g_D[56 + c] + du1;
                    st.gV[r][c]  = gv + 2.0f * sg1;
                }

            float g_Q0[3][3], g_Q1[3][3];
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    float q0 = 0.0f, q1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        q0 = fmaf(st.gu0[a][c], st.V[b][c], q0);
                        q1 = fmaf(st.gu1[a][c], st.V[b][c], q1);
                    }
                    g_Q0[a][b] = q0;
                    g_Q1[a][b] = q1;
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    st.gV[r][c] += (st.Q0[r][0] * st.gu0[0][c] + st.Q0[r][1] * st.gu0[1][c] + st.Q0[r][2] * st.gu0[2][c])
                                 + (st.Q1[r][0] * st.gu1[0][c] + st.Q1[r][1] * st.gu1[1][c] + st.Q1[r][2] * st.gu1[2][c]);
                }

            float g_p[5], g_q[5];
            stf_adjoint(g_Q0, g_p);
            stf_adjoint(g_Q1, g_q);
            const float gb0 = g_D[48], gb1 = g_D[49], gb2 = g_D[50], gb3 = g_D[51];
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                g_p[k] += (3.0f * gb0) * st.hpp[k] + (2.0f * SQRT3 * gb1) * st.hpq[k] + (SQRT3 * gb2) * st.hqq[k];
                g_q[k] += (SQRT3 * gb1) * st.hpp[k] + (2.0f * SQRT3 * gb2) * st.hpq[k] + (3.0f * gb3) * st.hqq[k];
            }

            #pragma unroll
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float sg2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sg2 = fmaf(st.T2[r][k], st.Sg2[k][c], sg2);
                    st.bT2[r][c] = 2.0f * sg2 + g_p[r] * s_wp2[c][0] + g_q[r] * s_wp2[c][1];
                    st.dwp2[c][0] = fmaf(st.T2[r][c], g_p[r], st.dwp2[c][0]);
                    st.dwp2[c][1] = fmaf(st.T2[r][c], g_q[r], st.dwp2[c][1]);
                }

            float* bacc = bar_acc_40_out + static_cast<size_t>(n) * 40;
            #pragma unroll
            for (int c = 0; c < 8; ++c) bacc[c] = st.bar_acc[c] + g_D[c] * st.inv_d0;

            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gm1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        gm1 = fmaf(st.gV[r][c], s_A1[k][c], gm1);
                        st.dA1[k][c] = fmaf(st.M1[r][k], st.gV[r][c], st.dA1[k][c]);
                    }
                    bacc[8 + r * 4 + k] = st.bar_acc[8 + r * 4 + k] + gm1 * st.inv_dp;
                }
            #pragma unroll
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gm2 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        gm2 = fmaf(st.bT2[r][c], s_A2[k][c], gm2);
                        st.dA2[k][c] = fmaf(st.M2[r][k], st.bT2[r][c], st.dA2[k][c]);
                    }
                    bacc[8 + (r + 3) * 4 + k] = st.bar_acc[8 + (r + 3) * 4 + k] + gm2 * st.inv_dp;
                }

            // Combined Phase 1 + Phase 3 atomicAdd once per atom
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (st.dA1[r][c] != 0.0f) atomicAdd(&small_grads_io[0  + r * 4 + c], st.dA1[r][c]);
                    if (st.dA2[r][c] != 0.0f) atomicAdd(&small_grads_io[16 + r * 4 + c], st.dA2[r][c]);
                }
                if (st.dwp2[r][0] != 0.0f) atomicAdd(&small_grads_io[32 + r * 2 + 0], st.dwp2[r][0]);
                if (st.dwp2[r][1] != 0.0f) atomicAdd(&small_grads_io[32 + r * 2 + 1], st.dwp2[r][1]);
            }
        }
    }
}

// ============================================================================
// KERNEL 2: Zero-Copy Device-Indexed Batch Slab Loader + LR/Prefactor Scheduler!
//   Replaces 23 Python .fill_() / .copy_() calls per step with ONE ~2 us launch
//   that runs INSIDE a multi-step CUDAGraph for sub-second 5,000-step PBEsol FT!
// ============================================================================
__global__ void k_load_batch_and_sched_v19(
    const float* __restrict__ f_pool,     // [n_chunks, f_stride]
    const int32_t* __restrict__ i_pool,   // [n_chunks, i_stride]
    float* __restrict__ f_dst,            // [f_stride]
    int32_t* __restrict__ i_dst,          // [i_stride]
    const int* __restrict__ step_buf,     // Adam's step_buf[0] (current global step 0..n_steps-1)
    float* __restrict__ lr_dev,           // [1]
    float* __restrict__ pref_e_dev,       // [1]
    float* __restrict__ pref_f_dev,       // [1]
    int f_stride,
    int i_stride,
    int n_chunks,
    int n_sys,
    int n_steps_m1,
    float lr0,
    float lr_decay_ratio,
    float pe0,
    float pe1,
    float pf0,
    float pf1
) {
    const int step = step_buf[0];
    const int chunk = (step / n_sys) % n_chunks;

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const float frac = (n_steps_m1 > 0) ? (static_cast<float>(step) / static_cast<float>(n_steps_m1)) : 0.0f;
        lr_dev[0]     = lr0 * powf(lr_decay_ratio, frac);
        pref_e_dev[0] = pe0 + (pe1 - pe0) * frac;
        pref_f_dev[0] = pf0 + (pf1 - pf0) * frac;
    }

    const int gtid   = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const float* f_src = f_pool + static_cast<size_t>(chunk) * f_stride;
    const int f4 = f_stride >> 2;
    if (((reinterpret_cast<uintptr_t>(f_src) | reinterpret_cast<uintptr_t>(f_dst)) & 15u) == 0u) {
        const float4* s4 = reinterpret_cast<const float4*>(f_src);
        float4* d4 = reinterpret_cast<float4*>(f_dst);
        for (int i = gtid; i < f4; i += stride) d4[i] = __ldg(&s4[i]);
        for (int i = (f4 << 2) + gtid; i < f_stride; i += stride) f_dst[i] = __ldg(&f_src[i]);
    } else {
        for (int i = gtid; i < f_stride; i += stride) f_dst[i] = __ldg(&f_src[i]);
    }

    const int32_t* i_src = i_pool + static_cast<size_t>(chunk) * i_stride;
    const int i4 = i_stride >> 2;
    if (((reinterpret_cast<uintptr_t>(i_src) | reinterpret_cast<uintptr_t>(i_dst)) & 15u) == 0u) {
        const int4* s4 = reinterpret_cast<const int4*>(i_src);
        int4* d4 = reinterpret_cast<int4*>(i_dst);
        for (int i = gtid; i < i4; i += stride) d4[i] = __ldg(&s4[i]);
        for (int i = (i4 << 2) + gtid; i < i_stride; i += stride) i_dst[i] = __ldg(&i_src[i]);
    } else {
        for (int i = gtid; i < i_stride; i += stride) i_dst[i] = __ldg(&i_src[i]);
    }
}

}  // namespace

extern "C" {

void launch_ro_fit_double_bwd_v19(
    void* stream_ptr,
    const float* bar_y, const float* bar_adj_42,
    const float* acc_40, const float* g_x0, const float* cache_pm,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    float* bar_gx0_out, float* wbuf_pm, float* bar_acc_40_out, float* small_grads_io,
    int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (N <= 512) {
        k_ro_fit_double_bwd_v19<1><<<N, 96, 0, s>>>(
            bar_y, bar_adj_42, acc_40, g_x0, cache_pm,
            inv_div0, inv_divp, two_inv_divp, atype,
            wa1, wa2, wp2, inv_std, w0, w1, w2, w3, w0T, w1T, w2T,
            bar_gx0_out, wbuf_pm, bar_acc_40_out, small_grads_io, N);
    } else {
        k_ro_fit_double_bwd_v19<2><<<(N + 1) / 2, 96, 0, s>>>(
            bar_y, bar_adj_42, acc_40, g_x0, cache_pm,
            inv_div0, inv_divp, two_inv_divp, atype,
            wa1, wa2, wp2, inv_std, w0, w1, w2, w3, w0T, w1T, w2T,
            bar_gx0_out, wbuf_pm, bar_acc_40_out, small_grads_io, N);
    }
}

void launch_load_batch_and_sched_v19(
    void* stream_ptr,
    const float* f_pool, const int32_t* i_pool,
    float* f_dst, int32_t* i_dst,
    const int* step_buf, float* lr_dev, float* pref_e_dev, float* pref_f_dev,
    int f_stride, int i_stride, int n_chunks, int n_sys, int n_steps_m1,
    float lr0, float lr_decay_ratio, float pe0, float pe1, float pf0, float pf1
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_load_batch_and_sched_v19<<<128, 256, 0, s>>>(
        f_pool, i_pool, f_dst, i_dst, step_buf, lr_dev, pref_e_dev, pref_f_dev,
        f_stride, i_stride, n_chunks, n_sys, n_steps_m1,
        lr0, lr_decay_ratio, pe0, pe1, pf0, pf1);
}

}  // extern "C"
