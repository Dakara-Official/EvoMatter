// EvoMatter Swarm A v13 (Iteration 9 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 128-Bit Vectorized (`LDG.E.128` float4) + Aligned `adj44` + Spherical-Harmonic Parity-Fused K2
// + APB=1/2/4/8 Multi-Atom L2 Weight-Reuse + Native O(N) Linked-Cell Verlet + BAOAB/NVE MD Engine.
//
// Microarchitectural upgrades over CUDA v10 (standalone production inference & MD):
//   1. `adj44` Layout (`[a0, a1, 0, 0, aR0[0..7], aRa[0..7][0..3]]` = 11 x float4):
//        Every angular row `aRa[m][0..3]` is a single 16-byte aligned `float4` -> 3.8x fewer LDG issues in K2!
//   2. `float4` (`LDG.E.128`) Hermite Spline & Pair-FiLM loads:
//        32 scalar spline loads -> 8 `float4` loads (4x fewer load instructions in both K1 and K2!).
//   3. Exact Parity-Fused Pair Pullback in K2 (`B(-u) = (-B0,-B1,-B2, +B3..+B7)`):
//        Computes `B[8]` ONCE per edge, combines `(g_r_ij + g_r_ji)`, `(gB_ij - gB_ji)` for l=1,
//        and `(gB_ij + gB_ji)` for l=2 -> ONE angular gradient + tangent projection (0-ULP exact identity!).
//   4. `APB = 8` specialization for N >= 4,096 (8x FittingNet L2 weight reuse & 8-way parallel Readout!).

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr float RCUT = 6.0f;
constexpr float INV_RCUT = 1.0f / 6.0f;
constexpr float EPS_R2 = 1.0e-14f;
constexpr float SQRT2 = 1.4142135623730950488f;
constexpr float SQRT3 = 1.7320508075688772935f;
constexpr float HALF_SQRT3 = 0.86602540378443864676f;
constexpr float INV_S2 = 0.70710678118654752440f;
constexpr float INV_S6 = 0.40824829046386301637f;
constexpr float C112 = -0.44721359549995793928f;
constexpr float C112_S2 = -0.63245553203367586640f;
constexpr float C1_222 = 0.23904572186687872094f;
constexpr float C2_222 = 0.20701966780270625357f;
constexpr int ADJ_STRIDE = 44;  // 11 x float4: [a0, a1, 0, 0, aR0[0..7], aRa[0..7][0..3]]

__device__ __forceinline__ float warp_sum_f32(float v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
    unsigned mask = 0xffffffffu;
    v += __shfl_down_sync(mask, v, 16);
    v += __shfl_down_sync(mask, v, 8);
    v += __shfl_down_sync(mask, v, 4);
    v += __shfl_down_sync(mask, v, 2);
    v += __shfl_down_sync(mask, v, 1);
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

struct ReadoutCache {
    float inv_div0, inv_divp;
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

__device__ __forceinline__ void readout_forward_atom(
    const float s_acc[42],
    int ti,
    const float* __restrict__ type_emb,
    const float* __restrict__ A1_ptr,
    const float* __restrict__ A2_ptr,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ mean_ptr,
    const float* __restrict__ inv_std_ptr,
    ReadoutCache& rc,
    float s_x0[70]
) {
    const float div0 = sqrtf(s_acc[0] + 0.25f);
    const float divp = sqrtf(s_acc[1] + 0.25f);
    const float inv_div0 = 1.0f / div0;
    const float inv_divp = 1.0f / divp;
    rc.inv_div0 = inv_div0;
    rc.inv_divp = inv_divp;

    float D[70];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float m0 = s_acc[2 + c] * inv_div0;
        rc.M0[c] = m0;
        D[c] = m0;
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) rc.M1[r][c] = s_acc[10 + r * 4 + c] * inv_divp;
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) rc.M2[r][c] = s_acc[10 + (r + 3) * 4 + c] * inv_divp;
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(rc.M1[r][k], __ldg(&A1_ptr[k * 4 + c]), sum);
            rc.V[r][c] = sum;
        }
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(rc.M2[r][k], __ldg(&A2_ptr[k * 4 + c]), sum);
            rc.T2[r][c] = sum;
        }
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float sp0 = 0.0f, sq0 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            sp0 = fmaf(rc.T2[r][k], __ldg(&wp2_ptr[k * 2 + 0]), sp0);
            sq0 = fmaf(rc.T2[r][k], __ldg(&wp2_ptr[k * 2 + 1]), sq0);
        }
        rc.p[r] = sp0;
        rc.q[r] = sq0;
    }

    int t_idx = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int b = a; b < 4; ++b) {
            const float sc = (a == b) ? 1.0f : SQRT2;
            float g1 = 0.0f, g2 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 3; ++r) g1 = fmaf(rc.V[r][a], rc.V[r][b], g1);
            #pragma unroll
            for (int r = 0; r < 5; ++r) g2 = fmaf(rc.T2[r][a], rc.T2[r][b], g2);
            D[8 + t_idx] = g1 * sc;
            D[18 + t_idx] = g2 * sc;
            ++t_idx;
        }
    }

    stf_from_packed(rc.p, rc.Q0);
    stf_from_packed(rc.q, rc.Q1);
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            rc.u0[r][c] = rc.Q0[r][0] * rc.V[0][c] + rc.Q0[r][1] * rc.V[1][c] + rc.Q0[r][2] * rc.V[2][c];
            rc.u1[r][c] = rc.Q1[r][0] * rc.V[0][c] + rc.Q1[r][1] * rc.V[1][c] + rc.Q1[r][2] * rc.V[2][c];
        }
    }

    t_idx = 0;
    #pragma unroll
    for (int a = 0; a < 4; ++a) {
        #pragma unroll
        for (int b = a; b < 4; ++b) {
            const float sc = (a == b) ? C112 : C112_S2;
            float b0 = 0.0f, b1 = 0.0f;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                b0 = fmaf(rc.V[r][a], rc.u0[r][b], b0);
                b1 = fmaf(rc.V[r][a], rc.u1[r][b], b1);
            }
            D[28 + 2 * t_idx + 0] = b0 * sc;
            D[28 + 2 * t_idx + 1] = b1 * sc;
            ++t_idx;
        }
    }

    b222_h(rc.p, rc.p, rc.hpp);
    b222_h(rc.q, rc.q, rc.hqq);
    float b222_0 = 0.0f, b222_1 = 0.0f, b222_2 = 0.0f, b222_3 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        b222_0 = fmaf(rc.hpp[k], rc.p[k], b222_0);
        b222_1 = fmaf(rc.hpp[k], rc.q[k], b222_1);
        b222_2 = fmaf(rc.hqq[k], rc.p[k], b222_2);
        b222_3 = fmaf(rc.hqq[k], rc.q[k], b222_3);
    }
    D[48] = b222_0;
    D[49] = SQRT3 * b222_1;
    D[50] = SQRT3 * b222_2;
    D[51] = b222_3;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        D[52 + c] = rc.u0[0][c] * rc.u0[0][c] + rc.u0[1][c] * rc.u0[1][c] + rc.u0[2][c] * rc.u0[2][c];
        D[56 + c] = rc.u1[0][c] * rc.u1[0][c] + rc.u1[1][c] * rc.u1[1][c] + rc.u1[2][c] * rc.u1[2][c];
    }
    D[60] = div0;
    D[61] = divp;
    const float* te = type_emb + ti * 8;
    #pragma unroll
    for (int c = 0; c < 8; ++c) D[62 + c] = __ldg(&te[c]);

    #pragma unroll
    for (int k = 0; k < 70; ++k) s_x0[k] = (D[k] - __ldg(&mean_ptr[k])) * __ldg(&inv_std_ptr[k]);
}

// Writes 16-byte aligned adj44 layout: [a0, a1, 0, 0, aR0[0..7], aRa[0..7][0..3]]
__device__ __forceinline__ void readout_backward_atom_adj44(
    const ReadoutCache& rc,
    const float s_gD[70],
    const float* __restrict__ A1_ptr,
    const float* __restrict__ A2_ptr,
    const float* __restrict__ wp2_ptr,
    float* __restrict__ adj44
) {
    float g_u0[3][4], g_u1[3][4];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            g_u0[r][c] = 2.0f * rc.u0[r][c] * s_gD[52 + c];
            g_u1[r][c] = 2.0f * rc.u1[r][c] * s_gD[56 + c];
        }
    }

    float tri_b0[10], tri_b1[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        tri_b0[k] = s_gD[28 + 2 * k + 0];
        tri_b1[k] = s_gD[28 + 2 * k + 1];
    }
    float S_b0[4][4], S_b1[4][4];
    sym4_from_tri(tri_b0, C112, C112_S2, S_b0);
    sym4_from_tri(tri_b1, C112, C112_S2, S_b1);

    float g_V[3][4];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gv = 0.0f, du0 = 0.0f, du1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                gv  += rc.u0[r][k] * S_b0[k][c] + rc.u1[r][k] * S_b1[k][c];
                du0 += rc.V[r][k] * S_b0[k][c];
                du1 += rc.V[r][k] * S_b1[k][c];
            }
            g_V[r][c] = gv;
            g_u0[r][c] += du0;
            g_u1[r][c] += du1;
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
                q0 = fmaf(g_u0[a][c], rc.V[b][c], q0);
                q1 = fmaf(g_u1[a][c], rc.V[b][c], q1);
            }
            g_Q0[a][b] = q0;
            g_Q1[a][b] = q1;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            g_V[r][c] += (rc.Q0[r][0] * g_u0[0][c] + rc.Q0[r][1] * g_u0[1][c] + rc.Q0[r][2] * g_u0[2][c])
                       + (rc.Q1[r][0] * g_u1[0][c] + rc.Q1[r][1] * g_u1[1][c] + rc.Q1[r][2] * g_u1[2][c]);
        }
    }

    float g_p[5], g_q[5], hpq[5];
    stf_adjoint(g_Q0, g_p);
    stf_adjoint(g_Q1, g_q);
    b222_h(rc.p, rc.q, hpq);
    const float gb0 = s_gD[48], gb1 = s_gD[49], gb2 = s_gD[50], gb3 = s_gD[51];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        g_p[k] += (3.0f * gb0) * rc.hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * rc.hqq[k];
        g_q[k] += (SQRT3 * gb1) * rc.hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * rc.hqq[k];
    }

    float S_g1[4][4], S_g2[4][4];
    sym4_from_tri(s_gD + 8, 1.0f, SQRT2, S_g1);
    sym4_from_tri(s_gD + 18, 1.0f, SQRT2, S_g2);

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(rc.V[r][k], S_g1[k][c], sum);
            g_V[r][c] += 2.0f * sum;
        }
    }

    float g_T2[5][4];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum = fmaf(rc.T2[r][k], S_g2[k][c], sum);
            g_T2[r][c] = 2.0f * sum + g_p[r] * __ldg(&wp2_ptr[c * 2 + 0]) + g_q[r] * __ldg(&wp2_ptr[c * 2 + 1]);
        }
    }

    const float inv_d0 = rc.inv_div0;
    const float inv_dp = rc.inv_divp;
    float4* out4 = reinterpret_cast<float4*>(adj44);

    float dot_m0 = 0.0f;
    float aR0[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float gm0 = s_gD[c];
        dot_m0 = fmaf(gm0, rc.M0[c], dot_m0);
        aR0[c] = gm0 * inv_d0;
    }
    const float g_div0 = s_gD[60] - dot_m0 * inv_d0;

    float dot_mang = 0.0f;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float rowv[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gm1 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) gm1 = fmaf(g_V[r][k], __ldg(&A1_ptr[c * 4 + k]), gm1);
            dot_mang = fmaf(gm1, rc.M1[r][c], dot_mang);
            rowv[c] = gm1 * inv_dp;
        }
        out4[3 + r] = make_float4(rowv[0], rowv[1], rowv[2], rowv[3]);
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float rowv[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float gm2 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) gm2 = fmaf(g_T2[r][k], __ldg(&A2_ptr[c * 4 + k]), gm2);
            dot_mang = fmaf(gm2, rc.M2[r][c], dot_mang);
            rowv[c] = gm2 * inv_dp;
        }
        out4[6 + r] = make_float4(rowv[0], rowv[1], rowv[2], rowv[3]);
    }
    const float g_divp = s_gD[61] - dot_mang * inv_dp;
    out4[0] = make_float4(g_div0 * inv_d0, 2.0f * g_divp * inv_dp, 0.0f, 0.0f);
    out4[1] = make_float4(aR0[0], aR0[1], aR0[2], aR0[3]);
    out4[2] = make_float4(aR0[4], aR0[5], aR0[6], aR0[7]);
}

}  // namespace

// =================================================================================================
// KERNEL 1 (v13): APB=1/2/4/8 Multi-Atom L2 Weight-Reuse + LDG.E.128 Spline & FiLM + adj44 Stores!
// =================================================================================================
template <int APB>
__global__ __launch_bounds__(96, 4)
void k1_dpa4c_v13_multi_atom(
    const float* __restrict__ coords,
    const int32_t* __restrict__ atype,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ nbr_j,
    const float* __restrict__ nbr_sh,
    const float* __restrict__ spline_tbl,
    const float* __restrict__ gamma_tbl,
    const float* __restrict__ beta_tbl,
    const float* __restrict__ type_emb,
    const float* __restrict__ A1_ptr,
    const float* __restrict__ A2_ptr,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ mean_ptr,
    const float* __restrict__ inv_std_ptr,
    const float* __restrict__ fit_w0,
    const float* __restrict__ fit_b0,
    const float* __restrict__ fit_w1,
    const float* __restrict__ fit_b1,
    const float* __restrict__ fit_w2,
    const float* __restrict__ fit_b2,
    const float* __restrict__ fit_w3,
    const float fit_b3,
    const float* __restrict__ fit_w2_T,
    const float* __restrict__ fit_w1_T,
    const float* __restrict__ fit_w0_T,
    const double* __restrict__ bias_f64,
    float* __restrict__ adj44_out,
    double* __restrict__ y_out,
    const int32_t N,
    const int32_t T_act,
    const int32_t M_BINS
) {
    const int base_i = blockIdx.x * APB;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float s_warp_acc[3][42];
    __shared__ float s_acc[APB][42];
    __shared__ float s_x0[APB][70];
    __shared__ float s_gD[APB][70];
    __shared__ float s_act0[APB][96];
    __shared__ float s_act1[APB][96];
    __shared__ double s_warp_y[APB][3];
    __shared__ ReadoutCache s_rc[APB];

    const float H_STEP = RCUT / static_cast<float>(M_BINS);
    const float INV_H = static_cast<float>(M_BINS) * INV_RCUT;

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int i = base_i + a;
        if (i >= N) continue;
        const int ti = __ldg(&atype[i]);
        const float xi = __ldg(&coords[i * 3 + 0]);
        const float yi = __ldg(&coords[i * 3 + 1]);
        const float zi = __ldg(&coords[i * 3 + 2]);
        const int e_start = __ldg(&row_ptr[i]);
        const int e_end = __ldg(&row_ptr[i + 1]);

        float acc[42];
        #pragma unroll
        for (int k = 0; k < 42; ++k) acc[k] = 0.0f;

        for (int e = e_start + tid; e < e_end; e += 96) {
            const int j = __ldg(&nbr_j[e]);
            const float vx = __ldg(&coords[j * 3 + 0]) + __ldg(&nbr_sh[e * 3 + 0]) - xi;
            const float vy = __ldg(&coords[j * 3 + 1]) + __ldg(&nbr_sh[e * 3 + 1]) - yi;
            const float vz = __ldg(&coords[j * 3 + 2]) + __ldg(&nbr_sh[e * 3 + 2]) - zi;
            const float r2 = vx * vx + vy * vy + vz * vz + EPS_R2;
            if (r2 >= 36.0f) continue;

            const float inv_r = rsqrtf(r2);
            const float r = r2 * inv_r;
            if (r >= RCUT) continue;
            const float ux = vx * inv_r;
            const float uy = vy * inv_r;
            const float uz = vz * inv_r;

            const float u_cut = fminf(fmaxf((RCUT - r) * INV_RCUT, 0.0f), 1.0f);
            const float x = 1.0f - u_cut;
            const float u2 = u_cut * u_cut;
            const float u4 = u2 * u2;
            const float env = u4 * (1.0f + x * (4.0f + x * (10.0f + x * (20.0f + x * 35.0f))));
            if (env <= 0.0f) continue;

            const float e2 = env * env;
            acc[0] += e2;
            acc[1] += e2 * e2;

            int b_idx = static_cast<int>(floorf(r * INV_H));
            b_idx = max(0, min(b_idx, M_BINS - 1));
            const float u_sp = (r - static_cast<float>(b_idx) * H_STEP) * INV_H;

            // 8 x float4 LDG.E.128 spline load + 4 x float4 LDG.E.128 FiLM load!
            const float4* sp4 = reinterpret_cast<const float4*>(spline_tbl + b_idx * 32);
            const float4 c0_lo = __ldg(&sp4[0]), c0_hi = __ldg(&sp4[1]);
            const float4 c1_lo = __ldg(&sp4[2]), c1_hi = __ldg(&sp4[3]);
            const float4 c2_lo = __ldg(&sp4[4]), c2_hi = __ldg(&sp4[5]);
            const float4 c3_lo = __ldg(&sp4[6]), c3_hi = __ldg(&sp4[7]);

            const int tj = __ldg(&atype[j]);
            const int pid = ti * T_act + tj;
            const float4* gam4 = reinterpret_cast<const float4*>(gamma_tbl + pid * 8);
            const float4* bet4 = reinterpret_cast<const float4*>(beta_tbl + pid * 8);
            const float4 g_lo = __ldg(&gam4[0]), g_hi = __ldg(&gam4[1]);
            const float4 b_lo = __ldg(&bet4[0]), b_hi = __ldg(&bet4[1]);

            const float r0 = fmaf(fmaf(fmaf(c3_lo.x, u_sp, c2_lo.x), u_sp, c1_lo.x), u_sp, c0_lo.x);
            const float r1 = fmaf(fmaf(fmaf(c3_lo.y, u_sp, c2_lo.y), u_sp, c1_lo.y), u_sp, c0_lo.y);
            const float r2v = fmaf(fmaf(fmaf(c3_lo.z, u_sp, c2_lo.z), u_sp, c1_lo.z), u_sp, c0_lo.z);
            const float r3 = fmaf(fmaf(fmaf(c3_lo.w, u_sp, c2_lo.w), u_sp, c1_lo.w), u_sp, c0_lo.w);
            const float r4 = fmaf(fmaf(fmaf(c3_hi.x, u_sp, c2_hi.x), u_sp, c1_hi.x), u_sp, c0_hi.x);
            const float r5 = fmaf(fmaf(fmaf(c3_hi.y, u_sp, c2_hi.y), u_sp, c1_hi.y), u_sp, c0_hi.y);
            const float r6 = fmaf(fmaf(fmaf(c3_hi.z, u_sp, c2_hi.z), u_sp, c1_hi.z), u_sp, c0_hi.z);
            const float r7 = fmaf(fmaf(fmaf(c3_hi.w, u_sp, c2_hi.w), u_sp, c1_hi.w), u_sp, c0_hi.w);

            const float phi0 = fmaf(r0, g_lo.x, b_lo.x) * env;
            const float phi1 = fmaf(r1, g_lo.y, b_lo.y) * env;
            const float phi2 = fmaf(r2v, g_lo.z, b_lo.z) * env;
            const float phi3 = fmaf(r3, g_lo.w, b_lo.w) * env;
            acc[2] += phi0; acc[3] += phi1; acc[4] += phi2; acc[5] += phi3;
            acc[6] += fmaf(r4, g_hi.x, b_hi.x) * env;
            acc[7] += fmaf(r5, g_hi.y, b_hi.y) * env;
            acc[8] += fmaf(r6, g_hi.z, b_hi.z) * env;
            acc[9] += fmaf(r7, g_hi.w, b_hi.w) * env;

            const float snorm = ux * ux + uy * uy + uz * uz;
            const float B[8] = {
                ux, uy, uz,
                SQRT3 * ux * uy,
                SQRT3 * uy * uz,
                0.5f * (3.0f * uz * uz - snorm),
                SQRT3 * ux * uz,
                HALF_SQRT3 * (ux * ux - uy * uy)
            };
            const float p0 = phi0 * env, p1 = phi1 * env, p2 = phi2 * env, p3 = phi3 * env;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float bm = B[m];
                acc[10 + m * 4 + 0] = fmaf(bm, p0, acc[10 + m * 4 + 0]);
                acc[10 + m * 4 + 1] = fmaf(bm, p1, acc[10 + m * 4 + 1]);
                acc[10 + m * 4 + 2] = fmaf(bm, p2, acc[10 + m * 4 + 2]);
                acc[10 + m * 4 + 3] = fmaf(bm, p3, acc[10 + m * 4 + 3]);
            }
        }

        #pragma unroll
        for (int k = 0; k < 42; ++k) {
            const float wsum = warp_sum_f32(acc[k]);
            if (lane_id == 0) s_warp_acc[warp_id][k] = wsum;
        }
        __syncthreads();
        if (tid < 42) {
            s_acc[a][tid] = s_warp_acc[0][tid] + s_warp_acc[1][tid] + s_warp_acc[2][tid];
        }
        __syncthreads();
    }

    if (tid < APB) {
        const int i = base_i + tid;
        if (i < N) {
            readout_forward_atom(
                s_acc[tid], __ldg(&atype[i]),
                type_emb, A1_ptr, A2_ptr, wp2_ptr, mean_ptr, inv_std_ptr,
                s_rc[tid], s_x0[tid]
            );
        } else {
            #pragma unroll
            for (int k = 0; k < 70; ++k) s_x0[tid][k] = 0.0f;
        }
    }
    __syncthreads();

    float z0[APB], s0[APB], h0[APB];
    const float b0_t = __ldg(&fit_b0[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z0[a] = b0_t;
    #pragma unroll 7
    for (int k = 0; k < 70; ++k) {
        const float w = __ldg(&fit_w0[k * 96 + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z0[a] = fmaf(s_x0[a][k], w, z0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s0[a] = 1.0f / (1.0f + expf(-z0[a]));
        h0[a] = z0[a] * s0[a];
        s_act0[a][tid] = h0[a];
    }
    __syncthreads();

    float z1[APB], s1[APB], h1[APB];
    const float b1_t = __ldg(&fit_b1[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z1[a] = b1_t;
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) {
        const float w = __ldg(&fit_w1[k * 96 + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z1[a] = fmaf(s_act0[a][k], w, z1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s1[a] = 1.0f / (1.0f + expf(-z1[a]));
        h1[a] = z1[a] * s1[a] + h0[a];
        s_act1[a][tid] = h1[a];
    }
    __syncthreads();

    float z2[APB], s2[APB], h2[APB];
    const float b2_t = __ldg(&fit_b2[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) z2[a] = b2_t;
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) {
        const float w = __ldg(&fit_w2[k * 96 + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) z2[a] = fmaf(s_act1[a][k], w, z2[a]);
    }
    const float w3_t = __ldg(&fit_w3[tid]);
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s2[a] = 1.0f / (1.0f + expf(-z2[a]));
        h2[a] = z2[a] * s2[a] + h1[a];
        const double wy = warp_sum_f64(static_cast<double>(h2[a] * w3_t));
        if (lane_id == 0) s_warp_y[a][warp_id] = wy;
        s_act0[a][tid] = w3_t * (s2[a] * (1.0f + z2[a] * (1.0f - s2[a])));
    }
    __syncthreads();

    if (tid < APB) {
        const int i = base_i + tid;
        if (i < N) {
            const int ti = __ldg(&atype[i]);
            y_out[i] = (s_warp_y[tid][0] + s_warp_y[tid][1] + s_warp_y[tid][2])
                     + static_cast<double>(fit_b3) + __ldg(&bias_f64[ti]);
        }
    }

    float g_h1[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) g_h1[a] = w3_t;
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) {
        const float w = __ldg(&fit_w2_T[k * 96 + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) g_h1[a] = fmaf(s_act0[a][k], w, g_h1[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) s_act1[a][tid] = g_h1[a] * (s1[a] * (1.0f + z1[a] * (1.0f - s1[a])));
    __syncthreads();

    float g_h0[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) g_h0[a] = g_h1[a];
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) {
        const float w = __ldg(&fit_w1_T[k * 96 + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) g_h0[a] = fmaf(s_act1[a][k], w, g_h0[a]);
    }
    #pragma unroll
    for (int a = 0; a < APB; ++a) s_act0[a][tid] = g_h0[a] * (s0[a] * (1.0f + z0[a] * (1.0f - s0[a])));
    __syncthreads();

    if (tid < 70) {
        const float istd = __ldg(&inv_std_ptr[tid]);
        float gx[APB];
        #pragma unroll
        for (int a = 0; a < APB; ++a) gx[a] = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 96; ++k) {
            const float w = __ldg(&fit_w0_T[k * 70 + tid]);
            #pragma unroll
            for (int a = 0; a < APB; ++a) gx[a] = fmaf(s_act0[a][k], w, gx[a]);
        }
        #pragma unroll
        for (int a = 0; a < APB; ++a) s_gD[a][tid] = gx[a] * istd;
    }
    __syncthreads();

    if (tid < APB) {
        const int i = base_i + tid;
        if (i < N) {
            readout_backward_atom_adj44(s_rc[tid], s_gD[tid], A1_ptr, A2_ptr, wp2_ptr, adj44_out + i * ADJ_STRIDE);
        }
    }
}

// =================================================================================================
// KERNEL 2 (v13): 64-Thread LDG.E.128 + Parity-Fused Pair Force Pullback (0-ULP Exact Symmetry!)
//   11 x float4 adj44 gather + 8 x float4 spline load + ONE B[8] + ONE angular/tangent projection!
// =================================================================================================
__global__ __launch_bounds__(64, 12)
void k2_dpa4c_v13_bwd_forces_vec128(
    const float* __restrict__ coords,
    const int32_t* __restrict__ atype,
    const int32_t* __restrict__ row_ptr,
    const int32_t* __restrict__ nbr_j,
    const float* __restrict__ nbr_sh,
    const float* __restrict__ spline_tbl,
    const float* __restrict__ gamma_tbl,
    const float* __restrict__ beta_tbl,
    const float* __restrict__ adj44_in,
    float* __restrict__ F_out,
    const int32_t N,
    const int32_t T_act,
    const int32_t M_BINS
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float4 s_ai[11];
    __shared__ float s_warp_f[2][3];

    if (tid < 11) {
        const float4* ai4 = reinterpret_cast<const float4*>(adj44_in + i * ADJ_STRIDE);
        s_ai[tid] = __ldg(&ai4[tid]);
    }
    __syncthreads();

    const int ti = __ldg(&atype[i]);
    const float xi = __ldg(&coords[i * 3 + 0]);
    const float yi = __ldg(&coords[i * 3 + 1]);
    const float zi = __ldg(&coords[i * 3 + 2]);
    const int e_start = __ldg(&row_ptr[i]);
    const int e_end = __ldg(&row_ptr[i + 1]);
    const float H_STEP = RCUT / static_cast<float>(M_BINS);
    const float INV_H = static_cast<float>(M_BINS) * INV_RCUT;

    const float ai_a0 = s_ai[0].x, ai_a1 = s_ai[0].y;
    const float4 ai_r0_lo = s_ai[1], ai_r0_hi = s_ai[2];

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int e = e_start + tid; e < e_end; e += 64) {
        const int j = __ldg(&nbr_j[e]);
        const float vx = __ldg(&coords[j * 3 + 0]) + __ldg(&nbr_sh[e * 3 + 0]) - xi;
        const float vy = __ldg(&coords[j * 3 + 1]) + __ldg(&nbr_sh[e * 3 + 1]) - yi;
        const float vz = __ldg(&coords[j * 3 + 2]) + __ldg(&nbr_sh[e * 3 + 2]) - zi;
        const float r2 = vx * vx + vy * vy + vz * vz + EPS_R2;
        if (r2 >= 36.0f) continue;

        const float inv_r = rsqrtf(r2);
        const float r = r2 * inv_r;
        if (r >= RCUT) continue;
        const float ux = vx * inv_r;
        const float uy = vy * inv_r;
        const float uz = vz * inv_r;

        const float u_cut = fminf(fmaxf((RCUT - r) * INV_RCUT, 0.0f), 1.0f);
        const float x = 1.0f - u_cut;
        const float u2 = u_cut * u_cut;
        const float u3 = u2 * u_cut;
        const float u4 = u2 * u2;
        const float x2 = x * x;
        const float x4 = x2 * x2;
        const float env = u4 * (1.0f + x * (4.0f + x * (10.0f + x * (20.0f + x * 35.0f))));
        if (env <= 0.0f) continue;
        const float denv_dr = (-280.0f * INV_RCUT) * x4 * u3;
        const float e3 = env * env * env;

        int b_idx = static_cast<int>(floorf(r * INV_H));
        b_idx = max(0, min(b_idx, M_BINS - 1));
        const float u_sp = (r - static_cast<float>(b_idx) * H_STEP) * INV_H;

        // 8 x float4 LDG.E.128 spline load
        const float4* sp4 = reinterpret_cast<const float4*>(spline_tbl + b_idx * 32);
        const float4 c0_lo = __ldg(&sp4[0]), c0_hi = __ldg(&sp4[1]);
        const float4 c1_lo = __ldg(&sp4[2]), c1_hi = __ldg(&sp4[3]);
        const float4 c2_lo = __ldg(&sp4[4]), c2_hi = __ldg(&sp4[5]);
        const float4 c3_lo = __ldg(&sp4[6]), c3_hi = __ldg(&sp4[7]);

        float rad[8], drad[8];
        rad[0]  = fmaf(fmaf(fmaf(c3_lo.x, u_sp, c2_lo.x), u_sp, c1_lo.x), u_sp, c0_lo.x);
        drad[0] = fmaf(fmaf(3.0f * c3_lo.x, u_sp, 2.0f * c2_lo.x), u_sp, c1_lo.x) * INV_H;
        rad[1]  = fmaf(fmaf(fmaf(c3_lo.y, u_sp, c2_lo.y), u_sp, c1_lo.y), u_sp, c0_lo.y);
        drad[1] = fmaf(fmaf(3.0f * c3_lo.y, u_sp, 2.0f * c2_lo.y), u_sp, c1_lo.y) * INV_H;
        rad[2]  = fmaf(fmaf(fmaf(c3_lo.z, u_sp, c2_lo.z), u_sp, c1_lo.z), u_sp, c0_lo.z);
        drad[2] = fmaf(fmaf(3.0f * c3_lo.z, u_sp, 2.0f * c2_lo.z), u_sp, c1_lo.z) * INV_H;
        rad[3]  = fmaf(fmaf(fmaf(c3_lo.w, u_sp, c2_lo.w), u_sp, c1_lo.w), u_sp, c0_lo.w);
        drad[3] = fmaf(fmaf(3.0f * c3_lo.w, u_sp, 2.0f * c2_lo.w), u_sp, c1_lo.w) * INV_H;
        rad[4]  = fmaf(fmaf(fmaf(c3_hi.x, u_sp, c2_hi.x), u_sp, c1_hi.x), u_sp, c0_hi.x);
        drad[4] = fmaf(fmaf(3.0f * c3_hi.x, u_sp, 2.0f * c2_hi.x), u_sp, c1_hi.x) * INV_H;
        rad[5]  = fmaf(fmaf(fmaf(c3_hi.y, u_sp, c2_hi.y), u_sp, c1_hi.y), u_sp, c0_hi.y);
        drad[5] = fmaf(fmaf(3.0f * c3_hi.y, u_sp, 2.0f * c2_hi.y), u_sp, c1_hi.y) * INV_H;
        rad[6]  = fmaf(fmaf(fmaf(c3_hi.z, u_sp, c2_hi.z), u_sp, c1_hi.z), u_sp, c0_hi.z);
        drad[6] = fmaf(fmaf(3.0f * c3_hi.z, u_sp, 2.0f * c2_hi.z), u_sp, c1_hi.z) * INV_H;
        rad[7]  = fmaf(fmaf(fmaf(c3_hi.w, u_sp, c2_hi.w), u_sp, c1_hi.w), u_sp, c0_hi.w);
        drad[7] = fmaf(fmaf(3.0f * c3_hi.w, u_sp, 2.0f * c2_hi.w), u_sp, c1_hi.w) * INV_H;

        const int tj = __ldg(&atype[j]);
        const int pid_ij = ti * T_act + tj;
        const int pid_ji = tj * T_act + ti;

        // 4 x float4 LDG.E.128 FiLM loads for BOTH (i,j) and (j,i)
        const float4* gij4 = reinterpret_cast<const float4*>(gamma_tbl + pid_ij * 8);
        const float4* bij4 = reinterpret_cast<const float4*>(beta_tbl + pid_ij * 8);
        const float4* gji4 = reinterpret_cast<const float4*>(gamma_tbl + pid_ji * 8);
        const float4* bji4 = reinterpret_cast<const float4*>(beta_tbl + pid_ji * 8);

        const float4 gij_lo = __ldg(&gij4[0]), gij_hi = __ldg(&gij4[1]);
        const float4 bij_lo = __ldg(&bij4[0]), bij_hi = __ldg(&bij4[1]);
        const float4 gji_lo = __ldg(&gji4[0]), gji_hi = __ldg(&gji4[1]);
        const float4 bji_lo = __ldg(&bji4[0]), bji_hi = __ldg(&bji4[1]);

        float pr_ij[8], ph_ij[8], pr_ji[8], ph_ji[8];
        pr_ij[0] = fmaf(rad[0], gij_lo.x, bij_lo.x); ph_ij[0] = pr_ij[0] * env;
        pr_ij[1] = fmaf(rad[1], gij_lo.y, bij_lo.y); ph_ij[1] = pr_ij[1] * env;
        pr_ij[2] = fmaf(rad[2], gij_lo.z, bij_lo.z); ph_ij[2] = pr_ij[2] * env;
        pr_ij[3] = fmaf(rad[3], gij_lo.w, bij_lo.w); ph_ij[3] = pr_ij[3] * env;
        pr_ij[4] = fmaf(rad[4], gij_hi.x, bij_hi.x); ph_ij[4] = pr_ij[4] * env;
        pr_ij[5] = fmaf(rad[5], gij_hi.y, bij_hi.y); ph_ij[5] = pr_ij[5] * env;
        pr_ij[6] = fmaf(rad[6], gij_hi.z, bij_hi.z); ph_ij[6] = pr_ij[6] * env;
        pr_ij[7] = fmaf(rad[7], gij_hi.w, bij_hi.w); ph_ij[7] = pr_ij[7] * env;

        pr_ji[0] = fmaf(rad[0], gji_lo.x, bji_lo.x); ph_ji[0] = pr_ji[0] * env;
        pr_ji[1] = fmaf(rad[1], gji_lo.y, bji_lo.y); ph_ji[1] = pr_ji[1] * env;
        pr_ji[2] = fmaf(rad[2], gji_lo.z, bji_lo.z); ph_ji[2] = pr_ji[2] * env;
        pr_ji[3] = fmaf(rad[3], gji_lo.w, bji_lo.w); ph_ji[3] = pr_ji[3] * env;
        pr_ji[4] = fmaf(rad[4], gji_hi.x, bji_hi.x); ph_ji[4] = pr_ji[4] * env;
        pr_ji[5] = fmaf(rad[5], gji_hi.y, bji_hi.y); ph_ji[5] = pr_ji[5] * env;
        pr_ji[6] = fmaf(rad[6], gji_hi.z, bji_hi.z); ph_ji[6] = pr_ji[6] * env;
        pr_ji[7] = fmaf(rad[7], gji_hi.w, bji_hi.w); ph_ji[7] = pr_ji[7] * env;

        // Compute B[8] ONCE; exact parity B(-u) = (-B0,-B1,-B2, +B3..+B7)!
        const float snorm = ux * ux + uy * uy + uz * uz;
        const float B[8] = {
            ux, uy, uz,
            SQRT3 * ux * uy,
            SQRT3 * uy * uz,
            0.5f * (3.0f * uz * uz - snorm),
            SQRT3 * ux * uz,
            HALF_SQRT3 * (ux * ux - uy * uy)
        };

        // 11 x float4 LDG.E.128 load of atom j's adj44!
        const float4* aj4 = reinterpret_cast<const float4*>(adj44_in + j * ADJ_STRIDE);
        const float4 aj_h = __ldg(&aj4[0]);
        const float4 aj_r0_lo = __ldg(&aj4[1]);
        const float4 aj_r0_hi = __ldg(&aj4[2]);

        float gp4_ij[4] = {0, 0, 0, 0};
        float gp4_ji[4] = {0, 0, 0, 0};
        float combB[8];  // l=1: (gB_ij - gB_ji); l=2: (gB_ij + gB_ji)

        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float bm = B[m];
            const float bm_ji = (m < 3) ? -bm : bm;
            const float4 rai = s_ai[3 + m];
            const float4 raj = __ldg(&aj4[3 + m]);

            gp4_ij[0] = fmaf(rai.x, bm, gp4_ij[0]);
            gp4_ij[1] = fmaf(rai.y, bm, gp4_ij[1]);
            gp4_ij[2] = fmaf(rai.z, bm, gp4_ij[2]);
            gp4_ij[3] = fmaf(rai.w, bm, gp4_ij[3]);
            const float gB_ij = (rai.x * ph_ij[0] + rai.y * ph_ij[1] + rai.z * ph_ij[2] + rai.w * ph_ij[3]) * env;

            gp4_ji[0] = fmaf(raj.x, bm_ji, gp4_ji[0]);
            gp4_ji[1] = fmaf(raj.y, bm_ji, gp4_ji[1]);
            gp4_ji[2] = fmaf(raj.z, bm_ji, gp4_ji[2]);
            gp4_ji[3] = fmaf(raj.w, bm_ji, gp4_ji[3]);
            const float gB_ji = (raj.x * ph_ji[0] + raj.y * ph_ji[1] + raj.z * ph_ji[2] + raj.w * ph_ji[3]) * env;

            combB[m] = (m < 3) ? (gB_ij - gB_ji) : (gB_ij + gB_ji);
        }

        // Combined radial derivative g_r_sum = g_r_ij + g_r_ji
        const float ar_ij[8] = {ai_r0_lo.x, ai_r0_lo.y, ai_r0_lo.z, ai_r0_lo.w, ai_r0_hi.x, ai_r0_hi.y, ai_r0_hi.z, ai_r0_hi.w};
        const float ar_ji[8] = {aj_r0_lo.x, aj_r0_lo.y, aj_r0_lo.z, aj_r0_lo.w, aj_r0_hi.x, aj_r0_hi.y, aj_r0_hi.z, aj_r0_hi.w};
        const float gm_ij[8] = {gij_lo.x, gij_lo.y, gij_lo.z, gij_lo.w, gij_hi.x, gij_hi.y, gij_hi.z, gij_hi.w};
        const float gm_ji[8] = {gji_lo.x, gji_lo.y, gji_lo.z, gji_lo.w, gji_hi.x, gji_hi.y, gji_hi.z, gji_hi.w};

        float sum_gphi_raw = 0.0f;
        float sum_grad_drad = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float gp_i = ar_ij[c] + (c < 4 ? env * gp4_ij[c] : 0.0f);
            const float gp_j = ar_ji[c] + (c < 4 ? env * gp4_ji[c] : 0.0f);
            sum_gphi_raw = fmaf(gp_i, pr_ij[c], fmaf(gp_j, pr_ji[c], sum_gphi_raw));
            sum_grad_drad = fmaf((gp_i * gm_ij[c] + gp_j * gm_ji[c]) * env, drad[c], sum_grad_drad);
        }
        const float g_env_sum = sum_gphi_raw
            + (gp4_ij[0] * ph_ij[0] + gp4_ij[1] * ph_ij[1] + gp4_ij[2] * ph_ij[2] + gp4_ij[3] * ph_ij[3])
            + (gp4_ji[0] * ph_ji[0] + gp4_ji[1] * ph_ji[1] + gp4_ji[2] * ph_ji[2] + gp4_ji[3] * ph_ji[3])
            + (ai_a0 + aj_h.x) * env
            + (ai_a1 + aj_h.y) * e3;

        const float g_r_sum = fmaf(g_env_sum, denv_dr, sum_grad_drad);

        // ONE single angular gradient + tangent projection for (g_ij - g_ji)!
        const float g_ux = combB[0] + SQRT3 * combB[3] * uy - combB[5] * ux + SQRT3 * combB[6] * uz + SQRT3 * combB[7] * ux;
        const float g_uy = combB[1] + SQRT3 * combB[3] * ux + SQRT3 * combB[4] * uz - combB[5] * uy - SQRT3 * combB[7] * uy;
        const float g_uz = combB[2] + SQRT3 * combB[4] * uy + 2.0f * combB[5] * uz + SQRT3 * combB[6] * ux;

        const float gu_dot_u = g_ux * ux + g_uy * uy + g_uz * uz;
        fx += fmaf(g_r_sum, ux, (g_ux - gu_dot_u * ux) * inv_r);
        fy += fmaf(g_r_sum, uy, (g_uy - gu_dot_u * uy) * inv_r);
        fz += fmaf(g_r_sum, uz, (g_uz - gu_dot_u * uz) * inv_r);
    }

    fx = warp_sum_f32(fx);
    fy = warp_sum_f32(fy);
    fz = warp_sum_f32(fz);
    if (lane_id == 0) {
        s_warp_f[warp_id][0] = fx;
        s_warp_f[warp_id][1] = fy;
        s_warp_f[warp_id][2] = fz;
    }
    __syncthreads();
    if (tid == 0) {
        F_out[i * 3 + 0] = s_warp_f[0][0] + s_warp_f[1][0];
        F_out[i * 3 + 1] = s_warp_f[0][1] + s_warp_f[1][1];
        F_out[i * 3 + 2] = s_warp_f[0][2] + s_warp_f[1][2];
    }
}


// =================================================================================================
// KERNELS 6A..6F: Native CUDA O(N) Linked-Cell & Direct-MIC Periodic Verlet CSR Neighbor Builder!
//   Eliminates O(N^2) `[N, N, 3]` allocation (3.2 GB at N=16,385) and `argsort`/`nonzero` overhead!
// =================================================================================================
__global__ void k6_direct_mic_count(
    const float* __restrict__ coords,
    const float* __restrict__ box,      // [9] row-major
    const float* __restrict__ box_inv,  // [9] row-major
    int32_t* __restrict__ deg_out,      // [N]
    const int32_t N,
    const float r_skin2
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const float xi = __ldg(&coords[i * 3 + 0]);
    const float yi = __ldg(&coords[i * 3 + 1]);
    const float zi = __ldg(&coords[i * 3 + 2]);

    const float b00 = box[0], b01 = box[1], b02 = box[2];
    const float b10 = box[3], b11 = box[4], b12 = box[5];
    const float b20 = box[6], b21 = box[7], b22 = box[8];
    const float bi00 = box_inv[0], bi01 = box_inv[1], bi02 = box_inv[2];
    const float bi10 = box_inv[3], bi11 = box_inv[4], bi12 = box_inv[5];
    const float bi20 = box_inv[6], bi21 = box_inv[7], bi22 = box_inv[8];

    int cnt = 0;
    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        const float rx = __ldg(&coords[j * 3 + 0]) - xi;
        const float ry = __ldg(&coords[j * 3 + 1]) - yi;
        const float rz = __ldg(&coords[j * 3 + 2]) - zi;
        const float s0 = -rintf(rx * bi00 + ry * bi10 + rz * bi20);
        const float s1 = -rintf(rx * bi01 + ry * bi11 + rz * bi21);
        const float s2 = -rintf(rx * bi02 + ry * bi12 + rz * bi22);
        const float dx = rx + (s0 * b00 + s1 * b10 + s2 * b20);
        const float dy = ry + (s0 * b01 + s1 * b11 + s2 * b21);
        const float dz = rz + (s0 * b02 + s1 * b12 + s2 * b22);
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1.0e-10f && d2 < r_skin2) ++cnt;
    }
    __shared__ int s_cnt[4];
    unsigned mask = 0xffffffffu;
    cnt += __shfl_down_sync(mask, cnt, 16);
    cnt += __shfl_down_sync(mask, cnt, 8);
    cnt += __shfl_down_sync(mask, cnt, 4);
    cnt += __shfl_down_sync(mask, cnt, 2);
    cnt += __shfl_down_sync(mask, cnt, 1);
    if ((tid & 31) == 0) s_cnt[tid >> 5] = cnt;
    __syncthreads();
    if (tid == 0) deg_out[i] = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
}

__global__ void k6_direct_mic_fill(
    const float* __restrict__ coords,
    const float* __restrict__ box,
    const float* __restrict__ box_inv,
    const int32_t* __restrict__ row_ptr,
    int32_t* __restrict__ nbr_j,
    float* __restrict__ nbr_sh,
    const int32_t N,
    const float r_skin2
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    __shared__ int s_cursor;
    if (tid == 0) s_cursor = row_ptr[i];
    __syncthreads();

    const float xi = __ldg(&coords[i * 3 + 0]);
    const float yi = __ldg(&coords[i * 3 + 1]);
    const float zi = __ldg(&coords[i * 3 + 2]);

    const float b00 = box[0], b01 = box[1], b02 = box[2];
    const float b10 = box[3], b11 = box[4], b12 = box[5];
    const float b20 = box[6], b21 = box[7], b22 = box[8];
    const float bi00 = box_inv[0], bi01 = box_inv[1], bi02 = box_inv[2];
    const float bi10 = box_inv[3], bi11 = box_inv[4], bi12 = box_inv[5];
    const float bi20 = box_inv[6], bi21 = box_inv[7], bi22 = box_inv[8];

    for (int j = tid; j < N; j += blockDim.x) {
        if (j == i) continue;
        const float rx = __ldg(&coords[j * 3 + 0]) - xi;
        const float ry = __ldg(&coords[j * 3 + 1]) - yi;
        const float rz = __ldg(&coords[j * 3 + 2]) - zi;
        const float s0 = -rintf(rx * bi00 + ry * bi10 + rz * bi20);
        const float s1 = -rintf(rx * bi01 + ry * bi11 + rz * bi21);
        const float s2 = -rintf(rx * bi02 + ry * bi12 + rz * bi22);
        const float shx = s0 * b00 + s1 * b10 + s2 * b20;
        const float shy = s0 * b01 + s1 * b11 + s2 * b21;
        const float shz = s0 * b02 + s1 * b12 + s2 * b22;
        const float dx = rx + shx;
        const float dy = ry + shy;
        const float dz = rz + shz;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > 1.0e-10f && d2 < r_skin2) {
            const int pos = atomicAdd(&s_cursor, 1);
            nbr_j[pos] = j;
            nbr_sh[pos * 3 + 0] = shx;
            nbr_sh[pos * 3 + 1] = shy;
            nbr_sh[pos * 3 + 2] = shz;
        }
    }
}

__device__ __forceinline__ void atom_cell_coords(
    float x, float y, float z,
    const float* __restrict__ box_inv,
    int nx, int ny, int nz,
    int& cx, int& cy, int& cz
) {
    float f0 = x * box_inv[0] + y * box_inv[3] + z * box_inv[6];
    float f1 = x * box_inv[1] + y * box_inv[4] + z * box_inv[7];
    float f2 = x * box_inv[2] + y * box_inv[5] + z * box_inv[8];
    f0 -= floorf(f0); if (f0 >= 1.0f || f0 < 0.0f) f0 = 0.0f;
    f1 -= floorf(f1); if (f1 >= 1.0f || f1 < 0.0f) f1 = 0.0f;
    f2 -= floorf(f2); if (f2 >= 1.0f || f2 < 0.0f) f2 = 0.0f;
    cx = min(nx - 1, max(0, static_cast<int>(f0 * nx)));
    cy = min(ny - 1, max(0, static_cast<int>(f1 * ny)));
    cz = min(nz - 1, max(0, static_cast<int>(f2 * nz)));
}

__global__ void k6a_cell_count(
    const float* __restrict__ coords,
    const float* __restrict__ box_inv,
    int32_t* __restrict__ atom_cell,
    int32_t* __restrict__ cell_cnt,
    int32_t N, int32_t nx, int32_t ny, int32_t nz
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    int cx, cy, cz;
    atom_cell_coords(coords[i * 3 + 0], coords[i * 3 + 1], coords[i * 3 + 2], box_inv, nx, ny, nz, cx, cy, cz);
    const int cid = (cx * ny + cy) * nz + cz;
    atom_cell[i] = cid;
    atomicAdd(&cell_cnt[cid], 1);
}

__global__ void k6b_cell_scatter(
    const int32_t* __restrict__ atom_cell,
    int32_t* __restrict__ cell_cursor,
    int32_t* __restrict__ cell_atoms,
    int32_t N
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const int cid = atom_cell[i];
    const int pos = atomicAdd(&cell_cursor[cid], 1);
    cell_atoms[pos] = i;
}

__global__ void k6c_cell_count_nbrs(
    const float* __restrict__ coords,
    const float* __restrict__ box,
    const float* __restrict__ box_inv,
    const int32_t* __restrict__ cell_off,
    const int32_t* __restrict__ cell_atoms,
    int32_t* __restrict__ deg_out,
    int32_t N, int32_t nx, int32_t ny, int32_t nz, float r_skin2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float xi = __ldg(&coords[i * 3 + 0]);
    const float yi = __ldg(&coords[i * 3 + 1]);
    const float zi = __ldg(&coords[i * 3 + 2]);
    int cx, cy, cz;
    atom_cell_coords(xi, yi, zi, box_inv, nx, ny, nz, cx, cy, cz);

    const float b00 = box[0], b01 = box[1], b02 = box[2];
    const float b10 = box[3], b11 = box[4], b12 = box[5];
    const float b20 = box[6], b21 = box[7], b22 = box[8];
    const float bi00 = box_inv[0], bi01 = box_inv[1], bi02 = box_inv[2];
    const float bi10 = box_inv[3], bi11 = box_inv[4], bi12 = box_inv[5];
    const float bi20 = box_inv[6], bi21 = box_inv[7], bi22 = box_inv[8];

    const int dx0 = (nx >= 3) ? -1 : 0, dx1 = (nx >= 3) ? 1 : 0;
    const int dy0 = (ny >= 3) ? -1 : 0, dy1 = (ny >= 3) ? 1 : 0;
    const int dz0 = (nz >= 3) ? -1 : 0, dz1 = (nz >= 3) ? 1 : 0;

    int cnt = 0;
    for (int ox = dx0; ox <= dx1; ++ox) {
        const int ncx = (cx + ox + nx) % nx;
        for (int oy = dy0; oy <= dy1; ++oy) {
            const int ncy = (cy + oy + ny) % ny;
            for (int oz = dz0; oz <= dz1; ++oz) {
                const int ncz = (cz + oz + nz) % nz;
                const int ncid = (ncx * ny + ncy) * nz + ncz;
                const int p0 = cell_off[ncid];
                const int p1 = cell_off[ncid + 1];
                for (int p = p0; p < p1; ++p) {
                    const int j = cell_atoms[p];
                    if (j == i) continue;
                    const float rx = __ldg(&coords[j * 3 + 0]) - xi;
                    const float ry = __ldg(&coords[j * 3 + 1]) - yi;
                    const float rz = __ldg(&coords[j * 3 + 2]) - zi;
                    const float s0 = -rintf(rx * bi00 + ry * bi10 + rz * bi20);
                    const float s1 = -rintf(rx * bi01 + ry * bi11 + rz * bi21);
                    const float s2 = -rintf(rx * bi02 + ry * bi12 + rz * bi22);
                    const float dx = rx + (s0 * b00 + s1 * b10 + s2 * b20);
                    const float dy = ry + (s0 * b01 + s1 * b11 + s2 * b21);
                    const float dz = rz + (s0 * b02 + s1 * b12 + s2 * b22);
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > 1.0e-10f && d2 < r_skin2) ++cnt;
                }
            }
        }
    }
    deg_out[i] = cnt;
}

__global__ void k6d_cell_fill_nbrs(
    const float* __restrict__ coords,
    const float* __restrict__ box,
    const float* __restrict__ box_inv,
    const int32_t* __restrict__ cell_off,
    const int32_t* __restrict__ cell_atoms,
    const int32_t* __restrict__ row_ptr,
    int32_t* __restrict__ nbr_j,
    float* __restrict__ nbr_sh,
    int32_t N, int32_t nx, int32_t ny, int32_t nz, float r_skin2
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float xi = __ldg(&coords[i * 3 + 0]);
    const float yi = __ldg(&coords[i * 3 + 1]);
    const float zi = __ldg(&coords[i * 3 + 2]);
    int cx, cy, cz;
    atom_cell_coords(xi, yi, zi, box_inv, nx, ny, nz, cx, cy, cz);

    const float b00 = box[0], b01 = box[1], b02 = box[2];
    const float b10 = box[3], b11 = box[4], b12 = box[5];
    const float b20 = box[6], b21 = box[7], b22 = box[8];
    const float bi00 = box_inv[0], bi01 = box_inv[1], bi02 = box_inv[2];
    const float bi10 = box_inv[3], bi11 = box_inv[4], bi12 = box_inv[5];
    const float bi20 = box_inv[6], bi21 = box_inv[7], bi22 = box_inv[8];

    const int dx0 = (nx >= 3) ? -1 : 0, dx1 = (nx >= 3) ? 1 : 0;
    const int dy0 = (ny >= 3) ? -1 : 0, dy1 = (ny >= 3) ? 1 : 0;
    const int dz0 = (nz >= 3) ? -1 : 0, dz1 = (nz >= 3) ? 1 : 0;

    int pos = row_ptr[i];
    for (int ox = dx0; ox <= dx1; ++ox) {
        const int ncx = (cx + ox + nx) % nx;
        for (int oy = dy0; oy <= dy1; ++oy) {
            const int ncy = (cy + oy + ny) % ny;
            for (int oz = dz0; oz <= dz1; ++oz) {
                const int ncz = (cz + oz + nz) % nz;
                const int ncid = (ncx * ny + ncy) * nz + ncz;
                const int p0 = cell_off[ncid];
                const int p1 = cell_off[ncid + 1];
                for (int p = p0; p < p1; ++p) {
                    const int j = cell_atoms[p];
                    if (j == i) continue;
                    const float rx = __ldg(&coords[j * 3 + 0]) - xi;
                    const float ry = __ldg(&coords[j * 3 + 1]) - yi;
                    const float rz = __ldg(&coords[j * 3 + 2]) - zi;
                    const float s0 = -rintf(rx * bi00 + ry * bi10 + rz * bi20);
                    const float s1 = -rintf(rx * bi01 + ry * bi11 + rz * bi21);
                    const float s2 = -rintf(rx * bi02 + ry * bi12 + rz * bi22);
                    const float shx = s0 * b00 + s1 * b10 + s2 * b20;
                    const float shy = s0 * b01 + s1 * b11 + s2 * b21;
                    const float shz = s0 * b02 + s1 * b12 + s2 * b22;
                    const float dx = rx + shx;
                    const float dy = ry + shy;
                    const float dz = rz + shz;
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 > 1.0e-10f && d2 < r_skin2) {
                        nbr_j[pos] = j;
                        nbr_sh[pos * 3 + 0] = shx;
                        nbr_sh[pos * 3 + 1] = shy;
                        nbr_sh[pos * 3 + 2] = shz;
                        ++pos;
                    }
                }
            }
        }
    }
}

// Re-export fused BAOAB/NVE MD integrator kernels so CUDAv10Engine is 100% self-contained!
__global__ void k4_v10_md_baoab_pre(
    float* __restrict__ coords,
    float* __restrict__ vel,
    const float* __restrict__ forces,
    const float* __restrict__ inv_mass,
    const float* __restrict__ noise_scale,
    const float* __restrict__ noise_slab,
    const int32_t* __restrict__ step_buf,
    const float half_dt,
    const float c1,
    const int32_t is_nvt,
    const int32_t slab_len,
    const int32_t N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * 3;
    if (idx >= total) return;
    const int atom = idx / 3;
    const float im = inv_mass[atom];
    float v = vel[idx] + half_dt * (forces[idx] * im);
    float r = coords[idx] + half_dt * v;
    if (is_nvt) {
        const int slot = step_buf[0] % slab_len;
        const float xi = noise_slab[slot * total + idx];
        v = c1 * v + noise_scale[atom] * xi;
    }
    r += half_dt * v;
    vel[idx] = v;
    coords[idx] = r;
}

__global__ void k5_v10_md_baoab_post(
    float* __restrict__ vel,
    const float* __restrict__ forces,
    const float* __restrict__ inv_mass,
    int32_t* __restrict__ step_buf,
    const float half_dt,
    const int32_t N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * 3;
    if (idx < total) {
        const int atom = idx / 3;
        vel[idx] += half_dt * (forces[idx] * inv_mass[atom]);
    }
    if (idx == 0) step_buf[0] += 1;
}


extern "C" {

int launch_dpa4c_v13_cuda(
    const void* coords, const void* atype, const void* row_ptr, const void* nbr_j, const void* nbr_sh,
    const void* spline_tbl, const void* gamma_tbl, const void* beta_tbl, const void* type_emb,
    const void* A1_ptr, const void* A2_ptr, const void* wp2_ptr, const void* mean_ptr, const void* inv_std_ptr,
    const void* fit_w0, const void* fit_b0, const void* fit_w1, const void* fit_b1,
    const void* fit_w2, const void* fit_b2, const void* fit_w3, float fit_b3,
    const void* fit_w2_T, const void* fit_w1_T, const void* fit_w0_T, const void* bias_f64,
    void* adj44_out, void* y_out, void* F_out,
    int32_t N, int32_t T_act, int32_t M_BINS, int32_t apb, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (apb == 8) {
        dim3 g1((N + 7) / 8, 1, 1);
        k1_dpa4c_v13_multi_atom<8><<<g1, 96, 0, stream>>>(
            static_cast<const float*>(coords), static_cast<const int32_t*>(atype),
            static_cast<const int32_t*>(row_ptr), static_cast<const int32_t*>(nbr_j), static_cast<const float*>(nbr_sh),
            static_cast<const float*>(spline_tbl), static_cast<const float*>(gamma_tbl), static_cast<const float*>(beta_tbl),
            static_cast<const float*>(type_emb), static_cast<const float*>(A1_ptr), static_cast<const float*>(A2_ptr),
            static_cast<const float*>(wp2_ptr), static_cast<const float*>(mean_ptr), static_cast<const float*>(inv_std_ptr),
            static_cast<const float*>(fit_w0), static_cast<const float*>(fit_b0), static_cast<const float*>(fit_w1),
            static_cast<const float*>(fit_b1), static_cast<const float*>(fit_w2), static_cast<const float*>(fit_b2),
            static_cast<const float*>(fit_w3), fit_b3, static_cast<const float*>(fit_w2_T),
            static_cast<const float*>(fit_w1_T), static_cast<const float*>(fit_w0_T), static_cast<const double*>(bias_f64),
            static_cast<float*>(adj44_out), static_cast<double*>(y_out), N, T_act, M_BINS
        );
    } else if (apb == 4) {
        dim3 g1((N + 3) / 4, 1, 1);
        k1_dpa4c_v13_multi_atom<4><<<g1, 96, 0, stream>>>(
            static_cast<const float*>(coords), static_cast<const int32_t*>(atype),
            static_cast<const int32_t*>(row_ptr), static_cast<const int32_t*>(nbr_j), static_cast<const float*>(nbr_sh),
            static_cast<const float*>(spline_tbl), static_cast<const float*>(gamma_tbl), static_cast<const float*>(beta_tbl),
            static_cast<const float*>(type_emb), static_cast<const float*>(A1_ptr), static_cast<const float*>(A2_ptr),
            static_cast<const float*>(wp2_ptr), static_cast<const float*>(mean_ptr), static_cast<const float*>(inv_std_ptr),
            static_cast<const float*>(fit_w0), static_cast<const float*>(fit_b0), static_cast<const float*>(fit_w1),
            static_cast<const float*>(fit_b1), static_cast<const float*>(fit_w2), static_cast<const float*>(fit_b2),
            static_cast<const float*>(fit_w3), fit_b3, static_cast<const float*>(fit_w2_T),
            static_cast<const float*>(fit_w1_T), static_cast<const float*>(fit_w0_T), static_cast<const double*>(bias_f64),
            static_cast<float*>(adj44_out), static_cast<double*>(y_out), N, T_act, M_BINS
        );
    } else if (apb == 2) {
        dim3 g1((N + 1) / 2, 1, 1);
        k1_dpa4c_v13_multi_atom<2><<<g1, 96, 0, stream>>>(
            static_cast<const float*>(coords), static_cast<const int32_t*>(atype),
            static_cast<const int32_t*>(row_ptr), static_cast<const int32_t*>(nbr_j), static_cast<const float*>(nbr_sh),
            static_cast<const float*>(spline_tbl), static_cast<const float*>(gamma_tbl), static_cast<const float*>(beta_tbl),
            static_cast<const float*>(type_emb), static_cast<const float*>(A1_ptr), static_cast<const float*>(A2_ptr),
            static_cast<const float*>(wp2_ptr), static_cast<const float*>(mean_ptr), static_cast<const float*>(inv_std_ptr),
            static_cast<const float*>(fit_w0), static_cast<const float*>(fit_b0), static_cast<const float*>(fit_w1),
            static_cast<const float*>(fit_b1), static_cast<const float*>(fit_w2), static_cast<const float*>(fit_b2),
            static_cast<const float*>(fit_w3), fit_b3, static_cast<const float*>(fit_w2_T),
            static_cast<const float*>(fit_w1_T), static_cast<const float*>(fit_w0_T), static_cast<const double*>(bias_f64),
            static_cast<float*>(adj44_out), static_cast<double*>(y_out), N, T_act, M_BINS
        );
    } else {
        dim3 g1(N, 1, 1);
        k1_dpa4c_v13_multi_atom<1><<<g1, 96, 0, stream>>>(
            static_cast<const float*>(coords), static_cast<const int32_t*>(atype),
            static_cast<const int32_t*>(row_ptr), static_cast<const int32_t*>(nbr_j), static_cast<const float*>(nbr_sh),
            static_cast<const float*>(spline_tbl), static_cast<const float*>(gamma_tbl), static_cast<const float*>(beta_tbl),
            static_cast<const float*>(type_emb), static_cast<const float*>(A1_ptr), static_cast<const float*>(A2_ptr),
            static_cast<const float*>(wp2_ptr), static_cast<const float*>(mean_ptr), static_cast<const float*>(inv_std_ptr),
            static_cast<const float*>(fit_w0), static_cast<const float*>(fit_b0), static_cast<const float*>(fit_w1),
            static_cast<const float*>(fit_b1), static_cast<const float*>(fit_w2), static_cast<const float*>(fit_b2),
            static_cast<const float*>(fit_w3), fit_b3, static_cast<const float*>(fit_w2_T),
            static_cast<const float*>(fit_w1_T), static_cast<const float*>(fit_w0_T), static_cast<const double*>(bias_f64),
            static_cast<float*>(adj44_out), static_cast<double*>(y_out), N, T_act, M_BINS
        );
    }

    k2_dpa4c_v13_bwd_forces_vec128<<<static_cast<unsigned int>(N), 64, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const int32_t*>(atype),
        static_cast<const int32_t*>(row_ptr), static_cast<const int32_t*>(nbr_j), static_cast<const float*>(nbr_sh),
        static_cast<const float*>(spline_tbl), static_cast<const float*>(gamma_tbl), static_cast<const float*>(beta_tbl),
        static_cast<const float*>(adj44_out), static_cast<float*>(F_out), N, T_act, M_BINS
    );
    return static_cast<int>(cudaGetLastError());
}


int launch_direct_mic_count(
    const void* coords, const void* box, const void* box_inv, void* deg_out,
    int32_t N, float r_skin2, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k6_direct_mic_count<<<static_cast<unsigned int>(N), 128, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const float*>(box),
        static_cast<const float*>(box_inv), static_cast<int32_t*>(deg_out), N, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_direct_mic_fill(
    const void* coords, const void* box, const void* box_inv, const void* row_ptr,
    void* nbr_j, void* nbr_sh, int32_t N, float r_skin2, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k6_direct_mic_fill<<<static_cast<unsigned int>(N), 128, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const float*>(box),
        static_cast<const float*>(box_inv), static_cast<const int32_t*>(row_ptr),
        static_cast<int32_t*>(nbr_j), static_cast<float*>(nbr_sh), N, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_cell_list_bin(
    const void* coords, const void* box_inv, void* atom_cell, void* cell_cnt,
    int32_t N, int32_t nx, int32_t ny, int32_t nz, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blk = (N + 255) / 256;
    k6a_cell_count<<<blk, 256, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const float*>(box_inv),
        static_cast<int32_t*>(atom_cell), static_cast<int32_t*>(cell_cnt), N, nx, ny, nz
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_cell_list_scatter_and_count(
    const void* coords, const void* box, const void* box_inv,
    const void* atom_cell, void* cell_cursor, void* cell_atoms,
    const void* cell_off, void* deg_out,
    int32_t N, int32_t nx, int32_t ny, int32_t nz, float r_skin2, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blk = (N + 255) / 256;
    k6b_cell_scatter<<<blk, 256, 0, stream>>>(
        static_cast<const int32_t*>(atom_cell), static_cast<int32_t*>(cell_cursor),
        static_cast<int32_t*>(cell_atoms), N
    );
    k6c_cell_count_nbrs<<<blk, 256, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const float*>(box), static_cast<const float*>(box_inv),
        static_cast<const int32_t*>(cell_off), static_cast<const int32_t*>(cell_atoms),
        static_cast<int32_t*>(deg_out), N, nx, ny, nz, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_cell_list_fill(
    const void* coords, const void* box, const void* box_inv,
    const void* cell_off, const void* cell_atoms, const void* row_ptr,
    void* nbr_j, void* nbr_sh,
    int32_t N, int32_t nx, int32_t ny, int32_t nz, float r_skin2, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blk = (N + 255) / 256;
    k6d_cell_fill_nbrs<<<blk, 256, 0, stream>>>(
        static_cast<const float*>(coords), static_cast<const float*>(box), static_cast<const float*>(box_inv),
        static_cast<const int32_t*>(cell_off), static_cast<const int32_t*>(cell_atoms),
        static_cast<const int32_t*>(row_ptr), static_cast<int32_t*>(nbr_j), static_cast<float*>(nbr_sh),
        N, nx, ny, nz, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_v10_md_baoab_pre(
    void* coords, void* vel, const void* forces, const void* inv_mass,
    const void* noise_scale, const void* noise_slab, const void* step_buf,
    float half_dt, float c1, int32_t is_nvt, int32_t slab_len, int32_t N, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (N * 3 + 255) / 256;
    k4_v10_md_baoab_pre<<<blocks, 256, 0, stream>>>(
        static_cast<float*>(coords), static_cast<float*>(vel), static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass), static_cast<const float*>(noise_scale),
        static_cast<const float*>(noise_slab), static_cast<const int32_t*>(step_buf),
        half_dt, c1, is_nvt, slab_len, N
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_v10_md_baoab_post(
    void* vel, const void* forces, const void* inv_mass, void* step_buf,
    float half_dt, int32_t N, void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (N * 3 + 255) / 256;
    k5_v10_md_baoab_post<<<blocks, 256, 0, stream>>>(
        static_cast<float*>(vel), static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass), static_cast<int32_t*>(step_buf), half_dt, N
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
