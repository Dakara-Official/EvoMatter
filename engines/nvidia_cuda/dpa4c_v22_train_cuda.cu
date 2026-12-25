// EvoMatter Swarm A v22_train (Iteration 22 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 4-LANE REGISTER-PARALLEL RO+FIT FWD/BWD + 4-LANE REGISTER-RESIDENT RO_BWD_ADJ +
// LOW-SMEM CONTENTION-FREE EDGE_BWD & FORCE_BWD_RAD (PURE IEEE FP32, 0B SPILLS!)
//
// Directly attacks EVERY remaining top bottleneck profiled in `evidence/swarm_a_nvidia_v21_train.json`:
//   1. `k_ro_fit_fwd_v22_4lane<APB>` (96 thr/CTA, 4 lanes/atom in Phase 1 RO-Fwd & Phase 3 RO-Bwd):
//        - Eliminates serial 1-thread `if (tid < APB)` Readout bottleneck (95/96 threads idle in v18!).
//        - Runs all 4x4 contractions, Gram/bispectrum & adjoints in 4-lane `__shfl_sync` registers!
//   2. `k_ro_bwd_adj_v22_4lane` (8 atoms/CTA, 4 lanes/atom `c = lane & 3`, ~5 KiB SMEM vs 26.1 KiB in v15!):
//        - 4x higher Blackwell SM occupancy (32 CTAs A08, 52 CTAs B=8, 208 CTAs B=32) & 0B spills!
//        - Replaces both slow 1-thread `k_ro_bwd_adj_v15` (10.8 us) AND serial 95-idle-thread
//          `k_ro_fit_double_bwd_v19` (29.3 us on A08!), letting `k_fit_wgrad_split` overlap `k_ro_fwd_adj`!
//   3. `k_edge_bwd_v22_lowsmem_pf` (drops 4 KiB `s_cz4` -> reloads L2-hot cos, keeps CTA-local `s_dg/s_db`
//        -> ONLY 17.75 KiB SMEM, 5 CTAs/SM, zero L2 global atomic storm on B=32!).
//   4. `k_force_bwd_rad_v22_lowsmem` (drops 4 KiB `s_cz4` -> 23.75 KiB SMEM -> 4 CTAs/SM vs 3!).
//
// 100% Pure IEEE FP32 (`allow_tf32=False`), 0B local stack spills, 0 memsets, 0 cuBLAS, 0 Triton, 0 JIT!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FIT_D0     = 70;
constexpr int FIT_H      = 96;
constexpr int MAX_P_SMEM = 32;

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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return v;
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

__device__ __forceinline__ void sym4_col_from_tri(
    const float* __restrict__ tri, int stride, int c,
    float diag_sc, float off_sc, float col[4]
) {
    constexpr int TRI_IDX[4][4] = {
        {0, 1, 2, 3},
        {1, 4, 5, 6},
        {2, 5, 7, 8},
        {3, 6, 8, 9}
    };
    const float h_off = 0.5f * off_sc;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = (c == 0) ? TRI_IDX[k][0]
                      : (c == 1) ? TRI_IDX[k][1]
                      : (c == 2) ? TRI_IDX[k][2]
                                 : TRI_IDX[k][3];
        col[k] = tri[idx * stride] * ((k == c) ? diag_sc : h_off);
    }
}

__device__ __forceinline__ void sym4_col_adjoint_to_smem_tri(
    float s_mat[4][4], int c, const float col[4],
    float diag_sc, float off_sc, float* __restrict__ dst_tri, int stride
) {
    constexpr int TI_A[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
    constexpr int TI_B[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) s_mat[k][c] = col[k];
    __syncwarp();
    const float h_off = 0.5f * off_sc;
    for (int idx = c; idx < 10; idx += 4) {
        const int ia = TI_A[idx], ib = TI_B[idx];
        dst_tri[idx * stride] = (ia == ib)
            ? (diag_sc * s_mat[ia][ia])
            : (h_off * (s_mat[ia][ib] + s_mat[ib][ia]));
    }
    __syncwarp();
}

// ============================================================================
// KERNEL 1: 4-Lane Register-Parallel Readout Fwd + FitNet Fwd/Bwd + 4-Lane RO Bwd!
//   Replaces serial 1-thread `k_ro_fit_fwd_v18<APB>` (where 92-95 of 96 threads sat idle!).
//   Warp 0 runs 4 lanes/atom (`a = lane >> 2, c = lane & 3`) across ALL APB atoms simultaneously!
// ============================================================================
struct ROState4L {
    float inv_d0, inv_dp, two_inv_dp;
    float M0[8];
    float M1[3][4];
    float M2[5][4];
    float V[3][4];
    float T2[5][4];
    float u0[3][4];
    float u1[3][4];
    float p[5], q[5];
    float hpp[5], hqq[5];
    float Q0[3][3], Q1[3][3];
};

template <int APB>
__global__ void __launch_bounds__(96, 4) k_ro_fit_fwd_v22_4lane(
    const float* __restrict__ acc_40,
    const float* __restrict__ div0_arr,
    const float* __restrict__ divp_arr,
    const float* __restrict__ inv_div0_arr,
    const float* __restrict__ inv_divp_arr,
    const float* __restrict__ two_inv_divp_arr,
    const int64_t* __restrict__ atype_arr,
    const float* __restrict__ type_emb,
    const float* __restrict__ wa1,
    const float* __restrict__ wa2,
    const float* __restrict__ wp2_ptr,
    const float* __restrict__ mean_ptr,
    const float* __restrict__ inv_std_ptr,
    const float* __restrict__ w0,
    const float* __restrict__ b0,
    const float* __restrict__ w1,
    const float* __restrict__ b1,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    const float* __restrict__ w3,
    const float* __restrict__ b3,
    const float* __restrict__ w0T,
    const float* __restrict__ w1T,
    const float* __restrict__ w2T,
    float* __restrict__ x0_out,
    float* __restrict__ y_out,
    float* __restrict__ gx0_out,
    float* __restrict__ cache_pm,
    float* __restrict__ adj_42_out,
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid  = threadIdx.x;  // 0..95
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    __shared__ ROState4L s_ro[APB];
    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];
    __shared__ float s_red[APB][3];
    __shared__ float s_A1[16];
    __shared__ float s_A2[16];
    __shared__ float s_wp2[8];
    __shared__ float s_mean[FIT_D0];
    __shared__ float s_inv_std[FIT_D0];

    if (tid < 16) {
        const int r = tid >> 2, c = tid & 3;
        s_A1[tid] = __ldg(&wa1[tid]) + (r == c ? 1.0f : 0.0f);
        s_A2[tid] = __ldg(&wa2[tid]) + (r == c ? 1.0f : 0.0f);
    }
    if (tid < 8) s_wp2[tid] = __ldg(&wp2_ptr[tid]);
    if (tid < FIT_D0) {
        s_mean[tid]    = __ldg(&mean_ptr[tid]);
        s_inv_std[tid] = __ldg(&inv_std_ptr[tid]);
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 1: 4-Lane-Per-Atom Readout Forward (ALL 32 lanes of warp 0 lockstep!)
    // ------------------------------------------------------------------------
    if (tid < 32) {
        const int lane = tid;
        const int a    = lane >> 2;
        const int c    = lane & 3;
        const int base_lane = lane & ~3;
        const bool active_a = (a < APB);
        const int n    = base + a;
        const bool vn  = active_a && (n < N);

        float inv_d0 = 0.0f, inv_dp = 0.0f;
        float m1[3] = {0.0f, 0.0f, 0.0f};
        float m2[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m0_0 = 0.0f, m0_1 = 0.0f;

        if (vn) {
            inv_d0 = __ldg(&inv_div0_arr[n]);
            inv_dp = __ldg(&inv_divp_arr[n]);
            const float* a40 = acc_40 + static_cast<size_t>(n) * 40;
            m0_0 = __ldg(&a40[c])     * inv_d0;
            m0_1 = __ldg(&a40[4 + c]) * inv_d0;
            s_ro[a].M0[c]     = m0_0;
            s_ro[a].M0[4 + c] = m0_1;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                m1[r] = __ldg(&a40[8 + r * 4 + c]) * inv_dp;
                s_ro[a].M1[r][c] = m1[r];
            }
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                m2[r] = __ldg(&a40[20 + r * 4 + c]) * inv_dp;
                s_ro[a].M2[r][c] = m2[r];
            }
            if (c == 0) {
                s_ro[a].inv_d0     = inv_d0;
                s_ro[a].inv_dp     = inv_dp;
                s_ro[a].two_inv_dp = __ldg(&two_inv_divp_arr[n]);
            }
        }

        // V = M1 @ A1, T2 = M2 @ A2, p/q via lockstep 4-lane shuffle!
        float V[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float mk = __shfl_sync(0xFFFFFFFFu, m1[r], base_lane + k);
                s = fmaf(mk, s_A1[k * 4 + c], s);
            }
            V[r] = s;
            if (vn) s_ro[a].V[r][c] = s;
        }
        float T2[5], p[5], q[5];
        const float wp0_c = s_wp2[c * 2 + 0];
        const float wp1_c = s_wp2[c * 2 + 1];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float mk = __shfl_sync(0xFFFFFFFFu, m2[r], base_lane + k);
                s = fmaf(mk, s_A2[k * 4 + c], s);
            }
            T2[r] = s;
            if (vn) s_ro[a].T2[r][c] = s;
            float sp = s * wp0_c, sq = s * wp1_c;
            sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 1);
            sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 2);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
            sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
            p[r] = sp;
            q[r] = sq;
            if (vn && c == 0) { s_ro[a].p[r] = sp; s_ro[a].q[r] = sq; }
        }

        float Q0[3][3], Q1[3][3];
        stf_from_packed(p, Q0);
        stf_from_packed(q, Q1);
        float u0[3], u1[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            u0[r] = Q0[r][0] * V[0] + Q0[r][1] * V[1] + Q0[r][2] * V[2];
            u1[r] = Q1[r][0] * V[0] + Q1[r][1] * V[1] + Q1[r][2] * V[2];
            if (vn) { s_ro[a].u0[r][c] = u0[r]; s_ro[a].u1[r][c] = u1[r]; }
        }
        if (vn && c == 0) {
            float hpp[5], hqq[5];
            b222_h(p, p, hpp);
            b222_h(q, q, hqq);
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int k = 0; k < 3; ++k) { s_ro[a].Q0[r][k] = Q0[r][k]; s_ro[a].Q1[r][k] = Q1[r][k]; }
            float b0v = 0.0f, b1v = 0.0f, b2v = 0.0f, b3v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                s_ro[a].hpp[k] = hpp[k];
                s_ro[a].hqq[k] = hqq[k];
                b0v = fmaf(hpp[k], p[k], b0v);
                b1v = fmaf(hpp[k], q[k], b1v);
                b2v = fmaf(hqq[k], p[k], b2v);
                b3v = fmaf(hqq[k], q[k], b3v);
            }
            s_a[a][48] = b0v;
            s_a[a][49] = SQRT3 * b1v;
            s_a[a][50] = SQRT3 * b2v;
            s_a[a][51] = b3v;
            s_a[a][60] = __ldg(&div0_arr[n]);
            s_a[a][61] = __ldg(&divp_arr[n]);
        }
        __syncwarp();

        if (vn) {
            s_a[a][c]     = m0_0;
            s_a[a][4 + c] = m0_1;
            s_a[a][52 + c] = u0[0]*u0[0] + u0[1]*u0[1] + u0[2]*u0[2];
            s_a[a][56 + c] = u1[0]*u1[0] + u1[1]*u1[1] + u1[2]*u1[2];
            const int ti = static_cast<int>(__ldg(&atype_arr[n]));
            const float* te = type_emb + ti * 8;
            s_a[a][62 + c] = __ldg(&te[c]);
            s_a[a][66 + c] = __ldg(&te[4 + c]);

            // 10 upper-triangle Gram/bispectrum invariants in 4-lane parallel!
            constexpr int TI_A[10] = {0, 0, 0, 0, 1, 1, 1, 2, 2, 3};
            constexpr int TI_B[10] = {0, 1, 2, 3, 1, 2, 3, 2, 3, 3};
            for (int ti_idx = c; ti_idx < 10; ti_idx += 4) {
                const int ia = TI_A[ti_idx], ib = TI_B[ti_idx];
                const float sc_g = (ia == ib) ? 1.0f : SQRT2;
                const float sc_b = (ia == ib) ? C112 : C112_S2;
                float g1 = 0.0f, g2 = 0.0f, b0v = 0.0f, b1v = 0.0f;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    const float va = s_ro[a].V[r][ia];
                    g1  = fmaf(va, s_ro[a].V[r][ib],  g1);
                    b0v = fmaf(va, s_ro[a].u0[r][ib], b0v);
                    b1v = fmaf(va, s_ro[a].u1[r][ib], b1v);
                }
                #pragma unroll
                for (int r = 0; r < 5; ++r) g2 = fmaf(s_ro[a].T2[r][ia], s_ro[a].T2[r][ib], g2);
                s_a[a][8 + ti_idx]          = g1 * sc_g;
                s_a[a][18 + ti_idx]         = g2 * sc_g;
                s_a[a][28 + 2 * ti_idx + 0] = b0v * sc_b;
                s_a[a][28 + 2 * ti_idx + 1] = b1v * sc_b;
            }
        }
        __syncwarp();

        if (active_a) {
            if (vn) {
                float* xo = x0_out + static_cast<size_t>(n) * FIT_D0;
                for (int k = c; k < FIT_D0; k += 4) {
                    const float xk = (s_a[a][k] - s_mean[k]) * s_inv_std[k];
                    s_a[a][k] = xk;
                    xo[k] = xk;
                }
            } else {
                for (int k = c; k < FIT_D0; k += 4) s_a[a][k] = 0.0f;
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 2: 96-Wide FitNet Fwd + Analytic Bwd directly from s_a[a][0..69]!
    // ------------------------------------------------------------------------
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
    const int warp = tid >> 5, lane_all = tid & 31;
    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        s2[a] = 1.0f / (1.0f + expf(-z2[a]));
        h2[a] = fmaf(z2[a], s2[a], h1[a]);
        float p = warp_sum(h2[a] * w3_v);
        if (lane_all == 0) s_red[a][warp] = p;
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
        const float istd = s_inv_std[tid];
        #pragma unroll
        for (int a = 0; a < APB; ++a) {
            const int n = base + a;
            if (n < N) gx0_out[static_cast<size_t>(n) * FIT_D0 + tid] = gx0_v[a];
            s_a[a][tid] = gx0_v[a] * istd;  // pre-multiplied g_D[tid]!
        }
    }

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            const size_t off = static_cast<size_t>(n) * FIT_H + tid;
            cache_pm[0 * plane + off]  = z0[a];
            cache_pm[1 * plane + off]  = h0[a];
            cache_pm[2 * plane + off]  = z1[a];
            cache_pm[3 * plane + off]  = h1[a];
            cache_pm[4 * plane + off]  = z2[a];
            cache_pm[5 * plane + off]  = h2[a];
            cache_pm[6 * plane + off]  = gz0[a];
            cache_pm[7 * plane + off]  = gz1[a];
            cache_pm[8 * plane + off]  = gz2[a];
            cache_pm[9 * plane + off]  = gh0[a];
            cache_pm[10 * plane + off] = gh1[a];
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // PHASE 3: 4-Lane-Per-Atom Readout Backward (ALL 32 lanes of warp 0 lockstep!)
    // ------------------------------------------------------------------------
    if (tid < 32) {
        const int lane = tid;
        const int a    = lane >> 2;
        const int c    = lane & 3;
        const int base_lane = lane & ~3;
        const int n    = base + a;
        const bool vn  = (a < APB) && (n < N);

        float V[3] = {0,0,0}, u0[3] = {0,0,0}, u1[3] = {0,0,0}, T2[5] = {0,0,0,0,0};
        float sb0[4] = {0,0,0,0}, sb1[4] = {0,0,0,0}, sg1[4] = {0,0,0,0}, sg2[4] = {0,0,0,0};
        float gd52c = 0.0f, gd56c = 0.0f;

        if (vn) {
            const ROState4L& st = s_ro[a];
            #pragma unroll
            for (int r = 0; r < 3; ++r) { V[r] = st.V[r][c]; u0[r] = st.u0[r][c]; u1[r] = st.u1[r][c]; }
            #pragma unroll
            for (int r = 0; r < 5; ++r) T2[r] = st.T2[r][c];
            sym4_col_from_tri(&s_a[a][28], 2, c, C112, C112_S2, sb0);
            sym4_col_from_tri(&s_a[a][29], 2, c, C112, C112_S2, sb1);
            sym4_col_from_tri(&s_a[a][8],  1, c, 1.0f, SQRT2,   sg1);
            sym4_col_from_tri(&s_a[a][18], 1, c, 1.0f, SQRT2,   sg2);
            gd52c = s_a[a][52 + c];
            gd56c = s_a[a][56 + c];
        }

        float gu0[3], gu1[3], gV[3];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, s1v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float vk  = __shfl_sync(0xFFFFFFFFu, V[r],  base_lane + k);
                const float u0k = __shfl_sync(0xFFFFFFFFu, u0[r], base_lane + k);
                const float u1k = __shfl_sync(0xFFFFFFFFu, u1[r], base_lane + k);
                gv  = fmaf(u0k, sb0[k], fmaf(u1k, sb1[k], gv));
                du0 = fmaf(vk,  sb0[k], du0);
                du1 = fmaf(vk,  sb1[k], du1);
                s1v = fmaf(vk,  sg1[k], s1v);
            }
            gu0[r] = fmaf(2.0f * u0[r], gd52c, du0);
            gu1[r] = fmaf(2.0f * u1[r], gd56c, du1);
            gV[r]  = fmaf(2.0f, s1v, gv);
        }

        float g_Q0[3][3], g_Q1[3][3];
        #pragma unroll
        for (int ai = 0; ai < 3; ++ai) {
            #pragma unroll
            for (int bi = 0; bi < 3; ++bi) {
                float q0 = gu0[ai] * V[bi];
                float q1 = gu1[ai] * V[bi];
                q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
                q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
                q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
                q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
                g_Q0[ai][bi] = q0;
                g_Q1[ai][bi] = q1;
            }
        }

        float g_p[5], g_q[5];
        stf_adjoint(g_Q0, g_p);
        stf_adjoint(g_Q1, g_q);

        if (vn) {
            const ROState4L& st = s_ro[a];
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                gV[r] += (st.Q0[r][0]*gu0[0] + st.Q0[r][1]*gu0[1] + st.Q0[r][2]*gu0[2])
                       + (st.Q1[r][0]*gu1[0] + st.Q1[r][1]*gu1[1] + st.Q1[r][2]*gu1[2]);
            float hpq[5];
            b222_h(st.p, st.q, hpq);
            const float gb0 = s_a[a][48], gb1 = s_a[a][49], gb2 = s_a[a][50], gb3 = s_a[a][51];
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                g_p[k] += (3.0f * gb0) * st.hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * st.hqq[k];
                g_q[k] += (SQRT3 * gb1) * st.hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * st.hqq[k];
            }
        }

        float gT2[5];
        const float wp0_c = s_wp2[c * 2 + 0], wp1_c = s_wp2[c * 2 + 1];
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float s2v = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float t2k = __shfl_sync(0xFFFFFFFFu, T2[r], base_lane + k);
                s2v = fmaf(t2k, sg2[k], s2v);
            }
            gT2[r] = fmaf(2.0f, s2v, fmaf(g_p[r], wp0_c, g_q[r] * wp1_c));
        }

        // gM1[r][c] = sum_k gV[r][k] * A1[c][k], gM2[r][c] = sum_k gT2[r][k] * A2[c][k]
        float gm1[3], gm2[5];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float gvk = __shfl_sync(0xFFFFFFFFu, gV[r], base_lane + k);
                s = fmaf(gvk, s_A1[c * 4 + k], s);
            }
            gm1[r] = s;
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float s = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float gtk = __shfl_sync(0xFFFFFFFFu, gT2[r], base_lane + k);
                s = fmaf(gtk, s_A2[c * 4 + k], s);
            }
            gm2[r] = s;
        }

        float dot_m0 = 0.0f, dot_mang = 0.0f;
        if (vn) {
            const ROState4L& st = s_ro[a];
            float* out = adj_42_out + static_cast<size_t>(n) * 42;
            const float gd_c0 = s_a[a][c], gd_c1 = s_a[a][4 + c];
            dot_m0 = fmaf(gd_c0, st.M0[c], gd_c1 * st.M0[4 + c]);
            out[2 + c]     = gd_c0 * st.inv_d0;
            out[2 + 4 + c] = gd_c1 * st.inv_d0;
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                dot_mang = fmaf(gm1[r], st.M1[r][c], dot_mang);
                out[10 + r * 4 + c] = gm1[r] * st.inv_dp;
            }
            #pragma unroll
            for (int r = 0; r < 5; ++r) {
                dot_mang = fmaf(gm2[r], st.M2[r][c], dot_mang);
                out[10 + (r + 3) * 4 + c] = gm2[r] * st.inv_dp;
            }
        }
        dot_m0   += __shfl_xor_sync(0xFFFFFFFFu, dot_m0, 1);
        dot_m0   += __shfl_xor_sync(0xFFFFFFFFu, dot_m0, 2);
        dot_mang += __shfl_xor_sync(0xFFFFFFFFu, dot_mang, 1);
        dot_mang += __shfl_xor_sync(0xFFFFFFFFu, dot_mang, 2);
        if (vn && c == 0) {
            const ROState4L& st = s_ro[a];
            float* out = adj_42_out + static_cast<size_t>(n) * 42;
            const float g_div0 = s_a[a][60] - dot_m0 * st.inv_d0;
            const float g_divp = s_a[a][61] - dot_mang * st.inv_dp;
            out[0] = g_div0 * st.inv_d0;
            out[1] = g_divp * st.two_inv_dp;
        }
    }
}

// ============================================================================
// KERNEL 2: 4-Lane Register-Resident Readout Bwd-Adjoint (`k_ro_bwd_adj_v22_4lane`)
//   8 atoms/CTA (32 thr/CTA, 4 lanes/atom `c = lane & 3`), ~4.9 KiB SMEM (vs 26.1 KiB in v15!),
//   4x higher Blackwell SM occupancy, 0B spills!
// ============================================================================
__global__ void __launch_bounds__(32, 8) k_ro_bwd_adj_v22_4lane(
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
    float* __restrict__ small_grads_out,
    int N
) {
    __shared__ float s_gD[8][64];
    __shared__ float s_bgD[8][64];
    __shared__ float s_mat[8][4][4];
    __shared__ float s_A1[16];
    __shared__ float s_A2[16];
    __shared__ float s_wp2[8];
    __shared__ float s_inv_std[64];

    const int lane = threadIdx.x;       // 0..31
    const int a    = lane >> 2;         // 0..7
    const int c    = lane & 3;          // 0..3
    const int base_lane = lane & ~3;
    const int n    = blockIdx.x * 8 + a;
    const bool vn  = (n < N);

    if (lane < 16) {
        const int r = lane >> 2, col = lane & 3;
        s_A1[lane] = __ldg(&wa1[lane]) + (r == col ? 1.0f : 0.0f);
        s_A2[lane] = __ldg(&wa2[lane]) + (r == col ? 1.0f : 0.0f);
    }
    if (lane < 8) s_wp2[lane] = __ldg(&wp2_ptr[lane]);
    for (int i = lane; i < 62; i += 32) s_inv_std[i] = __ldg(&inv_std_ptr[i]);
    __syncwarp();

    float dA1_col[4] = {0, 0, 0, 0};
    float dA2_col[4] = {0, 0, 0, 0};
    float dwp2_0 = 0.0f, dwp2_1 = 0.0f;

    float inv_d0 = 0.0f, inv_dp = 0.0f, two_inv_dp = 0.0f;
    float m0_0 = 0.0f, m0_1 = 0.0f;
    float m1[3] = {0,0,0}, m2[5] = {0,0,0,0,0};

    if (vn) {
        inv_d0     = __ldg(&inv_div0_arr[n]);
        inv_dp     = __ldg(&inv_divp_arr[n]);
        two_inv_dp = __ldg(&two_inv_divp_arr[n]);
        const float* a40 = acc_40 + static_cast<size_t>(n) * 40;
        m0_0 = __ldg(&a40[c])     * inv_d0;
        m0_1 = __ldg(&a40[4 + c]) * inv_d0;
        #pragma unroll
        for (int r = 0; r < 3; ++r) m1[r] = __ldg(&a40[8  + r * 4 + c]) * inv_dp;
        #pragma unroll
        for (int r = 0; r < 5; ++r) m2[r] = __ldg(&a40[20 + r * 4 + c]) * inv_dp;

        const float* gx = g_x0_arr + static_cast<size_t>(n) * FIT_D0;
        for (int k = c; k < 62; k += 4) {
            s_gD[a][k]  = __ldg(&gx[k]) * s_inv_std[k];
            s_bgD[a][k] = 0.0f;
        }
    } else {
        for (int k = c; k < 62; k += 4) { s_gD[a][k] = 0.0f; s_bgD[a][k] = 0.0f; }
    }
    __syncwarp();

    // Forward pass through ROState (4-lane register-resident!)
    float V[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float mk = __shfl_sync(0xFFFFFFFFu, m1[r], base_lane + k);
            s = fmaf(mk, s_A1[k * 4 + c], s);
        }
        V[r] = s;
    }

    float T2[5], p[5], q[5];
    const float wp0_c = s_wp2[c * 2 + 0], wp1_c = s_wp2[c * 2 + 1];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float mk = __shfl_sync(0xFFFFFFFFu, m2[r], base_lane + k);
            s = fmaf(mk, s_A2[k * 4 + c], s);
        }
        T2[r] = s;
        float sp = s * wp0_c, sq = s * wp1_c;
        sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 1);
        sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        p[r] = sp; q[r] = sq;
    }

    float Q0[3][3], Q1[3][3], hpp[5], hqq[5], hpq[5];
    stf_from_packed(p, Q0);
    stf_from_packed(q, Q1);
    b222_h(p, p, hpp);
    b222_h(q, q, hqq);
    b222_h(p, q, hpq);

    float u0[3], u1[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        u0[r] = Q0[r][0] * V[0] + Q0[r][1] * V[1] + Q0[r][2] * V[2];
        u1[r] = Q1[r][0] * V[0] + Q1[r][1] * V[1] + Q1[r][2] * V[2];
    }

    float sb0[4], sb1[4], sg1[4], sg2[4];
    sym4_col_from_tri(&s_gD[a][28], 2, c, C112, C112_S2, sb0);
    sym4_col_from_tri(&s_gD[a][29], 2, c, C112, C112_S2, sb1);
    sym4_col_from_tri(&s_gD[a][8],  1, c, 1.0f, SQRT2,   sg1);
    sym4_col_from_tri(&s_gD[a][18], 1, c, 1.0f, SQRT2,   sg2);

    float gu0[3], gu1[3], gV[3];
    const float gd52c = s_gD[a][52 + c], gd56c = s_gD[a][56 + c];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, s1v = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float vk  = __shfl_sync(0xFFFFFFFFu, V[r],  base_lane + k);
            const float u0k = __shfl_sync(0xFFFFFFFFu, u0[r], base_lane + k);
            const float u1k = __shfl_sync(0xFFFFFFFFu, u1[r], base_lane + k);
            gv  = fmaf(u0k, sb0[k], fmaf(u1k, sb1[k], gv));
            du0 = fmaf(vk,  sb0[k], du0);
            du1 = fmaf(vk,  sb1[k], du1);
            s1v = fmaf(vk,  sg1[k], s1v);
        }
        gu0[r] = fmaf(2.0f * u0[r], gd52c, du0);
        gu1[r] = fmaf(2.0f * u1[r], gd56c, du1);
        gV[r]  = fmaf(2.0f, s1v, gv);
    }

    float g_Q0[3][3], g_Q1[3][3];
    #pragma unroll
    for (int ai = 0; ai < 3; ++ai) {
        #pragma unroll
        for (int bi = 0; bi < 3; ++bi) {
            float q0 = gu0[ai] * V[bi], q1 = gu1[ai] * V[bi];
            q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
            q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
            q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
            q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
            g_Q0[ai][bi] = q0;
            g_Q1[ai][bi] = q1;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        gV[r] += (Q0[r][0]*gu0[0] + Q0[r][1]*gu0[1] + Q0[r][2]*gu0[2])
               + (Q1[r][0]*gu1[0] + Q1[r][1]*gu1[1] + Q1[r][2]*gu1[2]);
    }

    float g_p[5], g_q[5];
    stf_adjoint(g_Q0, g_p);
    stf_adjoint(g_Q1, g_q);
    const float gb0 = s_gD[a][48], gb1 = s_gD[a][49], gb2 = s_gD[a][50], gb3 = s_gD[a][51];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        g_p[k] += (3.0f * gb0) * hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * hqq[k];
        g_q[k] += (SQRT3 * gb1) * hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * hqq[k];
    }

    // ---- EXACT REVERSE MODE OF READOUT_BWD (4-LANE REGISTER-RESIDENT!) ----
    float bar_g_div0 = 0.0f, bar_g_divp = 0.0f, c_d0 = 0.0f, c_dp = 0.0f;
    const float* ba = vn ? (bar_adj_42_arr + static_cast<size_t>(n) * 42) : nullptr;
    float* bacc = vn ? (bar_acc_40_out + static_cast<size_t>(n) * 40) : nullptr;

    if (vn) {
        bar_g_div0 = __ldg(&ba[0]) * inv_d0;
        bar_g_divp = __ldg(&ba[1]) * two_inv_dp;
        c_d0 = bar_g_div0 * inv_d0;
        c_dp = bar_g_divp * inv_dp;
        if (c == 0) { s_bgD[a][60] = bar_g_div0; s_bgD[a][61] = bar_g_divp; }
        s_bgD[a][c]     = __ldg(&ba[2 + c])     * inv_d0 - c_d0 * m0_0;
        s_bgD[a][4 + c] = __ldg(&ba[2 + 4 + c]) * inv_d0 - c_d0 * m0_1;
        bacc[c]     = (-c_d0 * s_gD[a][c])     * inv_d0;
        bacc[4 + c] = (-c_d0 * s_gD[a][4 + c]) * inv_d0;
    }

    // Rev of g_M1 = g_V @ A1^T
    float bar_gV[3], bar_M1[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float gm1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float gvk = __shfl_sync(0xFFFFFFFFu, gV[r], base_lane + k);
            gm1 = fmaf(gvk, s_A1[c * 4 + k], gm1);
        }
        const float bgm1 = vn ? (__ldg(&ba[10 + r * 4 + c]) * inv_dp - c_dp * m1[r]) : 0.0f;
        bar_M1[r] = -c_dp * gm1;
        float bgv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float bk = __shfl_sync(0xFFFFFFFFu, bgm1, base_lane + k);
            bgv = fmaf(bk, s_A1[k * 4 + c], bgv);
            if (vn) dA1_col[k] = fmaf(bk, gV[r], dA1_col[k]);
        }
        bar_gV[r] = bgv;
    }

    // Rev of g_M2 = g_T2 @ A2^T AND g_T2 -> bar_T2, bar_S_g2, bar_g_p, bar_g_q
    float bsg2_col[4] = {0, 0, 0, 0};
    float bar_g_p[5], bar_g_q[5], bar_M2[5], bar_T2[5];
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float s2v = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float t2k = __shfl_sync(0xFFFFFFFFu, T2[r], base_lane + k);
            s2v = fmaf(t2k, sg2[k], s2v);
        }
        const float gt2 = fmaf(2.0f, s2v, fmaf(g_p[r], wp0_c, g_q[r] * wp1_c));
        float gm2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float gtk = __shfl_sync(0xFFFFFFFFu, gt2, base_lane + k);
            gm2 = fmaf(gtk, s_A2[c * 4 + k], gm2);
        }
        const float bgm2 = vn ? (__ldg(&ba[10 + (r + 3) * 4 + c]) * inv_dp - c_dp * m2[r]) : 0.0f;
        bar_M2[r] = -c_dp * gm2;
        float bgt2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float bk = __shfl_sync(0xFFFFFFFFu, bgm2, base_lane + k);
            bgt2 = fmaf(bk, s_A2[k * 4 + c], bgt2);
            if (vn) dA2_col[k] = fmaf(bk, gt2, dA2_col[k]);
        }
        float bt2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float btk = __shfl_sync(0xFFFFFFFFu, bgt2, base_lane + k);
            const float t2k = __shfl_sync(0xFFFFFFFFu, T2[r], base_lane + k);
            bt2 = fmaf(btk, sg2[k], bt2);
            bsg2_col[k] = fmaf(t2k, 2.0f * bgt2, bsg2_col[k]);
        }
        bar_T2[r] = 2.0f * bt2;
        float bp = bgt2 * wp0_c, bq = bgt2 * wp1_c;
        bp += __shfl_xor_sync(0xFFFFFFFFu, bp, 1);
        bp += __shfl_xor_sync(0xFFFFFFFFu, bp, 2);
        bq += __shfl_xor_sync(0xFFFFFFFFu, bq, 1);
        bq += __shfl_xor_sync(0xFFFFFFFFu, bq, 2);
        bar_g_p[r] = bp;
        bar_g_q[r] = bq;
        if (vn) {
            dwp2_0 = fmaf(bgt2, g_p[r], dwp2_0);
            dwp2_1 = fmaf(bgt2, g_q[r], dwp2_1);
        }
    }
    sym4_col_adjoint_to_smem_tri(s_mat[a], c, bsg2_col, 1.0f, SQRT2, &s_bgD[a][18], 1);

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
    if (vn && c == 0) {
        s_bgD[a][48] = 3.0f * b48;
        s_bgD[a][49] = SQRT3 * b49;
        s_bgD[a][50] = SQRT3 * b50;
        s_bgD[a][51] = 3.0f * b51;
    }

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

    // Rev of g_V, g_Q0, g_Q1, g_u0, g_u1 (4-lane register-resident!)
    float bar_u0[3], bar_u1[3], bar_V[3], bar_gu0[3], bar_gu1[3];
    float bsb0_col[4] = {0,0,0,0}, bsb1_col[4] = {0,0,0,0}, bsg1_col[4] = {0,0,0,0};
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float bu0 = 0.0f, bu1 = 0.0f, bv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float bgvk = __shfl_sync(0xFFFFFFFFu, bar_gV[r], base_lane + k);
            const float u0k  = __shfl_sync(0xFFFFFFFFu, u0[r],     base_lane + k);
            const float u1k  = __shfl_sync(0xFFFFFFFFu, u1[r],     base_lane + k);
            const float vk   = __shfl_sync(0xFFFFFFFFu, V[r],      base_lane + k);
            bu0 = fmaf(bgvk, sb0[k], bu0);
            bu1 = fmaf(bgvk, sb1[k], bu1);
            bv  = fmaf(bgvk, sg1[k], bv);
            bsb0_col[k] = fmaf(u0k, bar_gV[r], bsb0_col[k]);
            bsb1_col[k] = fmaf(u1k, bar_gV[r], bsb1_col[k]);
            bsg1_col[k] = fmaf(vk,  2.0f * bar_gV[r], bsg1_col[k]);
        }
        bar_u0[r] = bu0;
        bar_u1[r] = bu1;
        bar_V[r]  = 2.0f * bv;
        bar_gu0[r] = Q0[0][r]*bar_gV[0] + Q0[1][r]*bar_gV[1] + Q0[2][r]*bar_gV[2]
                   + bar_g_Q0[r][0]*V[0] + bar_g_Q0[r][1]*V[1] + bar_g_Q0[r][2]*V[2];
        bar_gu1[r] = Q1[0][r]*bar_gV[0] + Q1[1][r]*bar_gV[1] + Q1[2][r]*bar_gV[2]
                   + bar_g_Q1[r][0]*V[0] + bar_g_Q1[r][1]*V[1] + bar_g_Q1[r][2]*V[2];
    }

    float bar_Q0[3][3], bar_Q1[3][3];
    #pragma unroll
    for (int ai = 0; ai < 3; ++ai) {
        #pragma unroll
        for (int bi = 0; bi < 3; ++bi) {
            float bq0 = bar_gV[ai] * gu0[bi], bq1 = bar_gV[ai] * gu1[bi];
            bq0 += __shfl_xor_sync(0xFFFFFFFFu, bq0, 1);
            bq0 += __shfl_xor_sync(0xFFFFFFFFu, bq0, 2);
            bq1 += __shfl_xor_sync(0xFFFFFFFFu, bq1, 1);
            bq1 += __shfl_xor_sync(0xFFFFFFFFu, bq1, 2);
            bar_Q0[ai][bi] = bq0;
            bar_Q1[ai][bi] = bq1;
        }
    }

    float dq0 = 0.0f, dq1 = 0.0f;
    const float gd52_2 = 2.0f * gd52c, gd56_2 = 2.0f * gd56c;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        bar_V[r] += (bar_g_Q0[0][r]*gu0[0] + bar_g_Q0[1][r]*gu0[1] + bar_g_Q0[2][r]*gu0[2])
                  + (bar_g_Q1[0][r]*gu1[0] + bar_g_Q1[1][r]*gu1[1] + bar_g_Q1[2][r]*gu1[2]);
        dq0 = fmaf(bar_gu0[r], u0[r], dq0);
        dq1 = fmaf(bar_gu1[r], u1[r], dq1);
        bar_u0[r] = fmaf(gd52_2, bar_gu0[r], bar_u0[r]);
        bar_u1[r] = fmaf(gd56_2, bar_gu1[r], bar_u1[r]);
        float dv = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float bg0k = __shfl_sync(0xFFFFFFFFu, bar_gu0[r], base_lane + k);
            const float bg1k = __shfl_sync(0xFFFFFFFFu, bar_gu1[r], base_lane + k);
            const float vk   = __shfl_sync(0xFFFFFFFFu, V[r],       base_lane + k);
            dv = fmaf(bg0k, sb0[k], fmaf(bg1k, sb1[k], dv));
            bsb0_col[k] = fmaf(vk, bar_gu0[r], bsb0_col[k]);
            bsb1_col[k] = fmaf(vk, bar_gu1[r], bsb1_col[k]);
        }
        bar_V[r] += dv;
    }
    if (vn) { s_bgD[a][52 + c] = 2.0f * dq0; s_bgD[a][56 + c] = 2.0f * dq1; }

    sym4_col_adjoint_to_smem_tri(s_mat[a], c, bsg1_col, 1.0f, SQRT2,   &s_bgD[a][8],  1);
    sym4_col_adjoint_to_smem_tri(s_mat[a], c, bsb0_col, C112, C112_S2, &s_bgD[a][28], 2);
    sym4_col_adjoint_to_smem_tri(s_mat[a], c, bsb1_col, C112, C112_S2, &s_bgD[a][29], 2);

    if (vn) {
        float* bgx = bar_g_x0_out + static_cast<size_t>(n) * FIT_D0;
        for (int k = c; k < 62; k += 4) bgx[k] = s_bgD[a][k] * s_inv_std[k];
        bgx[62 + c] = 0.0f;
        bgx[66 + c] = 0.0f;
    }

    // Propagate back through ROState -> bar_Q0/Q1, bar_p/q, bar_T2, bar_acc_40, dA1/dA2/dwp2!
    #pragma unroll
    for (int ai = 0; ai < 3; ++ai) {
        #pragma unroll
        for (int bi = 0; bi < 3; ++bi) {
            float q0 = bar_u0[ai] * V[bi], q1 = bar_u1[ai] * V[bi];
            q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 1);
            q0 += __shfl_xor_sync(0xFFFFFFFFu, q0, 2);
            q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 1);
            q1 += __shfl_xor_sync(0xFFFFFFFFu, q1, 2);
            bar_Q0[ai][bi] += q0;
            bar_Q1[ai][bi] += q1;
        }
    }
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        bar_V[r] += (Q0[0][r]*bar_u0[0] + Q0[1][r]*bar_u0[1] + Q0[2][r]*bar_u0[2])
                  + (Q1[0][r]*bar_u1[0] + Q1[1][r]*bar_u1[1] + Q1[2][r]*bar_u1[2]);
    }

    float bp_q0[5], bq_q1[5];
    stf_adjoint(bar_Q0, bp_q0);
    stf_adjoint(bar_Q1, bq_q1);
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        const float bp = bar_p[r] + bp_q0[r];
        const float bq = bar_q[r] + bq_q1[r];
        bar_T2[r] += bp * wp0_c + bq * wp1_c;
        if (vn) {
            dwp2_0 = fmaf(T2[r], bp, dwp2_0);
            dwp2_1 = fmaf(T2[r], bq, dwp2_1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float bm1 = bar_M1[r];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float bvk = __shfl_sync(0xFFFFFFFFu, bar_V[r], base_lane + k);
            const float m1k = __shfl_sync(0xFFFFFFFFu, m1[r],    base_lane + k);
            bm1 = fmaf(bvk, s_A1[c * 4 + k], bm1);
            if (vn) dA1_col[k] = fmaf(m1k, bar_V[r], dA1_col[k]);
        }
        if (vn) bacc[8 + r * 4 + c] = bm1 * inv_dp;
    }
    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float bm2 = bar_M2[r];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float btk = __shfl_sync(0xFFFFFFFFu, bar_T2[r], base_lane + k);
            const float m2k = __shfl_sync(0xFFFFFFFFu, m2[r],     base_lane + k);
            bm2 = fmaf(btk, s_A2[c * 4 + k], bm2);
            if (vn) dA2_col[k] = fmaf(m2k, bar_T2[r], dA2_col[k]);
        }
        if (vn) bacc[20 + r * 4 + c] = bm2 * inv_dp;
    }

    // Reduce dA1_col, dA2_col, dwp2 across all 8 atoms in the warp (strides 4, 8, 16) -> lanes 0..3 flush ONCE!
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float w1 = dA1_col[k], w2 = dA2_col[k];
        w1 += __shfl_xor_sync(0xFFFFFFFFu, w1, 4);
        w1 += __shfl_xor_sync(0xFFFFFFFFu, w1, 8);
        w1 += __shfl_xor_sync(0xFFFFFFFFu, w1, 16);
        w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, 4);
        w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, 8);
        w2 += __shfl_xor_sync(0xFFFFFFFFu, w2, 16);
        if (a == 0) {
            if (w1 != 0.0f) atomicAdd(&small_grads_out[0  + k * 4 + c], w1);
            if (w2 != 0.0f) atomicAdd(&small_grads_out[16 + k * 4 + c], w2);
        }
    }
    dwp2_0 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_0, 4);
    dwp2_0 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_0, 8);
    dwp2_0 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_0, 16);
    dwp2_1 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_1, 4);
    dwp2_1 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_1, 8);
    dwp2_1 += __shfl_xor_sync(0xFFFFFFFFu, dwp2_1, 16);
    if (a == 0) {
        if (dwp2_0 != 0.0f) atomicAdd(&small_grads_out[32 + c * 2 + 0], dwp2_0);
        if (dwp2_1 != 0.0f) atomicAdd(&small_grads_out[32 + c * 2 + 1], dwp2_1);
    }
}

template <int APB>
__global__ void __launch_bounds__(96, 4) k_fit_double_bwd_v22(
    const float* __restrict__ dy,
    const float* __restrict__ dgx0,
    const float* __restrict__ cache_pm,
    const float* __restrict__ w0,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    const float* __restrict__ w3,
    const float* __restrict__ w0T,
    const float* __restrict__ w1T,
    const float* __restrict__ w2T,
    float* __restrict__ bar_x0_out,
    float* __restrict__ wbuf_pm,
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
        if (tid < FIT_D0) s_a[a][tid] = (n < N) ? __ldg(&dgx0[static_cast<size_t>(n) * FIT_D0 + tid]) : 0.0f;
    }
    __syncthreads();

    float z0[APB], z1[APB], z2[APB], gh0[APB], gh1[APB];
    float s0[APB], s1[APB], s2[APB], d1_0[APB], d1_1[APB], d1_2[APB], dy_v[APB];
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
            if (n < N) bar_x0_out[static_cast<size_t>(n) * FIT_D0 + tid] = bx0[a];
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
// KERNEL 3: Low-SMEM Contention-Free Edge Backward (`k_edge_bwd_v22_lowsmem_pf`)
//   Drops 4 KiB `s_cz4` (reloads L2-hot cos right before df_loc) -> ONLY 17.75 KiB SMEM
//   WITH CTA-local `s_dg/s_db`! Higher occupancy than v18 AND zero L2 atomic storm!
// ============================================================================
__device__ __forceinline__ void rad_bwd_stage8_v22(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0, const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4], const float2 (&s_brad2)[2][32][4],
    float2 (&s_bp2)[2][32][8], float (&s_act)[2][32][8],
    float (&brbf)[16],
    float& g0, float& g1, float& g2, float& g3,
    float& v0, float& v1, float& v2, float& v3,
    float& u0, float& u1
) {
    float4 r0 = s_rbf4[warp][lane][0], r1 = s_rbf4[warp][lane][1];
    float4 r2 = s_rbf4[warp][lane][2], r3 = s_rbf4[warp][lane][3];
    float2 b0 = s_brad2[warp][lane][0], b1 = s_brad2[warp][lane][1];
    float2 b2 = s_brad2[warp][lane][2], b3 = s_brad2[warp][lane][3];

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
        const int h = h0 + dh;
        float bp0 = 0.0f, bp1 = 0.0f, act = 0.0f;
        if (ve) {
            float gi = 0.0f, vi = 0.0f;
            const float* wg = s_w0 + h;
            const float* wv = s_w0 + 24 + h;
            gi = fmaf(r0.x, wg[0*48], gi);  vi = fmaf(r0.x, wv[0*48], vi);
            gi = fmaf(r0.y, wg[1*48], gi);  vi = fmaf(r0.y, wv[1*48], vi);
            gi = fmaf(r0.z, wg[2*48], gi);  vi = fmaf(r0.z, wv[2*48], vi);
            gi = fmaf(r0.w, wg[3*48], gi);  vi = fmaf(r0.w, wv[3*48], vi);
            gi = fmaf(r1.x, wg[4*48], gi);  vi = fmaf(r1.x, wv[4*48], vi);
            gi = fmaf(r1.y, wg[5*48], gi);  vi = fmaf(r1.y, wv[5*48], vi);
            gi = fmaf(r1.z, wg[6*48], gi);  vi = fmaf(r1.z, wv[6*48], vi);
            gi = fmaf(r1.w, wg[7*48], gi);  vi = fmaf(r1.w, wv[7*48], vi);
            gi = fmaf(r2.x, wg[8*48], gi);  vi = fmaf(r2.x, wv[8*48], vi);
            gi = fmaf(r2.y, wg[9*48], gi);  vi = fmaf(r2.y, wv[9*48], vi);
            gi = fmaf(r2.z, wg[10*48], gi); vi = fmaf(r2.z, wv[10*48], vi);
            gi = fmaf(r2.w, wg[11*48], gi); vi = fmaf(r2.w, wv[11*48], vi);
            gi = fmaf(r3.x, wg[12*48], gi); vi = fmaf(r3.x, wv[12*48], vi);
            gi = fmaf(r3.y, wg[13*48], gi); vi = fmaf(r3.y, wv[13*48], vi);
            gi = fmaf(r3.z, wg[14*48], gi); vi = fmaf(r3.z, wv[14*48], vi);
            gi = fmaf(r3.w, wg[15*48], gi); vi = fmaf(r3.w, wv[15*48], vi);

            const float sig = 1.0f / (1.0f + expf(-gi));
            const float sg  = gi * sig;
            act = sg * vi;
            const float* w1h = s_w1 + h * 8;
            float ba = fmaf(b0.x, w1h[0], fmaf(b0.y, w1h[1], fmaf(b1.x, w1h[2], b1.y * w1h[3])));
            ba = fmaf(b2.x, w1h[4], fmaf(b2.y, w1h[5], fmaf(b3.x, w1h[6], fmaf(b3.y, w1h[7], ba))));
            bp0 = ba * vi * silu_d1(gi, sig);
            bp1 = ba * sg;
            #pragma unroll
            for (int k = 0; k < 16; ++k) brbf[k] = fmaf(bp0, wg[k * 48], fmaf(bp1, wv[k * 48], brbf[k]));
        }
        s_bp2[warp][lane][dh] = make_float2(bp0, bp1);
        s_act[warp][lane][dh] = act;
    }
    __syncwarp();

    const int k4 = lane & 3, dh = lane >> 2;
    #pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float4 r  = s_rbf4[warp][t][k4];
        const float2 bp = s_bp2[warp][t][dh];
        g0 = fmaf(r.x, bp.x, g0); g1 = fmaf(r.y, bp.x, g1); g2 = fmaf(r.z, bp.x, g2); g3 = fmaf(r.w, bp.x, g3);
        v0 = fmaf(r.x, bp.y, v0); v1 = fmaf(r.y, bp.y, v1); v2 = fmaf(r.z, bp.y, v2); v3 = fmaf(r.w, bp.y, v3);
        const float2 br = s_brad2[warp][t][k4];
        const float ac  = s_act[warp][t][dh];
        u0 = fmaf(ac, br.x, u0); u1 = fmaf(ac, br.y, u1);
    }
    __syncwarp();
}

__device__ __forceinline__ void flush_stage8_atomic_v22(
    int h0, int lane, float* __restrict__ dw_pack,
    float g0, float g1, float g2, float g3,
    float v0, float v1, float v2, float v3,
    float u0, float u1
) {
    const int k4 = lane & 3, h = h0 + (lane >> 2);
    const int kbase = k4 * 4;
    if (g0 != 0.0f) atomicAdd(&dw_pack[(kbase + 0) * 48 + h], g0);
    if (g1 != 0.0f) atomicAdd(&dw_pack[(kbase + 1) * 48 + h], g1);
    if (g2 != 0.0f) atomicAdd(&dw_pack[(kbase + 2) * 48 + h], g2);
    if (g3 != 0.0f) atomicAdd(&dw_pack[(kbase + 3) * 48 + h], g3);
    if (v0 != 0.0f) atomicAdd(&dw_pack[(kbase + 0) * 48 + 24 + h], v0);
    if (v1 != 0.0f) atomicAdd(&dw_pack[(kbase + 1) * 48 + 24 + h], v1);
    if (v2 != 0.0f) atomicAdd(&dw_pack[(kbase + 2) * 48 + 24 + h], v2);
    if (v3 != 0.0f) atomicAdd(&dw_pack[(kbase + 3) * 48 + 24 + h], v3);
    const int cbase = k4 * 2;
    if (u0 != 0.0f) atomicAdd(&dw_pack[768 + h * 8 + cbase + 0], u0);
    if (u1 != 0.0f) atomicAdd(&dw_pack[768 + h * 8 + cbase + 1], u1);
}

__global__ void __launch_bounds__(64, 4) k_edge_bwd_v22_lowsmem_pf(
    const float* __restrict__ env_arr,
    const float* __restrict__ env_B_ang_arr,
    const int32_t* __restrict__ dst_arr,
    const int32_t* __restrict__ pid_arr,
    const float* __restrict__ bar_acc_40_arr,
    const float* __restrict__ bar_rad_force,
    const float* __restrict__ rbf_cos_arr,
    const float* __restrict__ rad_arr,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma_arr,
    float* __restrict__ dw_rad_pack_io,
    float* __restrict__ d_freqs_io,
    float* __restrict__ d_gamma_io,
    float* __restrict__ d_beta_io,
    int E, int P
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float  s_gamma[MAX_P_SMEM * 8];
    __shared__ float  s_dg[MAX_P_SMEM * 8];
    __shared__ float  s_db[MAX_P_SMEM * 8];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float2 s_brad2[2][32][4];
    __shared__ float2 s_bp2[2][32][8];
    __shared__ float  s_act[2][32][8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;
    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    for (int i = tid; i < p_smem * 8; i += 64) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_dg[i] = 0.0f;
        s_db[i] = 0.0f;
    }
    __syncthreads();

    float g00=0,g01=0,g02=0,g03=0, v00=0,v01=0,v02=0,v03=0, u00=0,u01=0;
    float g10=0,g11=0,g12=0,g13=0, v10=0,v11=0,v12=0,v13=0, u10=0,u11=0;
    float g20=0,g21=0,g22=0,g23=0, v20=0,v21=0,v22=0,v23=0, u20=0,u21=0;
    float r_dfreq = 0.0f;

    for (int base_e = blockIdx.x * 64; base_e < E; base_e += gridDim.x * 64) {
        const int e = base_e + tid;
        const bool ve = (e < E);
        const int my_pid = ve ? __ldg(&pid_arr[e]) : -1;
        float dg_loc[8] = {0,0,0,0,0,0,0,0};
        float db_loc[8] = {0,0,0,0,0,0,0,0};

        if (ve) {
            const int dst = __ldg(&dst_arr[e]);
            const float env = __ldg(&env_arr[e]);
            const float* ba = bar_acc_40_arr + static_cast<size_t>(dst) * 40;
            float bphi[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) bphi[c] = __ldg(&ba[c]);
            const float* ebp = env_B_ang_arr + static_cast<size_t>(e) * 8;
            for (int m = 0; m < 8; ++m) {
                const float ebm = __ldg(&ebp[m]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) bphi[k] = fmaf(__ldg(&ba[8 + m*4 + k]), ebm, bphi[k]);
            }
            const float4* rp = reinterpret_cast<const float4*>(rad_arr + static_cast<size_t>(e) * 8);
            float4 r0 = __ldg(&rp[0]), r1 = __ldg(&rp[1]);
            float rad[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            const float4* brfp = reinterpret_cast<const float4*>(bar_rad_force + static_cast<size_t>(e) * 8);
            float4 bf0 = __ldg(&brfp[0]), bf1 = __ldg(&brfp[1]);
            float brf[8] = {bf0.x, bf0.y, bf0.z, bf0.w, bf1.x, bf1.y, bf1.z, bf1.w};

            const float* gp = (p_smem > 0) ? (s_gamma + my_pid * 8) : (gamma_arr + my_pid * 8);
            float brad_tot[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float bpr = bphi[c] * env;
                brad_tot[c] = fmaf(bpr, gp[c], brf[c]);
                dg_loc[c] = bpr * rad[c];
                db_loc[c] = bpr;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_brad2[warp][lane][i] = make_float2(brad_tot[i*2+0], brad_tot[i*2+1]);

            const float4* rcp = reinterpret_cast<const float4*>(rbf_cos_arr + static_cast<size_t>(e) * 32);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_rbf4[warp][lane][i] = __ldg(&rcp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i] = make_float4(0,0,0,0);
                s_brad2[warp][lane][i]= make_float2(0,0);
            }
        }

        unsigned active = __ballot_sync(0xFFFFFFFFu, ve);
        while (active) {
            const int lead = __ffs(active) - 1;
            const int cur_pid = __shfl_sync(0xFFFFFFFFu, my_pid, lead);
            const bool match = ve && (my_pid == cur_pid);
            const unsigned same = __ballot_sync(0xFFFFFFFFu, match);
            active &= ~same;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float vg = match ? dg_loc[c] : 0.0f;
                float vb = match ? db_loc[c] : 0.0f;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    vg += __shfl_down_sync(0xFFFFFFFFu, vg, off);
                    vb += __shfl_down_sync(0xFFFFFFFFu, vb, off);
                }
                if (lane == 0) {
                    if (p_smem > 0) {
                        if (vg != 0.0f) atomicAdd(&s_dg[cur_pid * 8 + c], vg);
                        if (vb != 0.0f) atomicAdd(&s_db[cur_pid * 8 + c], vb);
                    } else {
                        if (vg != 0.0f) atomicAdd(&d_gamma_io[cur_pid * 8 + c], vg);
                        if (vb != 0.0f) atomicAdd(&d_beta_io[cur_pid * 8 + c],  vb);
                    }
                }
            }
        }
        __syncwarp();

        float brbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) brbf[k] = 0.0f;
        rad_bwd_stage8_v22(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_bwd_stage8_v22(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_bwd_stage8_v22(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        float df_loc[16];
        if (ve) {
            const float4* czp = reinterpret_cast<const float4*>(rbf_cos_arr + static_cast<size_t>(e) * 32 + 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = __ldg(&czp[i]);
                df_loc[i*4+0] = brbf[i*4+0] * cv.x; df_loc[i*4+1] = brbf[i*4+1] * cv.y;
                df_loc[i*4+2] = brbf[i*4+2] * cv.z; df_loc[i*4+3] = brbf[i*4+3] * cv.w;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) df_loc[k] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_rbf4[warp][lane][i] = make_float4(df_loc[i*4+0], df_loc[i*4+1], df_loc[i*4+2], df_loc[i*4+3]);
        __syncwarp();
        if (lane < 16) {
            const float* df_flat = reinterpret_cast<const float*>(&s_rbf4[warp][0][0]);
            #pragma unroll
            for (int t = 0; t < 32; ++t) r_dfreq += df_flat[t * 16 + lane];
        }
        __syncwarp();
    }

    __syncthreads();
    for (int i = tid; i < p_smem * 8; i += 64) {
        if (s_dg[i] != 0.0f) atomicAdd(&d_gamma_io[i], s_dg[i]);
        if (s_db[i] != 0.0f) atomicAdd(&d_beta_io[i],  s_db[i]);
    }
    if (warp == 1) {
        s_rbf4[0][lane][0] = make_float4(g00,g01,g02,g03); s_rbf4[0][lane][1] = make_float4(v00,v01,v02,v03);
        s_rbf4[0][lane][2] = make_float4(g10,g11,g12,g13); s_rbf4[0][lane][3] = make_float4(v10,v11,v12,v13);
        s_rbf4[1][lane][0] = make_float4(g20,g21,g22,g23); s_rbf4[1][lane][1] = make_float4(v20,v21,v22,v23);
        s_brad2[0][lane][0] = make_float2(u00,u01); s_brad2[0][lane][1] = make_float2(u10,u11); s_brad2[0][lane][2] = make_float2(u20,u21);
        if (lane < 16) s_act[0][lane >> 3][lane & 7] = r_dfreq;
    }
    __syncthreads();
    if (warp == 0) {
        float4 t; float2 tu;
        t = s_rbf4[0][lane][0]; g00 += t.x; g01 += t.y; g02 += t.z; g03 += t.w;
        t = s_rbf4[0][lane][1]; v00 += t.x; v01 += t.y; v02 += t.z; v03 += t.w;
        t = s_rbf4[0][lane][2]; g10 += t.x; g11 += t.y; g12 += t.z; g13 += t.w;
        t = s_rbf4[0][lane][3]; v10 += t.x; v11 += t.y; v12 += t.z; v13 += t.w;
        t = s_rbf4[1][lane][0]; g20 += t.x; g21 += t.y; g22 += t.z; g23 += t.w;
        t = s_rbf4[1][lane][1]; v20 += t.x; v21 += t.y; v22 += t.z; v23 += t.w;
        tu = s_brad2[0][lane][0]; u00 += tu.x; u01 += tu.y;
        tu = s_brad2[0][lane][1]; u10 += tu.x; u11 += tu.y;
        tu = s_brad2[0][lane][2]; u20 += tu.x; u21 += tu.y;
        flush_stage8_atomic_v22(0,  lane, dw_rad_pack_io, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v22(8,  lane, dw_rad_pack_io, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v22(16, lane, dw_rad_pack_io, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_act[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_io[lane], df_tot);
        }
    }
}

// ============================================================================
// KERNEL 4: Low-SMEM 2nd-Order RadMLP Force-Backward (`k_force_bwd_rad_v22_lowsmem`)
//   Drops 4 KiB `s_cz4` -> 23.75 KiB SMEM -> 4 CTAs/SM (vs 3 in v18)!
// ============================================================================
__device__ __forceinline__ void rad_fbwd_stage8_v22(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0, const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4], const float4 (&s_bgrbf4)[2][32][4],
    const float2 (&s_grad2)[2][32][4],
    float4 (&s_sc4)[2][32][8], float (&s_bgh)[2][32][8],
    float (&brbf)[16], float (&grbf)[16], float (&bgrad)[8],
    float& g0, float& g1, float& g2, float& g3,
    float& v0, float& v1, float& v2, float& v3,
    float& u0, float& u1
) {
    float4 r0 = s_rbf4[warp][lane][0],   r1 = s_rbf4[warp][lane][1];
    float4 r2 = s_rbf4[warp][lane][2],   r3 = s_rbf4[warp][lane][3];
    float4 d0 = s_bgrbf4[warp][lane][0], d1 = s_bgrbf4[warp][lane][1];
    float4 d2 = s_bgrbf4[warp][lane][2], d3 = s_bgrbf4[warp][lane][3];
    float2 gr0 = s_grad2[warp][lane][0], gr1 = s_grad2[warp][lane][1];
    float2 gr2 = s_grad2[warp][lane][2], gr3 = s_grad2[warp][lane][3];

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
        const int h = h0 + dh;
        float sc_g = 0.0f, sc_v = 0.0f, bg_g = 0.0f, bg_v = 0.0f, bgh = 0.0f;
        if (ve) {
            float gi = 0.0f, vi = 0.0f, dgi = 0.0f, dvi = 0.0f;
            const float* wg = s_w0 + h;
            const float* wv = s_w0 + 24 + h;
            gi  = fmaf(r0.x, wg[0*48],  gi);  vi  = fmaf(r0.x, wv[0*48],  vi);
            dgi = fmaf(d0.x, wg[0*48], dgi);  dvi = fmaf(d0.x, wv[0*48], dvi);
            gi  = fmaf(r0.y, wg[1*48],  gi);  vi  = fmaf(r0.y, wv[1*48],  vi);
            dgi = fmaf(d0.y, wg[1*48], dgi);  dvi = fmaf(d0.y, wv[1*48], dvi);
            gi  = fmaf(r0.z, wg[2*48],  gi);  vi  = fmaf(r0.z, wv[2*48],  vi);
            dgi = fmaf(d0.z, wg[2*48], dgi);  dvi = fmaf(d0.z, wv[2*48], dvi);
            gi  = fmaf(r0.w, wg[3*48],  gi);  vi  = fmaf(r0.w, wv[3*48],  vi);
            dgi = fmaf(d0.w, wg[3*48], dgi);  dvi = fmaf(d0.w, wv[3*48], dvi);
            gi  = fmaf(r1.x, wg[4*48],  gi);  vi  = fmaf(r1.x, wv[4*48],  vi);
            dgi = fmaf(d1.x, wg[4*48], dgi);  dvi = fmaf(d1.x, wv[4*48], dvi);
            gi  = fmaf(r1.y, wg[5*48],  gi);  vi  = fmaf(r1.y, wv[5*48],  vi);
            dgi = fmaf(d1.y, wg[5*48], dgi);  dvi = fmaf(d1.y, wv[5*48], dvi);
            gi  = fmaf(r1.z, wg[6*48],  gi);  vi  = fmaf(r1.z, wv[6*48],  vi);
            dgi = fmaf(d1.z, wg[6*48], dgi);  dvi = fmaf(d1.z, wv[6*48], dvi);
            gi  = fmaf(r1.w, wg[7*48],  gi);  vi  = fmaf(r1.w, wv[7*48],  vi);
            dgi = fmaf(d1.w, wg[7*48], dgi);  dvi = fmaf(d1.w, wv[7*48], dvi);
            gi  = fmaf(r2.x, wg[8*48],  gi);  vi  = fmaf(r2.x, wv[8*48],  vi);
            dgi = fmaf(d2.x, wg[8*48], dgi);  dvi = fmaf(d2.x, wv[8*48], dvi);
            gi  = fmaf(r2.y, wg[9*48],  gi);  vi  = fmaf(r2.y, wv[9*48],  vi);
            dgi = fmaf(d2.y, wg[9*48], dgi);  dvi = fmaf(d2.y, wv[9*48], dvi);
            gi  = fmaf(r2.z, wg[10*48], gi);  vi  = fmaf(r2.z, wv[10*48], vi);
            dgi = fmaf(d2.z, wg[10*48],dgi);  dvi = fmaf(d2.z, wv[10*48],dvi);
            gi  = fmaf(r2.w, wg[11*48], gi);  vi  = fmaf(r2.w, wv[11*48], vi);
            dgi = fmaf(d2.w, wg[11*48],dgi);  dvi = fmaf(d2.w, wv[11*48],dvi);
            gi  = fmaf(r3.x, wg[12*48], gi);  vi  = fmaf(r3.x, wv[12*48], vi);
            dgi = fmaf(d3.x, wg[12*48],dgi);  dvi = fmaf(d3.x, wv[12*48],dvi);
            gi  = fmaf(r3.y, wg[13*48], gi);  vi  = fmaf(r3.y, wv[13*48], vi);
            dgi = fmaf(d3.y, wg[13*48],dgi);  dvi = fmaf(d3.y, wv[13*48],dvi);
            gi  = fmaf(r3.z, wg[14*48], gi);  vi  = fmaf(r3.z, wv[14*48], vi);
            dgi = fmaf(d3.z, wg[14*48],dgi);  dvi = fmaf(d3.z, wv[14*48],dvi);
            gi  = fmaf(r3.w, wg[15*48], gi);  vi  = fmaf(r3.w, wv[15*48], vi);
            dgi = fmaf(d3.w, wg[15*48],dgi);  dvi = fmaf(d3.w, wv[15*48],dvi);

            const float sig = 1.0f / (1.0f + expf(-gi));
            const float sg  = gi * sig;
            const float sp1 = silu_d1(gi, sig);
            const float sp2 = silu_d2(gi, sig);

            const float* w1h = s_w1 + h * 8;
            float gh = fmaf(gr0.x, w1h[0], fmaf(gr0.y, w1h[1], fmaf(gr1.x, w1h[2], gr1.y * w1h[3])));
            gh = fmaf(gr2.x, w1h[4], fmaf(gr2.y, w1h[5], fmaf(gr3.x, w1h[6], fmaf(gr3.y, w1h[7], gh))));

            bgh = fmaf(dgi, vi * sp1, dvi * sg);
            #pragma unroll
            for (int c = 0; c < 8; ++c) bgrad[c] = fmaf(bgh, w1h[c], bgrad[c]);

            bg_g = gh * vi * sp1;
            bg_v = gh * sg;
            sc_g = gh * fmaf(dgi, vi * sp2, dvi * sp1);
            sc_v = gh * dgi * sp1;

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float wgk = wg[k * 48], wvk = wv[k * 48];
                brbf[k] = fmaf(sc_g, wgk, fmaf(sc_v, wvk, brbf[k]));
                grbf[k] = fmaf(bg_g, wgk, fmaf(bg_v, wvk, grbf[k]));
            }
        }
        s_sc4[warp][lane][dh] = make_float4(sc_g, sc_v, bg_g, bg_v);
        s_bgh[warp][lane][dh] = bgh;
    }
    __syncwarp();

    const int k4 = lane & 3, dh = lane >> 2;
    #pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float4 r  = s_rbf4[warp][t][k4];
        const float4 d  = s_bgrbf4[warp][t][k4];
        const float4 sc = s_sc4[warp][t][dh];
        g0 = fmaf(r.x, sc.x, fmaf(d.x, sc.z, g0));
        g1 = fmaf(r.y, sc.x, fmaf(d.y, sc.z, g1));
        g2 = fmaf(r.z, sc.x, fmaf(d.z, sc.z, g2));
        g3 = fmaf(r.w, sc.x, fmaf(d.w, sc.z, g3));
        v0 = fmaf(r.x, sc.y, fmaf(d.x, sc.w, v0));
        v1 = fmaf(r.y, sc.y, fmaf(d.y, sc.w, v1));
        v2 = fmaf(r.z, sc.y, fmaf(d.z, sc.w, v2));
        v3 = fmaf(r.w, sc.y, fmaf(d.w, sc.w, v3));
        const float2 gr = s_grad2[warp][t][k4];
        const float bh  = s_bgh[warp][t][dh];
        u0 = fmaf(bh, gr.x, u0);
        u1 = fmaf(bh, gr.y, u1);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(64, 4) k_force_bwd_rad_v22_lowsmem(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ u_arr,
    const int32_t* __restrict__ src_arr,
    const int32_t* __restrict__ dst_arr,
    const float* __restrict__ bar_F_arr,
    const float* __restrict__ g_rad_arr,
    const float* __restrict__ rbf_cos_arr,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    float* __restrict__ bar_g_rad_out,
    float* __restrict__ dw_rad_pack_out,
    float* __restrict__ d_freqs_out,
    int E
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float  s_freqs[16];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_bgrbf4[2][32][4];
    __shared__ float2 s_grad2[2][32][4];
    __shared__ float4 s_sc4[2][32][8];
    __shared__ float  s_bgh[2][32][8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    __syncthreads();

    float g00=0,g01=0,g02=0,g03=0, v00=0,v01=0,v02=0,v03=0, u00=0,u01=0;
    float g10=0,g11=0,g12=0,g13=0, v10=0,v11=0,v12=0,v13=0, u10=0,u11=0;
    float g20=0,g21=0,g22=0,g23=0, v20=0,v21=0,v22=0,v23=0, u20=0,u21=0;
    float r_dfreq = 0.0f;

    for (int base_e = blockIdx.x * 64; base_e < E; base_e += gridDim.x * 64) {
        const int e = base_e + tid;
        const bool ve = (e < E);
        float r_e = 0.0f, bar_g_r = 0.0f;

        if (ve) {
            const int dst = __ldg(&dst_arr[e]), src = __ldg(&src_arr[e]);
            const float* bfd = bar_F_arr + static_cast<size_t>(dst) * 3;
            const float* bfs = bar_F_arr + static_cast<size_t>(src) * 3;
            const float* up  = u_arr + static_cast<size_t>(e) * 3;
            bar_g_r = fmaf(__ldg(&bfd[0]) - __ldg(&bfs[0]), __ldg(&up[0]),
                      fmaf(__ldg(&bfd[1]) - __ldg(&bfs[1]), __ldg(&up[1]),
                          (__ldg(&bfd[2]) - __ldg(&bfs[2])) * __ldg(&up[2])));
            r_e = __ldg(&r_arr[e]);
            const float inv_r = __ldg(&inv_r_arr[e]);
            const float bg_ir = bar_g_r * inv_r;

            const float4* rcp = reinterpret_cast<const float4*>(rbf_cos_arr + static_cast<size_t>(e) * 32);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 rv = __ldg(&rcp[i]);
                const float4 cv = __ldg(&rcp[4 + i]);
                s_rbf4[warp][lane][i] = rv;
                s_bgrbf4[warp][lane][i] = make_float4(
                    bg_ir * fmaf(s_freqs[i*4+0], cv.x, -rv.x),
                    bg_ir * fmaf(s_freqs[i*4+1], cv.y, -rv.y),
                    bg_ir * fmaf(s_freqs[i*4+2], cv.z, -rv.z),
                    bg_ir * fmaf(s_freqs[i*4+3], cv.w, -rv.w)
                );
            }
            const float2* gp = reinterpret_cast<const float2*>(g_rad_arr + static_cast<size_t>(e) * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_grad2[warp][lane][i] = __ldg(&gp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i]   = make_float4(0, 0, 0, 0);
                s_bgrbf4[warp][lane][i] = make_float4(0, 0, 0, 0);
                s_grad2[warp][lane][i]  = make_float2(0, 0);
            }
        }
        __syncwarp();

        float brbf[16], grbf[16], bgrad[8];
        #pragma unroll
        for (int k = 0; k < 16; ++k) { brbf[k] = 0.0f; grbf[k] = 0.0f; }
        #pragma unroll
        for (int c = 0; c < 8; ++c) bgrad[c] = 0.0f;

        rad_fbwd_stage8_v22(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_fbwd_stage8_v22(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_fbwd_stage8_v22(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        float df_loc[16];
        if (ve) {
            float4* out_g = reinterpret_cast<float4*>(bar_g_rad_out + static_cast<size_t>(e) * 8);
            out_g[0] = make_float4(bgrad[0], bgrad[1], bgrad[2], bgrad[3]);
            out_g[1] = make_float4(bgrad[4], bgrad[5], bgrad[6], bgrad[7]);
            const float scale_r = bar_g_r * r_e;
            const float4* czp = reinterpret_cast<const float4*>(rbf_cos_arr + static_cast<size_t>(e) * 32 + 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 rv = s_rbf4[warp][lane][i];
                const float4 cv = __ldg(&czp[i]);
                df_loc[i*4+0] = fmaf(brbf[i*4+0], cv.x, -(scale_r * s_freqs[i*4+0] * rv.x) * grbf[i*4+0]);
                df_loc[i*4+1] = fmaf(brbf[i*4+1], cv.y, -(scale_r * s_freqs[i*4+1] * rv.y) * grbf[i*4+1]);
                df_loc[i*4+2] = fmaf(brbf[i*4+2], cv.z, -(scale_r * s_freqs[i*4+2] * rv.z) * grbf[i*4+2]);
                df_loc[i*4+3] = fmaf(brbf[i*4+3], cv.w, -(scale_r * s_freqs[i*4+3] * rv.w) * grbf[i*4+3]);
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) df_loc[k] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) s_rbf4[warp][lane][i] = make_float4(df_loc[i*4+0], df_loc[i*4+1], df_loc[i*4+2], df_loc[i*4+3]);
        __syncwarp();
        if (lane < 16) {
            const float* df_flat = reinterpret_cast<const float*>(&s_rbf4[warp][0][0]);
            #pragma unroll
            for (int t = 0; t < 32; ++t) r_dfreq += df_flat[t * 16 + lane];
        }
        __syncwarp();
    }

    __syncthreads();
    if (warp == 1) {
        s_rbf4[0][lane][0] = make_float4(g00,g01,g02,g03); s_rbf4[0][lane][1] = make_float4(v00,v01,v02,v03);
        s_rbf4[0][lane][2] = make_float4(g10,g11,g12,g13); s_rbf4[0][lane][3] = make_float4(v10,v11,v12,v13);
        s_rbf4[1][lane][0] = make_float4(g20,g21,g22,g23); s_rbf4[1][lane][1] = make_float4(v20,v21,v22,v23);
        s_grad2[0][lane][0] = make_float2(u00,u01); s_grad2[0][lane][1] = make_float2(u10,u11); s_grad2[0][lane][2] = make_float2(u20,u21);
        if (lane < 16) s_bgh[0][lane >> 3][lane & 7] = r_dfreq;
    }
    __syncthreads();
    if (warp == 0) {
        float4 t; float2 tu;
        t = s_rbf4[0][lane][0]; g00 += t.x; g01 += t.y; g02 += t.z; g03 += t.w;
        t = s_rbf4[0][lane][1]; v00 += t.x; v01 += t.y; v02 += t.z; v03 += t.w;
        t = s_rbf4[0][lane][2]; g10 += t.x; g11 += t.y; g12 += t.z; g13 += t.w;
        t = s_rbf4[0][lane][3]; v10 += t.x; v11 += t.y; v12 += t.z; v13 += t.w;
        t = s_rbf4[1][lane][0]; g20 += t.x; g21 += t.y; g22 += t.z; g23 += t.w;
        t = s_rbf4[1][lane][1]; v20 += t.x; v21 += t.y; v22 += t.z; v23 += t.w;
        tu = s_grad2[0][lane][0]; u00 += tu.x; u01 += tu.y;
        tu = s_grad2[0][lane][1]; u10 += tu.x; u11 += tu.y;
        tu = s_grad2[0][lane][2]; u20 += tu.x; u21 += tu.y;
        flush_stage8_atomic_v22(0,  lane, dw_rad_pack_out, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v22(8,  lane, dw_rad_pack_out, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v22(16, lane, dw_rad_pack_out, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_bgh[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_out[lane], df_tot);
        }
    }
}

}  // namespace

extern "C" {

void launch_ro_fit_fwd_v22(
    void* stream_ptr,
    const float* acc_40, const float* div0, const float* divp,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const int64_t* atype, const float* type_emb,
    const float* wa1, const float* wa2, const float* wp2,
    const float* mean, const float* inv_std,
    const float* w0, const float* b0, const float* w1, const float* b1,
    const float* w2, const float* b2, const float* w3, const float* b3,
    const float* w0T, const float* w1T, const float* w2T,
    float* x0_out, float* y_out, float* gx0_out, float* cache_pm, float* adj_42_out, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (N >= 1024) {
        k_ro_fit_fwd_v22_4lane<4><<<(N + 3) / 4, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    } else if (N >= 512) {
        k_ro_fit_fwd_v22_4lane<2><<<(N + 1) / 2, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    } else {
        k_ro_fit_fwd_v22_4lane<1><<<N, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    }
}

void launch_ro_bwd_adj_v22(
    void* stream_ptr,
    const float* acc_40, const float* g_x0, const float* bar_adj_42,
    const float* inv_div0, const float* inv_divp, const float* two_inv_divp,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* bar_g_x0_out, float* bar_acc_40_out, float* small_grads_out, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_ro_bwd_adj_v22_4lane<<<(N + 7) / 8, 32, 0, s>>>(
        acc_40, g_x0, bar_adj_42, inv_div0, inv_divp, two_inv_divp,
        wa1, wa2, wp2, inv_std, bar_g_x0_out, bar_acc_40_out, small_grads_out, N);
}

void launch_fit_double_bwd_v22(
    void* stream_ptr,
    const float* bar_y, const float* bar_gx0, const float* cache_pm,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    float* bar_x0_out, float* wbuf_pm, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (N >= 1024) {
        k_fit_double_bwd_v22<4><<<(N + 3) / 4, 96, 0, s>>>(
            bar_y, bar_gx0, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_out, wbuf_pm, N);
    } else if (N >= 512) {
        k_fit_double_bwd_v22<2><<<(N + 1) / 2, 96, 0, s>>>(
            bar_y, bar_gx0, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_out, wbuf_pm, N);
    } else {
        k_fit_double_bwd_v22<1><<<N, 96, 0, s>>>(
            bar_y, bar_gx0, cache_pm, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0_out, wbuf_pm, N);
    }
}

void launch_edge_bwd_v22(
    void* stream_ptr,
    const float* env, const float* env_B_ang, const int32_t* dst, const int32_t* pid,
    const float* bar_acc_40, const float* bar_rad_force, const float* rbf_cos, const float* rad,
    const float* rad_w0, const float* rad_w1, const float* gamma,
    float* dw_rad_pack_io, float* d_freqs_io, float* d_gamma_io, float* d_beta_io, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(564, (E + 63) / 64);
    k_edge_bwd_v22_lowsmem_pf<<<blocks, 64, 0, s>>>(
        env, env_B_ang, dst, pid, bar_acc_40, bar_rad_force, rbf_cos, rad,
        rad_w0, rad_w1, gamma, dw_rad_pack_io, d_freqs_io, d_gamma_io, d_beta_io, E, P);
}

void launch_force_bwd_rad_v22(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* u,
    const int32_t* src, const int32_t* dst, const float* bar_F, const float* g_rad,
    const float* rbf_cos, const float* freqs, const float* rad_w0, const float* rad_w1,
    float* bar_g_rad_out, float* dw_rad_pack_out, float* d_freqs_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(564, (E + 63) / 64);
    k_force_bwd_rad_v22_lowsmem<<<blocks, 64, 0, s>>>(
        r, inv_r, u, src, dst, bar_F, g_rad, rbf_cos, freqs, rad_w0, rad_w1,
        bar_g_rad_out, dw_rad_pack_out, d_freqs_out, E);
}

}  // extern "C"
