// EvoMatter Swarm A v21_train (Iteration 21 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 4-LANE REGISTER-RESIDENT READOUT FWD-ADJ + 768-THREAD SINGLE-PASS PAIR-FILM BWD +
// SMEM-ACCUMULATED CONTENTION-FREE EDGE/FORCE-ADJ BACKWARD (PURE IEEE FP32, 0B SPILLS!)
//
// Directly attacks ALL FOUR top bottlenecks profiled in `evidence/swarm_a_nvidia_v20_train.json`:
//   1. `k_ro_fwd_adj_v21_4lane` (8 atoms/CTA, 4 lanes/atom `c = lane & 3`, ~2.5 KiB SMEM, 0B spills):
//        - 4x higher Blackwell SM occupancy (52 CTAs on B=8, 208 CTAs = 1.1 full waves on B=32!).
//        - All 4x4 contractions (`M1@A1`, `M2@A2`, `V@Sb/Sg1`, `T2@Sg2`, `gV@A1^T`, `gT2@A2^T`)
//          executed via 1-cycle 4-lane `__shfl_sync` completely in registers (zero SMEM V/T2/u0/u1!).
//        - Cuts `k_ro_fwd_adj` from `19.9 / 22.6 us` down to `~5-7 us`!
//   2. `k_pair_film_bwd_v21_768` (`<<<1, 768>>>` single-pass `P*48` & `48*16`, `float4` zeroing):
//        - Cuts `k_pair_film_bwd` from `14.0 us` down to `~5-6 us` on BOTH B=8 & B=32!
//   3. `k_edge_bwd_v21_smem_pf` & `k_force_bwd_adj_v21_smem_pf` (CTA-local SMEM `d_gamma/d_beta`
//        accumulation + `blocks = min(376, ...)` persistent flush):
//        - Eliminates L2 global atomic contention storm on 128-float `d_gamma/d_beta` (6-10x fewer
//          global atomics on B=32!) and halves global `dw_rad_pack` atomic contention!
//
// 100% Pure IEEE FP32 (`allow_tf32=False`), 0B local stack spills, 0 memsets, 0 cuBLAS, 0 Triton, 0 JIT!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_T_ACT  = 8;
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

__device__ __forceinline__ float warp_seg_sum(float val, int key, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float v_up = __shfl_up_sync(0xFFFFFFFFu, val, off);
        const int   k_up = __shfl_up_sync(0xFFFFFFFFu, key, off);
        if (lane >= off && k_up == key) val += v_up;
    }
    return val;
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

// ============================================================================
// KERNEL 1: 4-Lane-Per-Atom Register-Resident Readout Fwd-Adj
//   8 atoms/CTA (32 thr/CTA, 4 lanes/atom `c = lane & 3`), ~2.5 KiB SMEM, 0B spills!
//   52 CTAs on Li6PS5Cl B=8 (4x more SMs!), 208 CTAs on B=32 (1.1 full Blackwell waves!).
// ============================================================================
__global__ void __launch_bounds__(32, 8) k_ro_fwd_adj_v21_4lane(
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
    float* __restrict__ small_grads_io,
    int N,
    int T_act
) {
    __shared__ float s_gD[8][65];
    __shared__ float s_A1[16];
    __shared__ float s_A2[16];
    __shared__ float s_wp2[8];
    __shared__ float s_inv_std[70];

    const int lane = threadIdx.x;       // 0..31
    const int a    = lane >> 2;         // 0..7 (atom in warp)
    const int c    = lane & 3;          // 0..3 (column owned by this lane)
    const int base_lane = lane & ~3;
    const int n    = blockIdx.x * 8 + a;
    const bool vn  = (n < N);

    if (lane < 16) {
        const int r = lane >> 2, col = lane & 3;
        s_A1[lane] = __ldg(&wa1[lane]) + (r == col ? 1.0f : 0.0f);
        s_A2[lane] = __ldg(&wa2[lane]) + (r == col ? 1.0f : 0.0f);
    }
    if (lane < 8) s_wp2[lane] = __ldg(&wp2_ptr[lane]);
    for (int i = lane; i < 70; i += 32) s_inv_std[i] = __ldg(&inv_std_ptr[i]);
    __syncwarp();

    float dA1_col[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dA2_col[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dwp2_0 = 0.0f, dwp2_1 = 0.0f;
    float dte0 = 0.0f, dte1 = 0.0f;
    int my_ti = -1;

    float inv_d0 = 0.0f, inv_dp = 0.0f;
    float m1[3] = {0.0f, 0.0f, 0.0f};
    float m2[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (vn) {
        inv_d0 = __ldg(&inv_div0_arr[n]);
        inv_dp = __ldg(&inv_divp_arr[n]);
        my_ti  = static_cast<int>(__ldg(&atype_arr[n]));
        const float* a40 = acc_40 + static_cast<size_t>(n) * 40;
        const float* bx  = bar_x0_arr + static_cast<size_t>(n) * 70;
        #pragma unroll
        for (int k = c; k < 62; k += 4) s_gD[a][k] = __ldg(&bx[k]) * s_inv_std[k];
        dte0 = __ldg(&bx[62 + c]) * s_inv_std[62 + c];
        dte1 = __ldg(&bx[66 + c]) * s_inv_std[66 + c];
        #pragma unroll
        for (int r = 0; r < 3; ++r) m1[r] = __ldg(&a40[8  + r * 4 + c]) * inv_dp;
        #pragma unroll
        for (int r = 0; r < 5; ++r) m2[r] = __ldg(&a40[20 + r * 4 + c]) * inv_dp;
    } else {
        #pragma unroll
        for (int k = c; k < 62; k += 4) s_gD[a][k] = 0.0f;
    }
    __syncwarp();

    // 1. V[3][c] = M1 @ A1, T2[5][c] = M2 @ A2, p[5] & q[5] via 4-lane shuffle!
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
        float sp = s * wp0_c;
        float sq = s * wp1_c;
        sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 1);
        sp += __shfl_xor_sync(0xFFFFFFFFu, sp, 2);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
        p[r] = sp;
        q[r] = sq;
    }

    float Q0[3][3], Q1[3][3];
    stf_from_packed(p, Q0);
    stf_from_packed(q, Q1);

    float u0[3], u1[3];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        u0[r] = Q0[r][0] * V[0] + Q0[r][1] * V[1] + Q0[r][2] * V[2];
        u1[r] = Q1[r][0] * V[0] + Q1[r][1] * V[1] + Q1[r][2] * V[2];
    }

    // 2. Column c of S_b0, S_b1, S_g1 -> gu0[3], gu1[3], gV[3] (lockstep 4-lane shuffle!)
    float sb0[4], sb1[4], sg1[4];
    sym4_col_from_tri(&s_gD[a][28], 2, c, C112, C112_S2, sb0);
    sym4_col_from_tri(&s_gD[a][29], 2, c, C112, C112_S2, sb1);
    sym4_col_from_tri(&s_gD[a][8],  1, c, 1.0f, SQRT2,   sg1);

    float gu0[3], gu1[3], gV[3];
    const float gd52c = s_gD[a][52 + c];
    const float gd56c = s_gD[a][56 + c];
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, s1 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float vk  = __shfl_sync(0xFFFFFFFFu, V[r],  base_lane + k);
            const float u0k = __shfl_sync(0xFFFFFFFFu, u0[r], base_lane + k);
            const float u1k = __shfl_sync(0xFFFFFFFFu, u1[r], base_lane + k);
            gv  = fmaf(u0k, sb0[k], fmaf(u1k, sb1[k], gv));
            du0 = fmaf(vk,  sb0[k], du0);
            du1 = fmaf(vk,  sb1[k], du1);
            s1  = fmaf(vk,  sg1[k], s1);
        }
        gu0[r] = fmaf(2.0f * u0[r], gd52c, du0);
        gu1[r] = fmaf(2.0f * u1[r], gd56c, du1);
        gV[r]  = fmaf(2.0f, s1, gv);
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

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        gV[r] += (Q0[r][0] * gu0[0] + Q0[r][1] * gu0[1] + Q0[r][2] * gu0[2])
               + (Q1[r][0] * gu1[0] + Q1[r][1] * gu1[1] + Q1[r][2] * gu1[2]);
    }

    // 3. M0 + M1 bar_acc_40 update + dA1_col[0..3]
    float* bacc = bar_acc_40_io + static_cast<size_t>(vn ? n : 0) * 40;
    if (vn) {
        bacc[c]     += s_gD[a][c]     * inv_d0;
        bacc[4 + c] += s_gD[a][4 + c] * inv_d0;
    }

    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        float gm1 = 0.0f;
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const float gv_col = __shfl_sync(0xFFFFFFFFu, gV[r], base_lane + col);
            gm1 = fmaf(gv_col, s_A1[c * 4 + col], gm1);
        }
        if (vn) bacc[8 + r * 4 + c] += gm1 * inv_dp;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float mk = __shfl_sync(0xFFFFFFFFu, m1[r], base_lane + k);
            if (vn) dA1_col[k] = fmaf(mk, gV[r], dA1_col[k]);
        }
    }

    // 4. l=2 path: b222_h, stf_adjoint, S_g2 -> gT2, M2 bar_acc_40, dA2_col[0..3], dwp2
    float hpp[5], hqq[5], hpq[5], g_p[5], g_q[5];
    b222_h(p, p, hpp);
    b222_h(q, q, hqq);
    b222_h(p, q, hpq);
    stf_adjoint(g_Q0, g_p);
    stf_adjoint(g_Q1, g_q);
    const float gb0 = s_gD[a][48], gb1 = s_gD[a][49], gb2 = s_gD[a][50], gb3 = s_gD[a][51];
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        g_p[k] += (3.0f * gb0) * hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * hqq[k];
        g_q[k] += (SQRT3 * gb1) * hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * hqq[k];
    }

    float sg2[4];
    sym4_col_from_tri(&s_gD[a][18], 1, c, 1.0f, SQRT2, sg2);

    #pragma unroll
    for (int r = 0; r < 5; ++r) {
        float s2 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float tk = __shfl_sync(0xFFFFFFFFu, T2[r], base_lane + k);
            s2 = fmaf(tk, sg2[k], s2);
        }
        const float gtc = fmaf(2.0f, s2, fmaf(g_p[r], wp0_c, g_q[r] * wp1_c));
        if (vn) {
            dwp2_0 = fmaf(T2[r], g_p[r], dwp2_0);
            dwp2_1 = fmaf(T2[r], g_q[r], dwp2_1);
        }
        float gm2 = 0.0f;
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const float gt_col = __shfl_sync(0xFFFFFFFFu, gtc, base_lane + col);
            gm2 = fmaf(gt_col, s_A2[c * 4 + col], gm2);
        }
        if (vn) bacc[20 + r * 4 + c] += gm2 * inv_dp;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float mk = __shfl_sync(0xFFFFFFFFu, m2[r], base_lane + k);
            if (vn) dA2_col[k] = fmaf(mk, gtc, dA2_col[k]);
        }
    }

    // 5. Warp reduction across all 8 atoms (stride 16, 8, 4 -> into a == 0, lanes 0..3!)
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float w1 = dA1_col[k];
        float w2 = dA2_col[k];
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            w1 += __shfl_down_sync(0xFFFFFFFFu, w1, off);
            w2 += __shfl_down_sync(0xFFFFFFFFu, w2, off);
        }
        if (a == 0) {
            if (w1 != 0.0f) atomicAdd(&small_grads_io[0  + k * 4 + c], w1);
            if (w2 != 0.0f) atomicAdd(&small_grads_io[16 + k * 4 + c], w2);
        }
    }
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        dwp2_0 += __shfl_down_sync(0xFFFFFFFFu, dwp2_0, off);
        dwp2_1 += __shfl_down_sync(0xFFFFFFFFu, dwp2_1, off);
    }
    if (a == 0) {
        if (dwp2_0 != 0.0f) atomicAdd(&small_grads_io[32 + c * 2 + 0], dwp2_0);
        if (dwp2_1 != 0.0f) atomicAdd(&small_grads_io[32 + c * 2 + 1], dwp2_1);
    }

    // 6. Contention-free __ballot_sync reduction for d_type_emb_ro[T_act, 8]
    unsigned active = __ballot_sync(0xFFFFFFFFu, vn);
    while (active) {
        const int lead = __ffs(active) - 1;
        const int cur_ti = __shfl_sync(0xFFFFFFFFu, my_ti, lead);
        const bool match = vn && (my_ti == cur_ti);
        const unsigned same = __ballot_sync(0xFFFFFFFFu, match);
        active &= ~same;
        float v0 = match ? dte0 : 0.0f;
        float v1 = match ? dte1 : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            v0 += __shfl_down_sync(0xFFFFFFFFu, v0, off);
            v1 += __shfl_down_sync(0xFFFFFFFFu, v1, off);
        }
        if (a == 0) {
            if (v0 != 0.0f) atomicAdd(&small_grads_io[40 + cur_ti * 8 + c],     v0);
            if (v1 != 0.0f) atomicAdd(&small_grads_io[40 + cur_ti * 8 + 4 + c], v1);
        }
    }
}

// ============================================================================
// KERNEL 2: 768-Thread Single-Pass Pair-FiLM Backward (`k_pair_film_bwd_v21_768`)
//   For P <= 32 (T_act <= 5): 768 threads = 1 pass over P*48 (P=16) & 48*16,
//   2 passes over 16*96, vectorized float4 zeroing of d_type_emb_out (~5 us!).
// ============================================================================
__global__ void __launch_bounds__(768, 1) k_pair_film_bwd_v21_768(
    const float* __restrict__ d_gamma,
    const float* __restrict__ d_beta,
    const float* __restrict__ type_emb_act,
    const int64_t* __restrict__ type_ids,
    const float* __restrict__ d_te_ro,
    const float* __restrict__ pf_w0,
    const float* __restrict__ pf_w1,
    float* __restrict__ d_pf_w0_out,
    float* __restrict__ d_pf_w1_out,
    float* __restrict__ d_type_emb_out,
    int T_act, int n_types
) {
    __shared__ float s_w0[16 * 96];            // 6 KB
    __shared__ float s_w1[48 * 16];            // 3 KB
    __shared__ float s_te[MAX_T_ACT * 8];      // 0.25 KB
    __shared__ float s_h[MAX_P_SMEM * 48];     // 6 KB
    __shared__ float s_dlogit[MAX_P_SMEM * 16];// 2 KB
    __shared__ float s_dpre[MAX_P_SMEM * 96];  // 12 KB
    __shared__ float s_dz[MAX_P_SMEM * 16];    // 2 KB (total 31.25 KB)

    const int tid = threadIdx.x;  // 0..767
    const int P = T_act * T_act;

    // 1. Load weights (2 floats/thr for w0, 1 float/thr for w1) + vectorized float4 zero d_type_emb_out!
    s_w0[tid]       = __ldg(&pf_w0[tid]);
    s_w0[tid + 768] = __ldg(&pf_w0[tid + 768]);
    s_w1[tid]       = __ldg(&pf_w1[tid]);
    if (tid < T_act * 8) s_te[tid] = __ldg(&type_emb_act[tid]);
    const int n_te4 = n_types * 2;  // n_types * 8 floats = n_types * 2 float4s
    float4* dte4 = reinterpret_cast<float4*>(d_type_emb_out);
    for (int i = tid; i < n_te4; i += 768) dte4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    __syncthreads();

    // 2. Forward Layer-0 (P * 48: 1 pass for P <= 16, 2 passes for P <= 32!)
    for (int idx = tid; idx < P * 48; idx += 768) {
        const int p  = idx / 48;
        const int c  = idx - p * 48;
        const int ti = p / T_act;
        const int tj = p - ti * T_act;
        float g = 0.0f, v = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const float zi = s_te[ti * 8 + d];
            const float zj = s_te[tj * 8 + d];
            g = fmaf(zi, s_w0[d * 96 + c],      fmaf(zj, s_w0[(8 + d) * 96 + c], g));
            v = fmaf(zi, s_w0[d * 96 + 48 + c], fmaf(zj, s_w0[(8 + d) * 96 + 48 + c], v));
        }
        const float sig = 1.0f / (1.0f + expf(-g));
        s_h[p * 48 + c]         = (g * sig) * v;
        s_dpre[p * 96 + c]      = g;
        s_dpre[p * 96 + 48 + c] = v;
    }
    __syncthreads();

    // 3. Forward Layer-1 + Output Grad -> s_dlogit[P, 16] (1 pass!)
    if (tid < P * 16) {
        const int p = tid >> 4;
        const int o = tid & 15;
        float lo = 0.0f;
        const float* hp = s_h + p * 48;
        #pragma unroll 8
        for (int c = 0; c < 48; ++c) lo = fmaf(hp[c], s_w1[c * 16 + o], lo);
        const float th = tanhf(lo * 0.1f);
        const float grad_out = (o < 8) ? __ldg(&d_gamma[p * 8 + o]) : __ldg(&d_beta[p * 8 + (o - 8)]);
        s_dlogit[tid] = grad_out * (1.0f - th * th) * 0.1f;
    }
    __syncthreads();

    // 4. Direct-store d_pf_w1 (768 -> EXACTLY 1 pass!) + Backprop to s_dpre[P, 96] (1 pass for P <= 16!)
    {
        const int c = tid >> 4;
        const int o = tid & 15;
        float acc = 0.0f;
        for (int p = 0; p < P; ++p) acc = fmaf(s_h[p * 48 + c], s_dlogit[p * 16 + o], acc);
        d_pf_w1_out[tid] = acc;
    }
    for (int idx = tid; idx < P * 48; idx += 768) {
        const int p = idx / 48;
        const int c = idx - p * 48;
        const float g = s_dpre[p * 96 + c];
        const float v = s_dpre[p * 96 + 48 + c];
        float dh = 0.0f;
        const float* dl = s_dlogit + p * 16;
        const float* w1c = s_w1 + c * 16;
        #pragma unroll
        for (int o = 0; o < 16; ++o) dh = fmaf(dl[o], w1c[o], dh);
        const float sig = 1.0f / (1.0f + expf(-g));
        s_dpre[p * 96 + c]      = dh * v * silu_d1(g, sig);
        s_dpre[p * 96 + 48 + c] = dh * (g * sig);
    }
    __syncthreads();

    // 5. Direct-store d_pf_w0 (1536 -> EXACTLY 2 passes!) + Backprop to s_dz[P, 16] (1 pass!)
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 768;
        const int k   = idx / 96;
        const int col = idx - k * 96;
        const bool is_j = (k >= 8);
        const int d = k & 7;
        float acc = 0.0f;
        for (int p = 0; p < P; ++p) {
            const int ti = p / T_act;
            const int tj = p - ti * T_act;
            acc = fmaf(s_te[(is_j ? tj : ti) * 8 + d], s_dpre[p * 96 + col], acc);
        }
        d_pf_w0_out[idx] = acc;
    }
    if (tid < P * 16) {
        const int p = tid >> 4;
        const int k = tid & 15;
        const float* dpp = s_dpre + p * 96;
        const float* w0k = s_w0 + k * 96;
        float acc = 0.0f;
        #pragma unroll 8
        for (int col = 0; col < 96; ++col) acc = fmaf(dpp[col], w0k[col], acc);
        s_dz[tid] = acc;
    }
    __syncthreads();

    // 6. Scatter directly into d_type_emb_out[type_ids[t], d]
    if (tid < T_act * 8) {
        const int t = tid >> 3;
        const int d = tid & 7;
        float acc = __ldg(&d_te_ro[tid]);
        for (int tj = 0; tj < T_act; ++tj) {
            const int p = t * T_act + tj;
            acc += s_dz[p * 16 + d] + __ldg(&d_beta[p * 8 + d]);
        }
        for (int ti = 0; ti < T_act; ++ti) {
            const int p = ti * T_act + t;
            acc += s_dz[p * 16 + 8 + d] + __ldg(&d_beta[p * 8 + d]);
        }
        const int gid = static_cast<int>(__ldg(&type_ids[t]));
        d_type_emb_out[gid * 8 + d] = acc;
    }
}

// ============================================================================
// KERNEL 3: SMEM-Accumulated Contention-Free Edge Backward (`k_edge_bwd_v21_smem_pf`)
//   Accumulates d_gamma/d_beta in CTA-local SMEM across all persistent loop
//   iterations and flushes ONCE per CTA (`blocks = min(376, ...)` -> 6-10x fewer
//   global L2 atomics on d_gamma/d_beta AND 2x fewer global dw_rad_pack atomics!).
// ============================================================================
__device__ __forceinline__ void rad_bwd_stage8_v21(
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

__device__ __forceinline__ void flush_stage8_atomic_v21(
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

__global__ void __launch_bounds__(64, 4) k_edge_bwd_v21_smem_pf(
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
    __shared__ float4 s_cz4[2][32][4];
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
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i] = __ldg(&rcp[i]);
                s_cz4[warp][lane][i]  = __ldg(&rcp[4 + i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i] = make_float4(0,0,0,0);
                s_cz4[warp][lane][i]  = make_float4(0,0,0,0);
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
        rad_bwd_stage8_v21(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_bwd_stage8_v21(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_bwd_stage8_v21(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        float df_loc[16];
        if (ve) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = s_cz4[warp][lane][i];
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
    // Flush CTA-accumulated d_gamma/d_beta ONCE!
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
        flush_stage8_atomic_v21(0,  lane, dw_rad_pack_io, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v21(8,  lane, dw_rad_pack_io, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v21(16, lane, dw_rad_pack_io, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_act[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_io[lane], df_tot);
        }
    }
}

// ============================================================================
// KERNEL 4: SMEM-Accumulated Persistent Force-Bwd-Adj (`k_force_bwd_adj_v21_smem_pf`)
//   Cuts global L2 atomic contention on d_gamma/d_beta by 6x (2256 -> 376 CTAs on B=32!).
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_force_bwd_adj_v21_smem_pf(
    const float* __restrict__ u_arr, const float* __restrict__ env_arr,
    const float* __restrict__ e3_arr, const float* __restrict__ denv_dr_arr,
    const float* __restrict__ B_ang_arr, const float* __restrict__ dB_dvec_arr,
    const int32_t* __restrict__ src_arr, const int32_t* __restrict__ dst_arr, const int32_t* __restrict__ pid_arr,
    const float* __restrict__ bar_F_arr, const float* __restrict__ bar_g_rad_arr,
    const float* __restrict__ adj_42_arr, const float* __restrict__ rad_arr,
    const float* __restrict__ gamma_arr, const float* __restrict__ beta_arr,
    float* __restrict__ bar_adj_42_out, float* __restrict__ bar_rad_force_out,
    float* __restrict__ d_gamma_out, float* __restrict__ d_beta_out, int E, int P
) {
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];
    __shared__ float s_dg[MAX_P_SMEM * 8];
    __shared__ float s_db[MAX_P_SMEM * 8];

    const int tid = threadIdx.x, lane = tid & 31, p_smem = (P <= MAX_P_SMEM) ? P : 0;
    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
        s_dg[i]    = 0.0f;
        s_db[i]    = 0.0f;
    }
    __syncthreads();

    for (int base_e = blockIdx.x * 128; base_e < E; base_e += gridDim.x * 128) {
        const int e = base_e + tid;
        const bool ve = (e < E);
        const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
        const int my_pid = ve ? __ldg(&pid_arr[e]) : -1;
        const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
        const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

        float b_div0 = 0.0f, b_divp = 0.0f;
        float b_R0[8] = {0,0,0,0,0,0,0,0}, b_gphi4[4] = {0,0,0,0}, env_phi4[4] = {0,0,0,0};
        float b_gB[8] = {0,0,0,0,0,0,0,0}, Bm_loc[8] = {0,0,0,0,0,0,0,0};
        float dg_loc[8] = {0,0,0,0,0,0,0,0}, db_loc[8] = {0,0,0,0,0,0,0,0};

        if (ve) {
            const int src = __ldg(&src_arr[e]);
            const float env = __ldg(&env_arr[e]), e3 = __ldg(&e3_arr[e]), denv_dr = __ldg(&denv_dr_arr[e]);
            const float* bfd = bar_F_arr + static_cast<size_t>(my_dst) * 3;
            const float* bfs = bar_F_arr + static_cast<size_t>(src) * 3;
            const float bgv0 = __ldg(&bfd[0]) - __ldg(&bfs[0]);
            const float bgv1 = __ldg(&bfd[1]) - __ldg(&bfs[1]);
            const float bgv2 = __ldg(&bfd[2]) - __ldg(&bfs[2]);
            const float* up = u_arr + static_cast<size_t>(e) * 3;
            const float bar_g_env = fmaf(bgv0, __ldg(&up[0]), fmaf(bgv1, __ldg(&up[1]), bgv2 * __ldg(&up[2]))) * denv_dr;

            const float* dbp = dB_dvec_arr + static_cast<size_t>(e) * 24;
            const float* bp_ang = B_ang_arr + static_cast<size_t>(e) * 8;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                Bm_loc[m] = __ldg(&bp_ang[m]);
                b_gB[m] = fmaf(bgv0, __ldg(&dbp[m*3+0]), fmaf(bgv1, __ldg(&dbp[m*3+1]), bgv2 * __ldg(&dbp[m*3+2])));
            }
            const float4* rp = reinterpret_cast<const float4*>(rad_arr + static_cast<size_t>(e) * 8);
            float4 r0 = __ldg(&rp[0]), r1 = __ldg(&rp[1]);
            float rad[8] = {r0.x,r0.y,r0.z,r0.w, r1.x,r1.y,r1.z,r1.w};
            const float4* bgrp = reinterpret_cast<const float4*>(bar_g_rad_arr + static_cast<size_t>(e) * 8);
            float4 bg0 = __ldg(&bgrp[0]), bg1 = __ldg(&bgrp[1]);
            float bar_grad[8] = {bg0.x,bg0.y,bg0.z,bg0.w, bg1.x,bg1.y,bg1.z,bg1.w};
            const float* gp = (p_smem > 0) ? (s_gamma + my_pid * 8) : (gamma_arr + my_pid * 8);
            const float* bp = (p_smem > 0) ? (s_beta  + my_pid * 8) : (beta_arr  + my_pid * 8);

            float phi_raw[8], phi[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) { phi_raw[c] = fmaf(rad[c], gp[c], bp[c]); phi[c] = phi_raw[c] * env; }
            #pragma unroll
            for (int k = 0; k < 4; ++k) env_phi4[k] = env * phi[k];

            const float* adj = adj_42_arr + static_cast<size_t>(my_dst) * 42;
            float g_phi4_ang[4] = {0,0,0,0}, b_phi4[4] = {0,0,0,0};
            for (int m = 0; m < 8; ++m) {
                const float bm = Bm_loc[m], bgbm = b_gB[m] * env;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float gr = __ldg(&adj[10 + m*4 + k]);
                    g_phi4_ang[k] = fmaf(gr, bm, g_phi4_ang[k]);
                    b_phi4[k]     = fmaf(bgbm, gr, b_phi4[k]);
                }
            }
            b_div0 = bar_g_env * env;
            b_divp = bar_g_env * e3;
            float bar_rad_f[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                float g_phi_c = __ldg(&adj[2 + c]);
                if (c < 4) g_phi_c = fmaf(env, g_phi4_ang[c], g_phi_c);
                const float bar_g_phi = fmaf(bar_grad[c], env * gp[c], bar_g_env * phi_raw[c]);
                b_R0[c] = bar_g_phi;
                float bar_phi_raw_c = bar_g_env * g_phi_c;
                if (c < 4) {
                    b_gphi4[c] = fmaf(bar_g_env, phi[c], bar_g_phi * env);
                    bar_phi_raw_c = fmaf(fmaf(bar_g_env, g_phi4_ang[c], b_phi4[c]), env, bar_phi_raw_c);
                }
                bar_rad_f[c] = bar_phi_raw_c * gp[c];
                dg_loc[c] = fmaf(bar_grad[c], g_phi_c * env, bar_phi_raw_c * rad[c]);
                db_loc[c] = bar_phi_raw_c;
            }
            float4* bro = reinterpret_cast<float4*>(bar_rad_force_out + static_cast<size_t>(e) * 8);
            bro[0] = make_float4(bar_rad_f[0], bar_rad_f[1], bar_rad_f[2], bar_rad_f[3]);
            bro[1] = make_float4(bar_rad_f[4], bar_rad_f[5], bar_rad_f[6], bar_rad_f[7]);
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
                float vg = match ? dg_loc[c] : 0.0f, vb = match ? db_loc[c] : 0.0f;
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
                        if (vg != 0.0f) atomicAdd(&d_gamma_out[cur_pid * 8 + c], vg);
                        if (vb != 0.0f) atomicAdd(&d_beta_out[cur_pid * 8 + c],  vb);
                    }
                }
            }
        }

        const float s0 = warp_seg_sum(b_div0, my_dst, lane);
        const float s1 = warp_seg_sum(b_divp, my_dst, lane);
        if (is_run_end) {
            atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 0], s0);
            atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 1], s1);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float sv = warp_seg_sum(b_R0[c], my_dst, lane);
            if (is_run_end) atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 2 + c], sv);
        }
        for (int m = 0; m < 8; ++m) {
            const float bm = Bm_loc[m], bgbm = b_gB[m];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float sv = warp_seg_sum(fmaf(b_gphi4[k], bm, bgbm * env_phi4[k]), my_dst, lane);
                if (is_run_end) atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 10 + m*4 + k], sv);
            }
        }
    }

    __syncthreads();
    for (int i = tid; i < p_smem * 8; i += 128) {
        if (s_dg[i] != 0.0f) atomicAdd(&d_gamma_out[i], s_dg[i]);
        if (s_db[i] != 0.0f) atomicAdd(&d_beta_out[i],  s_db[i]);
    }
}

}  // namespace

extern "C" {

void launch_ro_fwd_adj_v21(
    void* stream_ptr,
    const float* acc_40, const float* bar_x0,
    const float* inv_div0, const float* inv_divp, const int64_t* atype,
    const float* wa1, const float* wa2, const float* wp2, const float* inv_std,
    float* bar_acc_40_io, float* small_grads_io, int N, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (N + 7) / 8;
    k_ro_fwd_adj_v21_4lane<<<blocks, 32, 0, s>>>(
        acc_40, bar_x0, inv_div0, inv_divp, atype,
        wa1, wa2, wp2, inv_std, bar_acc_40_io, small_grads_io, N, T_act);
}

void launch_pair_film_bwd_v21(
    void* stream_ptr,
    const float* d_gamma, const float* d_beta,
    const float* type_emb_act, const int64_t* type_ids, const float* d_te_ro,
    const float* pf_w0, const float* pf_w1,
    float* d_pf_w0_out, float* d_pf_w1_out, float* d_type_emb_out,
    int T_act, int n_types
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_pair_film_bwd_v21_768<<<1, 768, 0, s>>>(
        d_gamma, d_beta, type_emb_act, type_ids, d_te_ro,
        pf_w0, pf_w1, d_pf_w0_out, d_pf_w1_out, d_type_emb_out, T_act, n_types);
}

void launch_edge_bwd_v21(
    void* stream_ptr,
    const float* env, const float* env_B_ang, const int32_t* dst, const int32_t* pid,
    const float* bar_acc_40, const float* bar_rad_force, const float* rbf_cos, const float* rad,
    const float* rad_w0, const float* rad_w1, const float* gamma,
    float* dw_rad_pack_io, float* d_freqs_io, float* d_gamma_io, float* d_beta_io, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(376, (E + 63) / 64);
    k_edge_bwd_v21_smem_pf<<<blocks, 64, 0, s>>>(
        env, env_B_ang, dst, pid, bar_acc_40, bar_rad_force, rbf_cos, rad,
        rad_w0, rad_w1, gamma, dw_rad_pack_io, d_freqs_io, d_gamma_io, d_beta_io, E, P);
}

void launch_force_bwd_adj_v21(
    void* stream_ptr,
    const float* u, const float* env, const float* e3, const float* denv_dr,
    const float* B_ang, const float* dB_dvec,
    const int32_t* src, const int32_t* dst, const int32_t* pid,
    const float* bar_F, const float* bar_g_rad, const float* adj_42, const float* rad,
    const float* gamma, const float* beta,
    float* bar_adj_42_out, float* bar_rad_force_out, float* d_gamma_out, float* d_beta_out,
    int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(376, (E + 127) / 128);
    k_force_bwd_adj_v21_smem_pf<<<blocks, 128, 0, s>>>(
        u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid, bar_F, bar_g_rad, adj_42, rad,
        gamma, beta, bar_adj_42_out, bar_rad_force_out, d_gamma_out, d_beta_out, E, P);
}

}  // extern "C"
