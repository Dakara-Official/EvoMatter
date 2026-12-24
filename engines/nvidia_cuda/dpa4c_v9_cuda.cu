// EvoMatter Swarm A v9: Native CUDA C++ (sm_120 / sm_90 / sm_80) 2-Kernel Zero-Atomic DPA4C Engine
// + Single-Launch All-17-Param Fused Adam + ZeroGrad Kernel.
//
// Diagnosed by Flame-Chase / SOL-Roofline on NVIDIA RTX PRO 6000 Blackwell (Iteration 1 -> Iteration 2):
//   - Iteration 1 (v8 Triton Hermite Spline) ran in 0.625 ms (A08-S_256) / 0.597 ms (OddN_13), revealing
//     ~550 us (88% of wall time!) was spent in ~65 tiny PyTorch kernels in `_readout_fitting_fwd_bwd_analytic`
//     and `_pair_film_active`.
//   - Iteration 2 (v9 Native CUDA 2-Kernel Zero-Atomic):
//       K1 (`k1_dpa4c_fwd_readout_bwd_atom`, grid=N, block=96 = 3 warps matching FittingNet width H=96):
//           CSR neighbor loop -> 1D Cubic Hermite Spline (M=512, 64 KiB L1/L2) -> Pair-FiLM -> B0..B7 ->
//           block-level shared-memory reduction (ZERO atomics, ZERO HBM acc42!) -> Readout Fwd ->
//           96-wide parallel 4-layer SiLU ResNet FittingNet Fwd + Bwd (coalesced L2 weights) ->
//           Readout Bwd -> writes adj42[N, 42] + FP64 per-atom energy y_out[N].
//       K2 (`k2_dpa4c_bwd_forces_zero_atomic`, grid=N, block=96):
//           CSR neighbor loop evaluating spline ONCE per pair (i,j) and applying Newton's 3rd law
//           F[i] = sum_j (g_vec(i<-j, +u) - g_vec(j<-i, -u)) with ZERO atomics -> bit-exact dw_e0e1 == 0.0!
//       K3 (`k3_adam_fused17_cuda`):
//           Single-launch 17-parameter Adam + ZeroGrad (CUDAGraph-capturable, ~4 us on PRO 6000).
//
// 100% Weight-Agnostic across all 118 elements & arbitrary atom counts N (OddN_13..N=16,385);
// swapping Swarm B checkpoints only refreshes the 64 KiB spline + tiny weights (<3 ms, 0 recompiles).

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

__device__ __forceinline__ void eval_edge_pullback(
    const float* __restrict__ adj42,
    const float* __restrict__ gam,
    const float* __restrict__ bet,
    const float rad[8],
    const float drad_dr[8],
    float ux, float uy, float uz,
    float inv_r, float env, float denv_dr,
    float& gvx, float& gvy, float& gvz
) {
    float phi_raw[8], phi[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        phi_raw[c] = rad[c] * gam[c] + bet[c];
        phi[c] = phi_raw[c] * env;
    }

    const float snorm = ux * ux + uy * uy + uz * uz;
    const float B[8] = {
        ux,
        uy,
        uz,
        SQRT3 * ux * uy,
        SQRT3 * uy * uz,
        0.5f * (3.0f * uz * uz - snorm),
        SQRT3 * ux * uz,
        HALF_SQRT3 * (ux * ux - uy * uy)
    };

    float gp4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float gB[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float* gr = adj42 + (10 + m * 4);
        const float bm = B[m];
        gp4[0] += gr[0] * bm;
        gp4[1] += gr[1] * bm;
        gp4[2] += gr[2] * bm;
        gp4[3] += gr[3] * bm;
        gB[m] = (gr[0] * phi[0] + gr[1] * phi[1] + gr[2] * phi[2] + gr[3] * phi[3]) * env;
    }

    float sum_gphi_raw = 0.0f;
    float sum_grad_drad = 0.0f;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float gp = adj42[2 + c] + (c < 4 ? env * gp4[c] : 0.0f);
        sum_gphi_raw += gp * phi_raw[c];
        sum_grad_drad += gp * (env * gam[c]) * drad_dr[c];
    }

    const float e2 = env * env;
    const float g_env = sum_gphi_raw
        + (gp4[0] * phi[0] + gp4[1] * phi[1] + gp4[2] * phi[2] + gp4[3] * phi[3])
        + adj42[0] * env
        + adj42[1] * (e2 * env);

    const float g_r = sum_grad_drad + g_env * denv_dr;

    const float g_ux = gB[0] + SQRT3 * gB[3] * uy - gB[5] * ux + SQRT3 * gB[6] * uz + SQRT3 * gB[7] * ux;
    const float g_uy = gB[1] + SQRT3 * gB[3] * ux + SQRT3 * gB[4] * uz - gB[5] * uy - SQRT3 * gB[7] * uy;
    const float g_uz = gB[2] + SQRT3 * gB[4] * uy + 2.0f * gB[5] * uz + SQRT3 * gB[6] * ux;

    const float gu_dot_u = g_ux * ux + g_uy * uy + g_uz * uz;
    gvx = g_r * ux + (g_ux - gu_dot_u * ux) * inv_r;
    gvy = g_r * uy + (g_uy - gu_dot_u * uy) * inv_r;
    gvz = g_r * uz + (g_uz - gu_dot_u * uz) * inv_r;
}

}  // namespace

// =================================================================================================
// KERNEL 1: Atom-Centric CSR Fused Forward + Readout + 96-wide ResNet FittingNet Fwd/Bwd + Readout Bwd
//   Grid: N blocks (1 block per atom i), Block: 96 threads (3 warps = exact FittingNet hidden dim!)
//   ZERO atomics, ZERO intermediate HBM acc42!
// =================================================================================================
__global__ __launch_bounds__(96, 8)
void k1_dpa4c_fwd_readout_bwd_atom(
    const float* __restrict__ coords,      // [N, 3]
    const int32_t* __restrict__ atype,     // [N]
    const int32_t* __restrict__ row_ptr,   // [N + 1]
    const int32_t* __restrict__ nbr_j,     // [E]
    const float* __restrict__ nbr_sh,      // [E, 3]
    const float* __restrict__ spline_tbl,  // [M_BINS, 4, 8]
    const float* __restrict__ gamma_tbl,   // [T_act * T_act, 8]
    const float* __restrict__ beta_tbl,    // [T_act * T_act, 8]
    const float* __restrict__ type_emb,    // [T_act, 8]
    const float* __restrict__ A1_ptr,      // [4, 4]
    const float* __restrict__ A2_ptr,      // [4, 4]
    const float* __restrict__ wp2_ptr,     // [4, 2]
    const float* __restrict__ mean_ptr,    // [70]
    const float* __restrict__ inv_std_ptr, // [70]
    const float* __restrict__ fit_w0,      // [70, 96]
    const float* __restrict__ fit_b0,      // [96]
    const float* __restrict__ fit_w1,      // [96, 96]
    const float* __restrict__ fit_b1,      // [96]
    const float* __restrict__ fit_w2,      // [96, 96]
    const float* __restrict__ fit_b2,      // [96]
    const float* __restrict__ fit_w3,      // [96]
    const float fit_b3,
    const float* __restrict__ fit_w2_T,    // [96, 96]
    const float* __restrict__ fit_w1_T,    // [96, 96]
    const float* __restrict__ fit_w0_T,    // [96, 70]
    const double* __restrict__ bias_f64,   // [T_act]
    float* __restrict__ adj42_out,         // [N, 42]
    double* __restrict__ y_out,            // [N]
    const int32_t N,
    const int32_t T_act,
    const int32_t M_BINS
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;  // 0..95
    const int warp_id = tid >> 5; // 0..2
    const int lane_id = tid & 31;

    __shared__ float s_warp_acc[3][42];
    __shared__ float s_acc[42];
    __shared__ float s_x0[70];
    __shared__ float s_gD[70];
    __shared__ float s_act0[96];
    __shared__ float s_act1[96];
    __shared__ double s_warp_y[3];

    // Saved readout intermediates for Phase 4 (Readout Bwd in Thread 0)
    __shared__ float s_inv_div0, s_inv_divp;
    __shared__ float s_M0[8];
    __shared__ float s_M1[3][4];
    __shared__ float s_M2[5][4];
    __shared__ float s_V[3][4];
    __shared__ float s_T2[5][4];
    __shared__ float s_p[5], s_q[5];
    __shared__ float s_Q0[3][3], s_Q1[3][3];
    __shared__ float s_u0[3][4], s_u1[3][4];
    __shared__ float s_hpp[5], s_hqq[5];

    const int ti = atype[i];
    const float xi = coords[i * 3 + 0];
    const float yi = coords[i * 3 + 1];
    const float zi = coords[i * 3 + 2];

    const int e_start = row_ptr[i];
    const int e_end = row_ptr[i + 1];
    const float H_STEP = RCUT / static_cast<float>(M_BINS);
    const float INV_H = static_cast<float>(M_BINS) * INV_RCUT;

    // ---- Phase 1: Parallel CSR neighbor pass (ZERO atomics) ----
    float acc[42];
    #pragma unroll
    for (int k = 0; k < 42; ++k) acc[k] = 0.0f;

    for (int e = e_start + tid; e < e_end; e += 96) {
        const int j = nbr_j[e];
        const float vx = coords[j * 3 + 0] + nbr_sh[e * 3 + 0] - xi;
        const float vy = coords[j * 3 + 1] + nbr_sh[e * 3 + 1] - yi;
        const float vz = coords[j * 3 + 2] + nbr_sh[e * 3 + 2] - zi;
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

        const float* sp = spline_tbl + b_idx * 32;
        const int tj = atype[j];
        const int pid = ti * T_act + tj;
        const float* gam = gamma_tbl + pid * 8;
        const float* bet = beta_tbl + pid * 8;

        float phi[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float rad_c = ((sp[24 + c] * u_sp + sp[16 + c]) * u_sp + sp[8 + c]) * u_sp + sp[c];
            phi[c] = (rad_c * gam[c] + bet[c]) * env;
            acc[2 + c] += phi[c];
        }

        const float snorm = ux * ux + uy * uy + uz * uz;
        const float B[8] = {
            ux,
            uy,
            uz,
            SQRT3 * ux * uy,
            SQRT3 * uy * uz,
            0.5f * (3.0f * uz * uz - snorm),
            SQRT3 * ux * uz,
            HALF_SQRT3 * (ux * ux - uy * uy)
        };
        const float p0 = phi[0] * env;
        const float p1 = phi[1] * env;
        const float p2 = phi[2] * env;
        const float p3 = phi[3] * env;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float bm = B[m];
            acc[10 + m * 4 + 0] += bm * p0;
            acc[10 + m * 4 + 1] += bm * p1;
            acc[10 + m * 4 + 2] += bm * p2;
            acc[10 + m * 4 + 3] += bm * p3;
        }
    }

    // Block reduce acc[42] across 3 warps -> s_acc[42]
    #pragma unroll
    for (int k = 0; k < 42; ++k) {
        const float wsum = warp_sum_f32(acc[k]);
        if (lane_id == 0) s_warp_acc[warp_id][k] = wsum;
    }
    __syncthreads();
    if (tid < 42) {
        s_acc[tid] = s_warp_acc[0][tid] + s_warp_acc[1][tid] + s_warp_acc[2][tid];
    }
    __syncthreads();

    // ---- Phase 2: Readout Forward (Thread 0, ~800 FLOPs in SRAM/regs) ----
    if (tid == 0) {
        const float div0 = sqrtf(s_acc[0] + 0.25f);
        const float divp = sqrtf(s_acc[1] + 0.25f);
        const float inv_div0 = 1.0f / div0;
        const float inv_divp = 1.0f / divp;
        s_inv_div0 = inv_div0; s_inv_divp = inv_divp;

        float D[70];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float m0 = s_acc[2 + c] * inv_div0;
            s_M0[c] = m0;
            D[c] = m0;
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_M1[r][c] = s_acc[10 + r * 4 + c] * inv_divp;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_M2[r][c] = s_acc[10 + (r + 3) * 4 + c] * inv_divp;
            }
        }

        // V = M1 @ A1, T2 = M2 @ A2
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sum += s_M1[r][k] * A1_ptr[k * 4 + c];
                s_V[r][c] = sum;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float sum = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) sum += s_M2[r][k] * A2_ptr[k * 4 + c];
                s_T2[r][c] = sum;
            }
        }

        // p, q = T2 @ wp2
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            float sp0 = 0.0f, sq0 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                sp0 += s_T2[r][k] * wp2_ptr[k * 2 + 0];
                sq0 += s_T2[r][k] * wp2_ptr[k * 2 + 1];
            }
            s_p[r] = sp0;
            s_q[r] = sq0;
        }

        // G1[10], G2[10] (upper triangle of V^T V and T2^T T2)
        int t_idx = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a; b < 4; ++b) {
                const float sc = (a == b) ? 1.0f : SQRT2;
                float g1 = 0.0f, g2 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 3; ++r) g1 += s_V[r][a] * s_V[r][b];
                #pragma unroll
                for (int r = 0; r < 5; ++r) g2 += s_T2[r][a] * s_T2[r][b];
                D[8 + t_idx] = g1 * sc;
                D[18 + t_idx] = g2 * sc;
                ++t_idx;
            }
        }

        // Q0, Q1 & u0 = Q0 @ V, u1 = Q1 @ V
        stf_from_packed(s_p, s_Q0);
        stf_from_packed(s_q, s_Q1);
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                s_u0[r][c] = s_Q0[r][0] * s_V[0][c] + s_Q0[r][1] * s_V[1][c] + s_Q0[r][2] * s_V[2][c];
                s_u1[r][c] = s_Q1[r][0] * s_V[0][c] + s_Q1[r][1] * s_V[1][c] + s_Q1[r][2] * s_V[2][c];
            }
        }

        // B112[20] interleaved: [b0[0], b1[0], ..., b0[9], b1[9]]
        t_idx = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a; b < 4; ++b) {
                const float sc = (a == b) ? C112 : C112_S2;
                float b0 = 0.0f, b1 = 0.0f;
                #pragma unroll
                for (int r = 0; r < 3; ++r) {
                    b0 += s_V[r][a] * s_u0[r][b];
                    b1 += s_V[r][a] * s_u1[r][b];
                }
                D[28 + 2 * t_idx + 0] = b0 * sc;
                D[28 + 2 * t_idx + 1] = b1 * sc;
                ++t_idx;
            }
        }

        // B222[4]
        b222_h(s_p, s_p, s_hpp);
        b222_h(s_q, s_q, s_hqq);
        float b222_0 = 0.0f, b222_1 = 0.0f, b222_2 = 0.0f, b222_3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            b222_0 += s_hpp[k] * s_p[k];
            b222_1 += s_hpp[k] * s_q[k];
            b222_2 += s_hqq[k] * s_p[k];
            b222_3 += s_hqq[k] * s_q[k];
        }
        D[48] = b222_0;
        D[49] = SQRT3 * b222_1;
        D[50] = SQRT3 * b222_2;
        D[51] = b222_3;

        // quart[8]: q0_norm[4], q1_norm[4]
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            D[52 + c] = s_u0[0][c] * s_u0[0][c] + s_u0[1][c] * s_u0[1][c] + s_u0[2][c] * s_u0[2][c];
            D[56 + c] = s_u1[0][c] * s_u1[0][c] + s_u1[1][c] * s_u1[1][c] + s_u1[2][c] * s_u1[2][c];
        }
        D[60] = div0;
        D[61] = divp;
        const float* te = type_emb + ti * 8;
        #pragma unroll
        for (int c = 0; c < 8; ++c) D[62 + c] = te[c];

        #pragma unroll
        for (int k = 0; k < 70; ++k) s_x0[k] = (D[k] - mean_ptr[k]) * inv_std_ptr[k];
    }
    __syncthreads();

    // ---- Phase 3: 96-wide Coalesced 4-Layer SiLU ResNet FittingNet Forward + Backward ----
    // Uses ping-pong shared buffers (s_act0 / s_act1) with strict barriers -> zero WAR race!
    float z0 = fit_b0[tid];
    #pragma unroll 7
    for (int k = 0; k < 70; ++k) z0 = fmaf(s_x0[k], fit_w0[k * 96 + tid], z0);
    const float s0 = 1.0f / (1.0f + expf(-z0));
    const float h0 = z0 * s0;
    s_act0[tid] = h0;
    __syncthreads();

    float z1 = fit_b1[tid];
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) z1 = fmaf(s_act0[k], fit_w1[k * 96 + tid], z1);
    const float s1 = 1.0f / (1.0f + expf(-z1));
    const float h1 = z1 * s1 + h0;
    s_act1[tid] = h1;
    __syncthreads();

    float z2 = fit_b2[tid];
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) z2 = fmaf(s_act1[k], fit_w2[k * 96 + tid], z2);
    const float s2 = 1.0f / (1.0f + expf(-z2));
    const float h2 = z2 * s2 + h1;

    // Exact FP64 per-atom energy reduction (always executed -> identical F path for eflag=0 & eflag=1!)
    const float w3_t = fit_w3[tid];
    const double y_part = static_cast<double>(h2 * w3_t);
    const double wy = warp_sum_f64(y_part);
    if (lane_id == 0) s_warp_y[warp_id] = wy;

    // Backward through FittingNet (ping-pong s_act0 -> s_act1 -> s_act0)
    const float g_h2 = w3_t;
    const float g_z2 = g_h2 * (s2 * (1.0f + z2 * (1.0f - s2)));
    s_act0[tid] = g_z2;
    __syncthreads();
    if (tid == 0) {
        y_out[i] = (s_warp_y[0] + s_warp_y[1] + s_warp_y[2]) + static_cast<double>(fit_b3) + bias_f64[ti];
    }

    float g_h1 = g_h2;
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) g_h1 = fmaf(s_act0[k], fit_w2_T[k * 96 + tid], g_h1);
    const float g_z1 = g_h1 * (s1 * (1.0f + z1 * (1.0f - s1)));
    s_act1[tid] = g_z1;
    __syncthreads();

    float g_h0 = g_h1;
    #pragma unroll 8
    for (int k = 0; k < 96; ++k) g_h0 = fmaf(s_act1[k], fit_w1_T[k * 96 + tid], g_h0);
    const float g_z0 = g_h0 * (s0 * (1.0f + z0 * (1.0f - s0)));
    s_act0[tid] = g_z0;
    __syncthreads();

    if (tid < 70) {
        float g_x0 = 0.0f;
        #pragma unroll 8
        for (int k = 0; k < 96; ++k) g_x0 = fmaf(s_act0[k], fit_w0_T[k * 70 + tid], g_x0);
        s_gD[tid] = g_x0 * inv_std_ptr[tid];
    }
    __syncthreads();

    // ---- Phase 4: Readout Backward (Thread 0) -> adj42_out[i, 0..41] ----
    if (tid == 0) {
        float g_u0[3][4], g_u1[3][4];
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                g_u0[r][c] = 2.0f * s_u0[r][c] * s_gD[52 + c];
                g_u1[r][c] = 2.0f * s_u1[r][c] * s_gD[56 + c];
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
                    gv  += s_u0[r][k] * S_b0[k][c] + s_u1[r][k] * S_b1[k][c];
                    du0 += s_V[r][k] * S_b0[k][c];
                    du1 += s_V[r][k] * S_b1[k][c];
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
                    q0 += g_u0[a][c] * s_V[b][c];
                    q1 += g_u1[a][c] * s_V[b][c];
                }
                g_Q0[a][b] = q0;
                g_Q1[a][b] = q1;
            }
        }
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                g_V[r][c] += (s_Q0[r][0] * g_u0[0][c] + s_Q0[r][1] * g_u0[1][c] + s_Q0[r][2] * g_u0[2][c])
                           + (s_Q1[r][0] * g_u1[0][c] + s_Q1[r][1] * g_u1[1][c] + s_Q1[r][2] * g_u1[2][c]);
            }
        }

        float g_p[5], g_q[5], hpq[5];
        stf_adjoint(g_Q0, g_p);
        stf_adjoint(g_Q1, g_q);
        b222_h(s_p, s_q, hpq);
        const float gb0 = s_gD[48], gb1 = s_gD[49], gb2 = s_gD[50], gb3 = s_gD[51];
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            g_p[k] += (3.0f * gb0) * s_hpp[k] + (2.0f * SQRT3 * gb1) * hpq[k] + (SQRT3 * gb2) * s_hqq[k];
            g_q[k] += (SQRT3 * gb1) * s_hpp[k] + (2.0f * SQRT3 * gb2) * hpq[k] + (3.0f * gb3) * s_hqq[k];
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
                for (int k = 0; k < 4; ++k) sum += s_V[r][k] * S_g1[k][c];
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
                for (int k = 0; k < 4; ++k) sum += s_T2[r][k] * S_g2[k][c];
                g_T2[r][c] = 2.0f * sum + g_p[r] * wp2_ptr[c * 2 + 0] + g_q[r] * wp2_ptr[c * 2 + 1];
            }
        }

        float* adj = adj42_out + i * 42;
        const float inv_d0 = s_inv_div0;
        const float inv_dp = s_inv_divp;

        float dot_m0 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float gm0 = s_gD[c];
            dot_m0 += gm0 * s_M0[c];
            adj[2 + c] = gm0 * inv_d0;
        }
        const float g_div0 = s_gD[60] - dot_m0 * inv_d0;
        adj[0] = g_div0 * inv_d0;

        float dot_mang = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) gm1 += g_V[r][k] * A1_ptr[c * 4 + k];
                dot_mang += gm1 * s_M1[r][c];
                adj[10 + r * 4 + c] = gm1 * inv_dp;
            }
        }
        #pragma unroll
        for (int r = 0; r < 5; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float gm2 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) gm2 += g_T2[r][k] * A2_ptr[c * 4 + k];
                dot_mang += gm2 * s_M2[r][c];
                adj[10 + (r + 3) * 4 + c] = gm2 * inv_dp;
            }
        }
        const float g_divp = s_gD[61] - dot_mang * inv_dp;
        adj[1] = 2.0f * g_divp * inv_dp;
    }
}

// =================================================================================================
// KERNEL 2: Zero-Atomic Newton 3rd-Law CSR Force Kernel
//   Grid: N blocks (1 block per atom i), Block: 96 threads
//   Evaluates spline ONCE per pair (i, j) and sums (g_vec(i<-j, +u) - g_vec(j<-i, -u)) -> F_out[i]!
//   ZERO atomics -> strict bit-exact dw_e0e1 == 0.0 across all runs & CUDAGraph replays!
// =================================================================================================
__global__ __launch_bounds__(96, 8)
void k2_dpa4c_bwd_forces_zero_atomic(
    const float* __restrict__ coords,      // [N, 3]
    const int32_t* __restrict__ atype,     // [N]
    const int32_t* __restrict__ row_ptr,   // [N + 1]
    const int32_t* __restrict__ nbr_j,     // [E]
    const float* __restrict__ nbr_sh,      // [E, 3]
    const float* __restrict__ spline_tbl,  // [M_BINS, 4, 8]
    const float* __restrict__ gamma_tbl,   // [T_act * T_act, 8]
    const float* __restrict__ beta_tbl,    // [T_act * T_act, 8]
    const float* __restrict__ adj42_in,    // [N, 42]
    float* __restrict__ F_out,             // [N, 3]
    const int32_t N,
    const int32_t T_act,
    const int32_t M_BINS
) {
    const int i = blockIdx.x;
    if (i >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    __shared__ float s_adj_i[42];
    __shared__ float s_warp_f[3][3];

    if (tid < 42) s_adj_i[tid] = adj42_in[i * 42 + tid];
    __syncthreads();

    const int ti = atype[i];
    const float xi = coords[i * 3 + 0];
    const float yi = coords[i * 3 + 1];
    const float zi = coords[i * 3 + 2];
    const int e_start = row_ptr[i];
    const int e_end = row_ptr[i + 1];
    const float H_STEP = RCUT / static_cast<float>(M_BINS);
    const float INV_H = static_cast<float>(M_BINS) * INV_RCUT;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int e = e_start + tid; e < e_end; e += 96) {
        const int j = nbr_j[e];
        const float vx = coords[j * 3 + 0] + nbr_sh[e * 3 + 0] - xi;
        const float vy = coords[j * 3 + 1] + nbr_sh[e * 3 + 1] - yi;
        const float vz = coords[j * 3 + 2] + nbr_sh[e * 3 + 2] - zi;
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

        int b_idx = static_cast<int>(floorf(r * INV_H));
        b_idx = max(0, min(b_idx, M_BINS - 1));
        const float u_sp = (r - static_cast<float>(b_idx) * H_STEP) * INV_H;

        const float* sp = spline_tbl + b_idx * 32;
        float rad[8], drad_dr[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float c0 = sp[c], c1 = sp[8 + c], c2 = sp[16 + c], c3 = sp[24 + c];
            rad[c] = ((c3 * u_sp + c2) * u_sp + c1) * u_sp + c0;
            drad_dr[c] = ((3.0f * c3 * u_sp + 2.0f * c2) * u_sp + c1) * INV_H;
        }

        const int tj = atype[j];
        const int pid_ij = ti * T_act + tj;
        const int pid_ji = tj * T_act + ti;

        float gx_ij, gy_ij, gz_ij;
        eval_edge_pullback(
            s_adj_i, gamma_tbl + pid_ij * 8, beta_tbl + pid_ij * 8,
            rad, drad_dr, ux, uy, uz, inv_r, env, denv_dr,
            gx_ij, gy_ij, gz_ij
        );

        float gx_ji, gy_ji, gz_ji;
        eval_edge_pullback(
            adj42_in + j * 42, gamma_tbl + pid_ji * 8, beta_tbl + pid_ji * 8,
            rad, drad_dr, -ux, -uy, -uz, inv_r, env, denv_dr,
            gx_ji, gy_ji, gz_ji
        );

        fx += (gx_ij - gx_ji);
        fy += (gy_ij - gy_ji);
        fz += (gz_ij - gz_ji);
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
        F_out[i * 3 + 0] = s_warp_f[0][0] + s_warp_f[1][0] + s_warp_f[2][0];
        F_out[i * 3 + 1] = s_warp_f[0][1] + s_warp_f[1][1] + s_warp_f[2][1];
        F_out[i * 3 + 2] = s_warp_f[0][2] + s_warp_f[1][2] + s_warp_f[2][2];
    }
}

// =================================================================================================
// KERNEL 3: Single-Launch All-17-Param Fused Adam + ZeroGrad + In-Kernel Step Counter
//   100% CUDAGraph-capturable with standard PyTorch leaf tensors (`p.grad` pre-allocated).
//   Grid: n_params blocks (17), Block: 256 threads -> updates all ~26k params in ~4 us!
// =================================================================================================
__global__ void k3_adam_fused17_cuda(
    const uint64_t* __restrict__ p_ptrs,
    const uint64_t* __restrict__ g_ptrs,
    const uint64_t* __restrict__ m_ptrs,
    const uint64_t* __restrict__ v_ptrs,
    const int32_t* __restrict__ sizes,
    int32_t* __restrict__ step_buf,
    const float lr,
    const float beta1,
    const float beta2,
    const float eps,
    const int32_t n_params
) {
    const int pid = blockIdx.x;
    if (pid >= n_params) return;

    const int step = step_buf[0] + 1;
    const float bc1 = 1.0f - powf(beta1, static_cast<float>(step));
    const float bc2 = 1.0f - powf(beta2, static_cast<float>(step));
    const float lr_bc1 = lr / bc1;
    const float inv_s_bc2 = rsqrtf(bc2);

    float* p = reinterpret_cast<float*>(static_cast<uintptr_t>(p_ptrs[pid]));
    float* g = reinterpret_cast<float*>(static_cast<uintptr_t>(g_ptrs[pid]));
    float* m = reinterpret_cast<float*>(static_cast<uintptr_t>(m_ptrs[pid]));
    float* v = reinterpret_cast<float*>(static_cast<uintptr_t>(v_ptrs[pid]));
    const int sz = sizes[pid];

    for (int idx = threadIdx.x; idx < sz; idx += blockDim.x) {
        const float gi = g[idx];
        const float mi = beta1 * m[idx] + (1.0f - beta1) * gi;
        const float vi = beta2 * v[idx] + (1.0f - beta2) * gi * gi;
        m[idx] = mi;
        v[idx] = vi;
        p[idx] -= lr_bc1 * (mi / (sqrtf(vi) * inv_s_bc2 + eps));
        g[idx] = 0.0f;
    }
}

__global__ void k3_adam_inc_step(int32_t* __restrict__ step_buf) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        step_buf[0] += 1;
    }
}

// =================================================================================================
// KERNELS 4 & 5: Fused BAOAB Langevin / Velocity-Verlet MD Integrator (100% CUDAGraph-capturable!)
//   Eliminates all 9 per-step Python/PyTorch integrator ops around K1+K2 -> full fused MD CUDAGraph!
// =================================================================================================
__global__ void k4_md_baoab_pre(
    float* __restrict__ coords,           // [N, 3]
    float* __restrict__ vel,              // [N, 3]
    const float* __restrict__ forces,     // [N, 3]
    const float* __restrict__ inv_mass,   // [N] (FORCE_TO_ACCEL / m)
    const float* __restrict__ noise_scale,// [N] (c2 * sigma_v)
    const float* __restrict__ noise_slab, // [slab_len, N, 3]
    const int32_t* __restrict__ step_buf, // [1] step counter inside slab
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

__global__ void k5_md_baoab_post(
    float* __restrict__ vel,              // [N, 3]
    const float* __restrict__ forces,     // [N, 3]
    const float* __restrict__ inv_mass,   // [N]
    int32_t* __restrict__ step_buf,       // [1]
    const float half_dt,
    const int32_t N
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N * 3;
    if (idx < total) {
        const int atom = idx / 3;
        vel[idx] += half_dt * (forces[idx] * inv_mass[atom]);
    }
    if (idx == 0) {
        step_buf[0] += 1;
    }
}

extern "C" {

int launch_dpa4c_v9_cuda(
    const void* coords,
    const void* atype,
    const void* row_ptr,
    const void* nbr_j,
    const void* nbr_sh,
    const void* spline_tbl,
    const void* gamma_tbl,
    const void* beta_tbl,
    const void* type_emb,
    const void* A1_ptr,
    const void* A2_ptr,
    const void* wp2_ptr,
    const void* mean_ptr,
    const void* inv_std_ptr,
    const void* fit_w0,
    const void* fit_b0,
    const void* fit_w1,
    const void* fit_b1,
    const void* fit_w2,
    const void* fit_b2,
    const void* fit_w3,
    float fit_b3,
    const void* fit_w2_T,
    const void* fit_w1_T,
    const void* fit_w0_T,
    const void* bias_f64,
    void* adj42_out,
    void* y_out,
    void* F_out,
    int32_t N,
    int32_t T_act,
    int32_t M_BINS,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(N), 1, 1);
    dim3 block(96, 1, 1);

    k1_dpa4c_fwd_readout_bwd_atom<<<grid, block, 0, stream>>>(
        static_cast<const float*>(coords),
        static_cast<const int32_t*>(atype),
        static_cast<const int32_t*>(row_ptr),
        static_cast<const int32_t*>(nbr_j),
        static_cast<const float*>(nbr_sh),
        static_cast<const float*>(spline_tbl),
        static_cast<const float*>(gamma_tbl),
        static_cast<const float*>(beta_tbl),
        static_cast<const float*>(type_emb),
        static_cast<const float*>(A1_ptr),
        static_cast<const float*>(A2_ptr),
        static_cast<const float*>(wp2_ptr),
        static_cast<const float*>(mean_ptr),
        static_cast<const float*>(inv_std_ptr),
        static_cast<const float*>(fit_w0),
        static_cast<const float*>(fit_b0),
        static_cast<const float*>(fit_w1),
        static_cast<const float*>(fit_b1),
        static_cast<const float*>(fit_w2),
        static_cast<const float*>(fit_b2),
        static_cast<const float*>(fit_w3),
        fit_b3,
        static_cast<const float*>(fit_w2_T),
        static_cast<const float*>(fit_w1_T),
        static_cast<const float*>(fit_w0_T),
        static_cast<const double*>(bias_f64),
        static_cast<float*>(adj42_out),
        static_cast<double*>(y_out),
        N, T_act, M_BINS
    );

    k2_dpa4c_bwd_forces_zero_atomic<<<grid, block, 0, stream>>>(
        static_cast<const float*>(coords),
        static_cast<const int32_t*>(atype),
        static_cast<const int32_t*>(row_ptr),
        static_cast<const int32_t*>(nbr_j),
        static_cast<const float*>(nbr_sh),
        static_cast<const float*>(spline_tbl),
        static_cast<const float*>(gamma_tbl),
        static_cast<const float*>(beta_tbl),
        static_cast<const float*>(adj42_out),
        static_cast<float*>(F_out),
        N, T_act, M_BINS
    );

    return static_cast<int>(cudaGetLastError());
}

int launch_adam_fused17_cuda(
    const void* p_ptrs,
    const void* g_ptrs,
    const void* m_ptrs,
    const void* v_ptrs,
    const void* sizes,
    void* step_buf,
    float lr,
    float beta1,
    float beta2,
    float eps,
    int32_t n_params,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    k3_adam_fused17_cuda<<<static_cast<unsigned int>(n_params), 256, 0, stream>>>(
        static_cast<const uint64_t*>(p_ptrs),
        static_cast<const uint64_t*>(g_ptrs),
        static_cast<const uint64_t*>(m_ptrs),
        static_cast<const uint64_t*>(v_ptrs),
        static_cast<const int32_t*>(sizes),
        static_cast<int32_t*>(step_buf),
        lr, beta1, beta2, eps, n_params
    );
    k3_adam_inc_step<<<1, 1, 0, stream>>>(static_cast<int32_t*>(step_buf));
    return static_cast<int>(cudaGetLastError());
}

int launch_md_baoab_pre_cuda(
    void* coords,
    void* vel,
    const void* forces,
    const void* inv_mass,
    const void* noise_scale,
    const void* noise_slab,
    const void* step_buf,
    float half_dt,
    float c1,
    int32_t is_nvt,
    int32_t slab_len,
    int32_t N,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int total = N * 3;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    k4_md_baoab_pre<<<blocks, threads, 0, stream>>>(
        static_cast<float*>(coords),
        static_cast<float*>(vel),
        static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass),
        static_cast<const float*>(noise_scale),
        static_cast<const float*>(noise_slab),
        static_cast<const int32_t*>(step_buf),
        half_dt, c1, is_nvt, slab_len, N
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_md_baoab_post_cuda(
    void* vel,
    const void* forces,
    const void* inv_mass,
    void* step_buf,
    float half_dt,
    int32_t N,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int total = N * 3;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    k5_md_baoab_post<<<blocks, threads, 0, stream>>>(
        static_cast<float*>(vel),
        static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass),
        static_cast<int32_t*>(step_buf),
        half_dt, N
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
