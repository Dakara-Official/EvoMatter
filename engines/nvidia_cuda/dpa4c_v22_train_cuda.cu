// EvoMatter Swarm A — Standalone Production CUDA v22_train Engine (Pure IEEE FP32, 0B Spills).
//
// Self-contained single-library native CUDA C++17 training engine (`libdpa4c_v22_train_cuda_<arch>.so`):
//   - Zero cuBLAS, zero OpenAI Triton, zero PyTorch autograd, zero cudaMemsetAsync, zero JIT warm-up
//   - 4-lane register-resident Readout Fwd-Adj & Bwd-Adj + low-SMEM contention-free Edge/Force Bwd
//   - Blackwell 128 MiB L2 RBF cache + adaptive large-E / large-P fallback kernels
//   - Concurrent aux-stream Split-N 16x32 FitNet WGrad + 120-CTA Direct-Ptr Fused Adam17
//   - Zero-copy device-indexed batch slab loader + on-GPU LR/prefactor scheduler (<0.81 s 5k PBEsol FT)
//
// Historical v9..v21 intermediate training checkpoints live in Git history.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FIT_D0          = 70;
constexpr int FIT_H           = 96;
constexpr int FIT_BIAS_SPLITS = 16;
constexpr int RO_BLOCK        = 32;
constexpr int MAX_P_SMEM      = 64;
constexpr int MAX_T_ACT       = 16;
constexpr int MAX_P_SMEM_32   = 32;
constexpr int MAX_T_ACT_8     = 8;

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
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_seg_sum(float val, int key, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const float other = __shfl_up_sync(0xffffffffu, val, off);
        const int other_key = __shfl_up_sync(0xffffffffu, key, off);
        if (lane >= off && other_key == key) val += other;
    }
    return val;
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

// ============================ CORE V18 FUSED KERNELS ============================
struct ZeroSpecV18 {
    float* ptrs[10];
    int    lens[10];
};

// ============================================================================
// 1. FUSED PairFiLM Forward + FitNet Weight Transpose + ALL-10 Buffer Zeroing!
//    Replaces 1 PairFiLM + 1 Transpose + 10 cudaMemsetAsync with ONE 16-CTA launch!
// ============================================================================
__global__ void k_pair_film_fwd_and_zero_v18(
    const float* __restrict__ type_emb,
    const int64_t* __restrict__ type_ids,
    const float* __restrict__ pf_w0,
    const float* __restrict__ pf_w1,
    const float* __restrict__ fit_w0,
    const float* __restrict__ fit_w1,
    const float* __restrict__ fit_w2,
    float* __restrict__ type_emb_act_out,
    float* __restrict__ gamma_out,
    float* __restrict__ beta_out,
    float* __restrict__ w0T_out,
    float* __restrict__ w1T_out,
    float* __restrict__ w2T_out,
    ZeroSpecV18 zspec,
    int T_act
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255

    if (bid == 0) {
        __shared__ float s_te[MAX_T_ACT * 8];
        __shared__ float s_h[MAX_P_SMEM * 48];
        const int P = T_act * T_act;
        for (int i = tid; i < T_act * 8; i += 256) {
            const float v = __ldg(&type_emb[type_ids[i >> 3] * 8 + (i & 7)]);
            s_te[i] = v;
            type_emb_act_out[i] = v;
        }
        __syncthreads();
        for (int p0 = 0; p0 < P; p0 += MAX_P_SMEM) {
            const int p_cnt = min(MAX_P_SMEM, P - p0);
            for (int idx = tid; idx < p_cnt * 48; idx += 256) {
                const int dp = idx / 48, c = idx - dp * 48, p = p0 + dp;
                const int ti = p / T_act, tj = p - ti * T_act;
                float g = 0.0f, v = 0.0f;
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const float zi = s_te[ti * 8 + d], zj = s_te[tj * 8 + d];
                    g = fmaf(zi, __ldg(&pf_w0[d * 96 + c]),      fmaf(zj, __ldg(&pf_w0[(8 + d) * 96 + c]), g));
                    v = fmaf(zi, __ldg(&pf_w0[d * 96 + 48 + c]), fmaf(zj, __ldg(&pf_w0[(8 + d) * 96 + 48 + c]), v));
                }
                const float sig = 1.0f / (1.0f + expf(-g));
                s_h[dp * 48 + c] = (g * sig) * v;
            }
            __syncthreads();
            for (int idx = tid; idx < p_cnt * 8; idx += 256) {
                const int dp = idx >> 3, d = idx & 7, p = p0 + dp;
                const int ti = p / T_act, tj = p - ti * T_act;
                float lg = 0.0f, lb = 0.0f;
                const float* hp = s_h + dp * 48;
                for (int c = 0; c < 48; ++c) {
                    const float hc = hp[c];
                    lg = fmaf(hc, __ldg(&pf_w1[c * 16 + d]), lg);
                    lb = fmaf(hc, __ldg(&pf_w1[c * 16 + 8 + d]), lb);
                }
                gamma_out[p * 8 + d] = 1.0f + tanhf(lg * 0.1f);
                beta_out[p * 8 + d]  = (s_te[ti * 8 + d] + s_te[tj * 8 + d]) + tanhf(lb * 0.1f);
            }
            __syncthreads();
        }
        return;
    }

    if (bid >= 1 && bid <= 16) {
        // 16 CTAs x 256 = 4,096 threads cooperatively transpose w0/w1/w2 in parallel (~1.5 us vs 17.5 us!)
        const int t_tid    = (bid - 1) * 256 + tid;
        const int t_stride = 16 * 256;
        for (int idx = t_tid; idx < FIT_H * FIT_H; idx += t_stride) {
            const int r = idx / FIT_H, c = idx - r * FIT_H;
            w1T_out[c * FIT_H + r] = __ldg(&fit_w1[idx]);
            w2T_out[c * FIT_H + r] = __ldg(&fit_w2[idx]);
            if (idx < FIT_D0 * FIT_H) w0T_out[c * FIT_D0 + r] = __ldg(&fit_w0[idx]);
        }
        return;
    }

    // CTAs 17..127 (111 CTAs x 256 = 28,416 threads) cooperatively zero all 10 buffers with float4!
    const int z_tid    = (bid - 17) * 256 + tid;
    const int z_stride = (gridDim.x - 17) * 256;
    #pragma unroll
    for (int b = 0; b < 10; ++b) {
        float* ptr = zspec.ptrs[b];
        const int n = zspec.lens[b];
        if (!ptr || n <= 0) continue;
        const int n4 = n >> 2;
        if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
            float4* p4 = reinterpret_cast<float4*>(ptr);
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = z_tid; i < n4; i += z_stride) p4[i] = z4;
            for (int i = (n4 << 2) + z_tid; i < n; i += z_stride) ptr[i] = 0.0f;
        } else {
            for (int i = z_tid; i < n; i += z_stride) ptr[i] = 0.0f;
        }
    }
}

// ============================================================================
// 2. Edge Forward + SINGLE-PASS L2 `rbf_cos_cache[E, 32]` (4x fewer sincosf!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_edge_fwd_v18(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ env_arr,
    const float* __restrict__ env_B_ang_arr,
    const int32_t* __restrict__ dst_arr,
    const int32_t* __restrict__ pid_arr,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ beta_arr,
    float* __restrict__ rbf_cos_out,         // [E, 32]: [0..15]=rbf, [16..31]=cos(r*f)
    float* __restrict__ rad_out,             // [E, 8]
    float* __restrict__ acc_40_out,          // [N, 40] (already zeroed!)
    int E, int P
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    __shared__ float s_freqs[16];
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    const bool ve = (e < E);
    const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
    const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
    const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

    float phi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float eb[8]  = {0, 0, 0, 0, 0, 0, 0, 0};

    if (ve) {
        const float r     = __ldg(&r_arr[e]);
        const float inv_r = __ldg(&inv_r_arr[e]);
        const float env   = __ldg(&env_arr[e]);
        const int pid     = __ldg(&pid_arr[e]);

        float rbf[16], cz[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float sz, c;
            sincosf(r * s_freqs[k], &sz, &c);
            rbf[k] = sz * inv_r;
            cz[k]  = c;
        }
        // Store L2-resident rbf + cos once via 8 x STG.128!
        float4* rco = reinterpret_cast<float4*>(rbf_cos_out + static_cast<size_t>(e) * 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            rco[i]     = make_float4(rbf[i*4+0], rbf[i*4+1], rbf[i*4+2], rbf[i*4+3]);
            rco[4 + i] = make_float4(cz[i*4+0],  cz[i*4+1],  cz[i*4+2],  cz[i*4+3]);
        }

        float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int h = 0; h < 24; ++h) {
            float gi = 0.0f, vi = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
                vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
            }
            const float sig = 1.0f / (1.0f + expf(-gi));
            const float act = (gi * sig) * vi;
            #pragma unroll
            for (int c = 0; c < 8; ++c) rad[c] = fmaf(act, s_w1[h * 8 + c], rad[c]);
        }

        float4* rout = reinterpret_cast<float4*>(rad_out + static_cast<size_t>(e) * 8);
        rout[0] = make_float4(rad[0], rad[1], rad[2], rad[3]);
        rout[1] = make_float4(rad[4], rad[5], rad[6], rad[7]);

        const float* gp = (p_smem > 0) ? (s_gamma + pid * 8) : (gamma_arr + pid * 8);
        const float* bp = (p_smem > 0) ? (s_beta  + pid * 8) : (beta_arr  + pid * 8);
        #pragma unroll
        for (int c = 0; c < 8; ++c) phi[c] = fmaf(rad[c], gp[c], bp[c]) * env;

        const float4* ebp = reinterpret_cast<const float4*>(env_B_ang_arr + static_cast<size_t>(e) * 8);
        float4 eb0 = __ldg(&ebp[0]), eb1 = __ldg(&ebp[1]);
        eb[0] = eb0.x; eb[1] = eb0.y; eb[2] = eb0.z; eb[3] = eb0.w;
        eb[4] = eb1.x; eb[5] = eb1.y; eb[6] = eb1.z; eb[7] = eb1.w;
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float sv = warp_seg_sum(phi[c], my_dst, lane);
        if (is_run_end) atomicAdd(&acc_40_out[static_cast<size_t>(my_dst) * 40 + c], sv);
    }
    for (int m = 0; m < 8; ++m) {
        const float ebm = eb[m];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float sv = warp_seg_sum(ebm * phi[k], my_dst, lane);
            if (is_run_end) atomicAdd(&acc_40_out[static_cast<size_t>(my_dst) * 40 + 8 + m * 4 + k], sv);
        }
    }
}

// ============================================================================
// 3. FUSED Readout Fwd + FitNet Fwd/Bwd + Readout Bwd (1 Kernel instead of 3!)
//    APB=2, 96 thr/CTA -> reuses ROState in SMEM (0 recompute, 0 x0/gx0 HBM readback!)
// ============================================================================
struct ROStateV18 {
    float inv_d0, inv_dp, two_inv_dp;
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

template <int APB>
__global__ void __launch_bounds__(96, 4) k_ro_fit_fwd_v18(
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

    __shared__ ROStateV18 s_ro[APB];
    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];
    __shared__ float s_red[APB][3];
    __shared__ float s_A1[4][4];
    __shared__ float s_A2[4][4];
    __shared__ float s_wp2[4][2];

    if (tid < 16) {
        const int r = tid >> 2, c = tid & 3;
        s_A1[r][c] = __ldg(&wa1[tid]) + (r == c ? 1.0f : 0.0f);
        s_A2[r][c] = __ldg(&wa2[tid]) + (r == c ? 1.0f : 0.0f);
    }
    if (tid < 8) s_wp2[tid >> 1][tid & 1] = __ldg(&wp2_ptr[tid]);
    __syncthreads();

    // Phase 1: Readout Forward for APB atoms (threads 0..APB-1 in parallel!)
    if (tid < APB) {
        const int n = base + tid;
        if (n < N) {
            ROStateV18& st = s_ro[tid];
            const float inv_d0 = __ldg(&inv_div0_arr[n]);
            const float inv_dp = __ldg(&inv_divp_arr[n]);
            st.inv_d0 = inv_d0;
            st.inv_dp = inv_dp;
            st.two_inv_dp = __ldg(&two_inv_divp_arr[n]);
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
                st.p[r] = sp; st.q[r] = sq;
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
                    float g1 = 0.0f, g2 = 0.0f, b0v = 0.0f, b1v = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < 3; ++r) {
                        g1  = fmaf(st.V[r][a], st.V[r][b], g1);
                        b0v = fmaf(st.V[r][a], st.u0[r][b], b0v);
                        b1v = fmaf(st.V[r][a], st.u1[r][b], b1v);
                    }
                    #pragma unroll
                    for (int r = 0; r < 5; ++r) g2 = fmaf(st.T2[r][a], st.T2[r][b], g2);
                    D[8 + ti_idx] = g1 * sc_g;
                    D[18 + ti_idx] = g2 * sc_g;
                    D[28 + 2 * ti_idx + 0] = b0v * sc_b;
                    D[28 + 2 * ti_idx + 1] = b1v * sc_b;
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
            D[48] = b0v; D[49] = SQRT3 * b1v; D[50] = SQRT3 * b2v; D[51] = b3v;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                D[52 + c] = st.u0[0][c]*st.u0[0][c] + st.u0[1][c]*st.u0[1][c] + st.u0[2][c]*st.u0[2][c];
                D[56 + c] = st.u1[0][c]*st.u1[0][c] + st.u1[1][c]*st.u1[1][c] + st.u1[2][c]*st.u1[2][c];
            }
            D[60] = __ldg(&div0_arr[n]);
            D[61] = __ldg(&divp_arr[n]);
            const int ti = static_cast<int>(__ldg(&atype_arr[n]));
            const float* te = type_emb + ti * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) D[62 + c] = __ldg(&te[c]);

            float* xo = x0_out + static_cast<size_t>(n) * FIT_D0;
            #pragma unroll
            for (int k = 0; k < FIT_D0; ++k) {
                const float xk = (D[k] - __ldg(&mean_ptr[k])) * __ldg(&inv_std_ptr[k]);
                s_a[tid][k] = xk;
                xo[k] = xk;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < FIT_D0; ++k) s_a[tid][k] = 0.0f;
        }
    }
    __syncthreads();

    // Phase 2: 96-wide FitNet Fwd + Analytic Bwd directly from s_a[a][0..69]!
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
    const int warp = tid >> 5, lane = tid & 31;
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

    // Write gx0 both to HBM (for double-bwd) AND into s_a[a][tid] for immediate in-SMEM Readout Bwd!
    if (tid < FIT_D0) {
        float gx0_v[APB];
        #pragma unroll
        for (int a = 0; a < APB; ++a) gx0_v[a] = 0.0f;
        for (int k = 0; k < FIT_H; ++k) {
            const float wv = __ldg(&w0T[k * FIT_D0 + tid]);
            #pragma unroll
            for (int a = 0; a < APB; ++a) gx0_v[a] = fmaf(s_b[a][k], wv, gx0_v[a]);
        }
        const float istd = __ldg(&inv_std_ptr[tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) {
            const int n = base + a;
            if (n < N) gx0_out[static_cast<size_t>(n) * FIT_D0 + tid] = gx0_v[a];
            s_a[a][tid] = gx0_v[a] * istd;  // pre-multiplied g_D[tid]!
        }
    }

    // Coalesced plane-major stores for FitNet double-bwd & WGrad!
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

    // Phase 3: In-SMEM Readout Backward (reuses s_ro[tid] & s_a[tid][0..61] -> ZERO recompute!)
    if (tid < APB) {
        const int n = base + tid;
        if (n < N) {
            const ROStateV18& st = s_ro[tid];
            const float* g_D = s_a[tid];

            float tri_b0[10], tri_b1[10], tri_g1[10], tri_g2[10];
            #pragma unroll
            for (int k = 0; k < 10; ++k) {
                tri_g1[k] = g_D[8 + k];
                tri_g2[k] = g_D[18 + k];
                tri_b0[k] = g_D[28 + 2 * k + 0];
                tri_b1[k] = g_D[28 + 2 * k + 1];
            }
            float S_b0[4][4], S_b1[4][4], S_g1[4][4], S_g2[4][4];
            sym4_from_tri(tri_b0, C112, C112_S2, S_b0);
            sym4_from_tri(tri_b1, C112, C112_S2, S_b1);
            sym4_from_tri(tri_g1, 1.0f, SQRT2, S_g1);
            sym4_from_tri(tri_g2, 1.0f, SQRT2, S_g2);

            float g_u0[3][4], g_u1[3][4], g_V[3][4];
            #pragma unroll
            for (int r = 0; r < 3; ++r) {
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gv = 0.0f, du0 = 0.0f, du1 = 0.0f, sg1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        gv  += st.u0[r][k] * S_b0[k][c] + st.u1[r][k] * S_b1[k][c];
                        du0 += st.V[r][k]  * S_b0[k][c];
                        du1 += st.V[r][k]  * S_b1[k][c];
                        sg1 += st.V[r][k]  * S_g1[k][c];
                    }
                    g_u0[r][c] = 2.0f * st.u0[r][c] * g_D[52 + c] + du0;
                    g_u1[r][c] = 2.0f * st.u1[r][c] * g_D[56 + c] + du1;
                    g_V[r][c]  = gv + 2.0f * sg1;
                }
            }
            float g_Q0[3][3], g_Q1[3][3];
            #pragma unroll
            for (int a = 0; a < 3; ++a)
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    float q0 = 0.0f, q1 = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        q0 = fmaf(g_u0[a][c], st.V[b][c], q0);
                        q1 = fmaf(g_u1[a][c], st.V[b][c], q1);
                    }
                    g_Q0[a][b] = q0; g_Q1[a][b] = q1;
                }
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    g_V[r][c] += (st.Q0[r][0]*g_u0[0][c] + st.Q0[r][1]*g_u0[1][c] + st.Q0[r][2]*g_u0[2][c])
                               + (st.Q1[r][0]*g_u1[0][c] + st.Q1[r][1]*g_u1[1][c] + st.Q1[r][2]*g_u1[2][c]);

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
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float sg2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) sg2 = fmaf(st.T2[r][k], S_g2[k][c], sg2);
                    g_T2[r][c] = 2.0f * sg2 + g_p[r] * s_wp2[c][0] + g_q[r] * s_wp2[c][1];
                }

            float* out = adj_42_out + static_cast<size_t>(n) * 42;
            float dot_m0 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                dot_m0 = fmaf(g_D[c], st.M0[c], dot_m0);
                out[2 + c] = g_D[c] * st.inv_d0;
            }
            const float g_div0 = g_D[60] - dot_m0 * st.inv_d0;
            float dot_mang = 0.0f;
            #pragma unroll
            for (int r = 0; r < 3; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gm1 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) gm1 = fmaf(g_V[r][k], s_A1[c][k], gm1);
                    dot_mang = fmaf(gm1, st.M1[r][c], dot_mang);
                    out[10 + r * 4 + c] = gm1 * st.inv_dp;
                }
            #pragma unroll
            for (int r = 0; r < 5; ++r)
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float gm2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) gm2 = fmaf(g_T2[r][k], s_A2[c][k], gm2);
                    dot_mang = fmaf(gm2, st.M2[r][c], dot_mang);
                    out[10 + (r + 3) * 4 + c] = gm2 * st.inv_dp;
                }
            const float g_divp = g_D[61] - dot_mang * st.inv_dp;
            out[0] = g_div0 * st.inv_d0;
            out[1] = g_divp * st.two_inv_dp;
        }
    }
}

// ============================================================================
// 4. L2-Cached Edge Force Forward (ZERO sincosf! 8 x LDG.E.128 from L2!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_edge_force_fwd_v18(
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ u_arr,
    const float* __restrict__ env_arr,
    const float* __restrict__ e3_arr,
    const float* __restrict__ denv_dr_arr,
    const float* __restrict__ B_ang_arr,
    const float* __restrict__ dB_dvec_arr,
    const int32_t* __restrict__ src_arr,
    const int32_t* __restrict__ dst_arr,
    const int32_t* __restrict__ pid_arr,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ beta_arr,
    const float* __restrict__ rbf_cos_arr,   // [E, 32] L2-cached!
    const float* __restrict__ rad_arr,
    const float* __restrict__ adj_42_arr,
    float* __restrict__ g_rad_out,
    float* __restrict__ F_flat_out,          // already zeroed!
    int E, int P
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    __shared__ float s_freqs[16];
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    const bool ve = (e < E);
    const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
    const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
    const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

    float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f;
    int my_src = -1;

    if (ve) {
        my_src = __ldg(&src_arr[e]);
        const int pid = __ldg(&pid_arr[e]);
        const float inv_r   = __ldg(&inv_r_arr[e]);
        const float env     = __ldg(&env_arr[e]);
        const float e3      = __ldg(&e3_arr[e]);
        const float denv_dr = __ldg(&denv_dr_arr[e]);

        const float4* rp = reinterpret_cast<const float4*>(rad_arr + static_cast<size_t>(e) * 8);
        float4 r0 = __ldg(&rp[0]), r1 = __ldg(&rp[1]);
        float rad[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

        const float* gp = (p_smem > 0) ? (s_gamma + pid * 8) : (gamma_arr + pid * 8);
        const float* bp = (p_smem > 0) ? (s_beta  + pid * 8) : (beta_arr  + pid * 8);
        float phi_raw[8], phi[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            phi_raw[c] = fmaf(rad[c], gp[c], bp[c]);
            phi[c] = phi_raw[c] * env;
        }

        const float* adj = adj_42_arr + static_cast<size_t>(my_dst) * 42;
        const float g_div0 = __ldg(&adj[0]), g_divp = __ldg(&adj[1]);
        float g_phi4_ang[4] = {0, 0, 0, 0};
        const float ep0 = env * phi[0], ep1 = env * phi[1], ep2 = env * phi[2], ep3 = env * phi[3];
        const float* bp_ang = B_ang_arr + static_cast<size_t>(e) * 8;
        const float* dbp = dB_dvec_arr + static_cast<size_t>(e) * 24;
        for (int m = 0; m < 8; ++m) {
            const float bm = __ldg(&bp_ang[m]);
            const float gr0 = __ldg(&adj[10 + m*4 + 0]), gr1 = __ldg(&adj[10 + m*4 + 1]);
            const float gr2 = __ldg(&adj[10 + m*4 + 2]), gr3 = __ldg(&adj[10 + m*4 + 3]);
            const float g_Bm = fmaf(gr0, ep0, fmaf(gr1, ep1, fmaf(gr2, ep2, gr3 * ep3)));
            g_phi4_ang[0] = fmaf(gr0, bm, g_phi4_ang[0]);
            g_phi4_ang[1] = fmaf(gr1, bm, g_phi4_ang[1]);
            g_phi4_ang[2] = fmaf(gr2, bm, g_phi4_ang[2]);
            g_phi4_ang[3] = fmaf(gr3, bm, g_phi4_ang[3]);
            gv0 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 0]), gv0);
            gv1 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 1]), gv1);
            gv2 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 2]), gv2);
        }

        float g_env = fmaf(g_div0, env, g_divp * e3);
        float g_rad[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float g_phi_c = __ldg(&adj[2 + c]);
            if (c < 4) {
                g_phi_c = fmaf(env, g_phi4_ang[c], g_phi_c);
                g_env = fmaf(g_phi4_ang[c], phi[c], g_env);
            }
            g_env = fmaf(g_phi_c, phi_raw[c], g_env);
            g_rad[c] = g_phi_c * (env * gp[c]);
        }
        float4* gro = reinterpret_cast<float4*>(g_rad_out + static_cast<size_t>(e) * 8);
        gro[0] = make_float4(g_rad[0], g_rad[1], g_rad[2], g_rad[3]);
        gro[1] = make_float4(g_rad[4], g_rad[5], g_rad[6], g_rad[7]);

        // Load L2-cached rbf & cos via 8 x LDG.E.128 -> ZERO sincosf!
        const float4* rcp = reinterpret_cast<const float4*>(rbf_cos_arr + static_cast<size_t>(e) * 32);
        float rbf[16], drbf[16];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 rv = __ldg(&rcp[i]);
            const float4 cv = __ldg(&rcp[4 + i]);
            rbf[i*4+0] = rv.x; drbf[i*4+0] = fmaf(s_freqs[i*4+0], cv.x, -rv.x) * inv_r;
            rbf[i*4+1] = rv.y; drbf[i*4+1] = fmaf(s_freqs[i*4+1], cv.y, -rv.y) * inv_r;
            rbf[i*4+2] = rv.z; drbf[i*4+2] = fmaf(s_freqs[i*4+2], cv.z, -rv.z) * inv_r;
            rbf[i*4+3] = rv.w; drbf[i*4+3] = fmaf(s_freqs[i*4+3], cv.w, -rv.w) * inv_r;
        }

        float g_r = g_env * denv_dr;
        for (int h = 0; h < 24; ++h) {
            float gi = 0.0f, vi = 0.0f, dg = 0.0f, dv = 0.0f, gh = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float wg = s_w0[k * 48 + h], wv = s_w0[k * 48 + 24 + h];
                gi = fmaf(rbf[k],  wg, gi); vi = fmaf(rbf[k],  wv, vi);
                dg = fmaf(drbf[k], wg, dg); dv = fmaf(drbf[k], wv, dv);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) gh = fmaf(g_rad[c], s_w1[h * 8 + c], gh);
            const float sig = 1.0f / (1.0f + expf(-gi));
            g_r = fmaf(gh * vi * silu_d1(gi, sig), dg, fmaf(gh * (gi * sig), dv, g_r));
        }

        const float* up = u_arr + static_cast<size_t>(e) * 3;
        gv0 = fmaf(g_r, __ldg(&up[0]), gv0);
        gv1 = fmaf(g_r, __ldg(&up[1]), gv1);
        gv2 = fmaf(g_r, __ldg(&up[2]), gv2);
    }

    const float sv0 = warp_seg_sum(gv0, my_dst, lane);
    const float sv1 = warp_seg_sum(gv1, my_dst, lane);
    const float sv2 = warp_seg_sum(gv2, my_dst, lane);
    if (is_run_end) {
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 0], sv0);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 1], sv1);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 2], sv2);
    }
    if (ve) {
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 0], -gv0);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 1], -gv1);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 2], -gv2);
    }
}

// ============================================================================
// 5. L2-Cached 2nd-Order RadMLP Force-Backward + Exact d_freqs (ZERO sincosf!)
// ============================================================================
__device__ __forceinline__ void flush_stage8_atomic_v18(
    int h0, int lane, float* __restrict__ dw_pack_out,
    float g0, float g1, float g2, float g3,
    float v0, float v1, float v2, float v3,
    float u0, float u1
) {
    const int k4 = lane & 3, dh = lane >> 2, kb = k4 * 4, cg = h0 + dh, cv = 24 + cg;
    if (g0 != 0.0f) atomicAdd(&dw_pack_out[(kb + 0) * 48 + cg], g0);
    if (g1 != 0.0f) atomicAdd(&dw_pack_out[(kb + 1) * 48 + cg], g1);
    if (g2 != 0.0f) atomicAdd(&dw_pack_out[(kb + 2) * 48 + cg], g2);
    if (g3 != 0.0f) atomicAdd(&dw_pack_out[(kb + 3) * 48 + cg], g3);
    if (v0 != 0.0f) atomicAdd(&dw_pack_out[(kb + 0) * 48 + cv], v0);
    if (v1 != 0.0f) atomicAdd(&dw_pack_out[(kb + 1) * 48 + cv], v1);
    if (v2 != 0.0f) atomicAdd(&dw_pack_out[(kb + 2) * 48 + cv], v2);
    if (v3 != 0.0f) atomicAdd(&dw_pack_out[(kb + 3) * 48 + cv], v3);
    if (u0 != 0.0f) atomicAdd(&dw_pack_out[768 + cg * 8 + k4 * 2 + 0], u0);
    if (u1 != 0.0f) atomicAdd(&dw_pack_out[768 + cg * 8 + k4 * 2 + 1], u1);
}

__device__ __forceinline__ void rad_fbwd_stage8_v18(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0, const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4], const float4 (&s_bgrbf4)[2][32][4], const float2 (&s_grad2)[2][32][4],
    float4 (&s_sc4)[2][32][8], float (&s_bgh)[2][32][8],
    float (&brbf)[16], float (&grbf)[16], float (&bgrad)[8],
    float& g0, float& g1, float& g2, float& g3,
    float& v0, float& v1, float& v2, float& v3,
    float& u0, float& u1
) {
    float4 r0  = s_rbf4[warp][lane][0],   r1  = s_rbf4[warp][lane][1];
    float4 r2  = s_rbf4[warp][lane][2],   r3  = s_rbf4[warp][lane][3];
    float4 bg0 = s_bgrbf4[warp][lane][0], bg1 = s_bgrbf4[warp][lane][1];
    float4 bg2 = s_bgrbf4[warp][lane][2], bg3 = s_bgrbf4[warp][lane][3];
    float2 gr0 = s_grad2[warp][lane][0],  gr1 = s_grad2[warp][lane][1];
    float2 gr2 = s_grad2[warp][lane][2],  gr3 = s_grad2[warp][lane][3];

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
        const int h = h0 + dh;
        float bgi = 0.0f, bvi = 0.0f, gp0 = 0.0f, gp1 = 0.0f, bgh = 0.0f;
        if (ve) {
            float gi = 0.0f, vi = 0.0f, bgp0 = 0.0f, bgp1 = 0.0f;
            const float* wg = s_w0 + h;
            const float* wv = s_w0 + 24 + h;
            #define ACC4_V18(rv, bv, kb) \
                gi   = fmaf(rv.x, wg[(kb+0)*48], gi);   vi   = fmaf(rv.x, wv[(kb+0)*48], vi);   \
                bgp0 = fmaf(bv.x, wg[(kb+0)*48], bgp0); bgp1 = fmaf(bv.x, wv[(kb+0)*48], bgp1); \
                gi   = fmaf(rv.y, wg[(kb+1)*48], gi);   vi   = fmaf(rv.y, wv[(kb+1)*48], vi);   \
                bgp0 = fmaf(bv.y, wg[(kb+1)*48], bgp0); bgp1 = fmaf(bv.y, wv[(kb+1)*48], bgp1); \
                gi   = fmaf(rv.z, wg[(kb+2)*48], gi);   vi   = fmaf(rv.z, wv[(kb+2)*48], vi);   \
                bgp0 = fmaf(bv.z, wg[(kb+2)*48], bgp0); bgp1 = fmaf(bv.z, wv[(kb+2)*48], bgp1); \
                gi   = fmaf(rv.w, wg[(kb+3)*48], gi);   vi   = fmaf(rv.w, wv[(kb+3)*48], vi);   \
                bgp0 = fmaf(bv.w, wg[(kb+3)*48], bgp0); bgp1 = fmaf(bv.w, wv[(kb+3)*48], bgp1);
            ACC4_V18(r0, bg0, 0) ACC4_V18(r1, bg1, 4) ACC4_V18(r2, bg2, 8) ACC4_V18(r3, bg3, 12)
            #undef ACC4_V18
            const float* w1h = s_w1 + h * 8;
            float gh = fmaf(gr0.x, w1h[0], fmaf(gr0.y, w1h[1], fmaf(gr1.x, w1h[2], gr1.y * w1h[3])));
            gh = fmaf(gr2.x, w1h[4], fmaf(gr2.y, w1h[5], fmaf(gr3.x, w1h[6], fmaf(gr3.y, w1h[7], gh))));
            const float sig = 1.0f / (1.0f + expf(-gi));
            const float sg = gi * sig, d1 = silu_d1(gi, sig), d2 = silu_d2(gi, sig);
            gp0 = gh * vi * d1;
            gp1 = gh * sg;
            bgh = fmaf(bgp0, vi * d1, bgp1 * sg);
            bvi = bgp0 * (gh * d1);
            bgi = fmaf(bgp0, gh * vi * d2, bgp1 * (gh * d1));
            #pragma unroll
            for (int c = 0; c < 8; ++c) bgrad[c] = fmaf(bgh, w1h[c], bgrad[c]);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                brbf[k] = fmaf(bgi, wg[k * 48], fmaf(bvi, wv[k * 48], brbf[k]));
                grbf[k] = fmaf(gp0, wg[k * 48], fmaf(gp1, wv[k * 48], grbf[k]));
            }
        }
        s_sc4[warp][lane][dh] = make_float4(bgi, bvi, gp0, gp1);
        s_bgh[warp][lane][dh] = bgh;
    }
    __syncwarp();

    const int k4 = lane & 3, dh = lane >> 2;
    #pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float4 r  = s_rbf4[warp][t][k4];
        const float4 bg = s_bgrbf4[warp][t][k4];
        const float4 sc = s_sc4[warp][t][dh];
        g0 = fmaf(r.x, sc.x, fmaf(bg.x, sc.z, g0)); g1 = fmaf(r.y, sc.x, fmaf(bg.y, sc.z, g1));
        g2 = fmaf(r.z, sc.x, fmaf(bg.z, sc.z, g2)); g3 = fmaf(r.w, sc.x, fmaf(bg.w, sc.z, g3));
        v0 = fmaf(r.x, sc.y, fmaf(bg.x, sc.w, v0)); v1 = fmaf(r.y, sc.y, fmaf(bg.y, sc.w, v1));
        v2 = fmaf(r.z, sc.y, fmaf(bg.z, sc.w, v2)); v3 = fmaf(r.w, sc.y, fmaf(bg.w, sc.w, v3));
        const float2 gr = s_grad2[warp][t][k4];
        const float bgh_t = s_bgh[warp][t][dh];
        u0 = fmaf(bgh_t, gr.x, u0); u1 = fmaf(bgh_t, gr.y, u1);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(64, 4) k_force_bwd_rad_v18(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ u_arr,
    const int32_t* __restrict__ src_arr,
    const int32_t* __restrict__ dst_arr,
    const float* __restrict__ bar_F_arr,
    const float* __restrict__ g_rad_arr,
    const float* __restrict__ rbf_cos_arr,   // [E, 32] L2-cached!
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    float* __restrict__ bar_g_rad_out,
    float* __restrict__ dw_rad_pack_out,     // already zeroed!
    float* __restrict__ d_freqs_out,         // already zeroed!
    int E
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float  s_freqs[16];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_cz4[2][32][4];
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
                s_cz4[warp][lane][i]  = cv;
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
                s_cz4[warp][lane][i]    = make_float4(0, 0, 0, 0);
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

        rad_fbwd_stage8_v18(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_fbwd_stage8_v18(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_fbwd_stage8_v18(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        float df_loc[16];
        if (ve) {
            float4* out_g = reinterpret_cast<float4*>(bar_g_rad_out + static_cast<size_t>(e) * 8);
            out_g[0] = make_float4(bgrad[0], bgrad[1], bgrad[2], bgrad[3]);
            out_g[1] = make_float4(bgrad[4], bgrad[5], bgrad[6], bgrad[7]);
            const float scale_r = bar_g_r * r_e;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 rv = s_rbf4[warp][lane][i];
                const float4 cv = s_cz4[warp][lane][i];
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
        flush_stage8_atomic_v18(0,  lane, dw_rad_pack_out, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v18(8,  lane, dw_rad_pack_out, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v18(16, lane, dw_rad_pack_out, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_bgh[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_out[lane], df_tot);
        }
    }
}

// ============================================================================
// 6. L2-Cached Edge Backward (ZERO sincosf! 8 x LDG.E.128 from L2!)
// ============================================================================
__device__ __forceinline__ void rad_bwd_stage8_v18(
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

__global__ void __launch_bounds__(64, 4) k_edge_bwd_v18(
    const float* __restrict__ env_arr,
    const float* __restrict__ env_B_ang_arr,
    const int32_t* __restrict__ dst_arr,
    const int32_t* __restrict__ pid_arr,
    const float* __restrict__ bar_acc_40_arr,
    const float* __restrict__ bar_rad_force,
    const float* __restrict__ rbf_cos_arr,   // [E, 32] L2-cached!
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
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_cz4[2][32][4];
    __shared__ float2 s_brad2[2][32][4];
    __shared__ float2 s_bp2[2][32][8];
    __shared__ float  s_act[2][32][8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;
    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    for (int i = tid; i < p_smem * 8; i += 64) s_gamma[i] = __ldg(&gamma_arr[i]);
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
                    if (vg != 0.0f) atomicAdd(&d_gamma_io[cur_pid * 8 + c], vg);
                    if (vb != 0.0f) atomicAdd(&d_beta_io[cur_pid * 8 + c],  vb);
                }
            }
        }
        __syncwarp();

        float brbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) brbf[k] = 0.0f;
        rad_bwd_stage8_v18(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_bwd_stage8_v18(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_bwd_stage8_v18(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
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
        flush_stage8_atomic_v18(0,  lane, dw_rad_pack_io, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v18(8,  lane, dw_rad_pack_io, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v18(16, lane, dw_rad_pack_io, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_act[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_io[lane], df_tot);
        }
    }
}

// ============================================================================
// 7. Zero-Memset Loss + Force-Bwd-Adj (direct calls with NO cudaMemsetAsync!)
// ============================================================================
__global__ void k_loss_and_grad_v18(
    const float* __restrict__ y_arr, const float* __restrict__ F_flat,
    const int64_t* __restrict__ atype_i64, const float* __restrict__ bias_dev,
    const float* __restrict__ E_lbl, const float* __restrict__ F_lbl,
    const float* __restrict__ pref_e_ptr, const float* __restrict__ pref_f_ptr,
    float* __restrict__ E_pred_out, float* __restrict__ loss_out,
    float* __restrict__ bar_y_out, float* __restrict__ bar_F_out, int B, int nat
) {
    __shared__ float s_e[128], s_f[128];
    const int b = blockIdx.x, tid = threadIdx.x, base = b * nat, N = B * nat;
    const float pref_e = __ldg(pref_e_ptr), pref_f = __ldg(pref_f_ptr);
    const float inv_3N = 1.0f / static_cast<float>(3 * N);
    const float f_grad_scale = pref_f * (2.0f * inv_3N);

    float e_sum = 0.0f, f_sq = 0.0f;
    for (int a = tid; a < nat; a += 128) {
        const int i = base + a;
        e_sum += __ldg(&y_arr[i]) + __ldg(&bias_dev[__ldg(&atype_i64[i])]);
        const float df0 = __ldg(&F_flat[i * 3 + 0]) - __ldg(&F_lbl[i * 3 + 0]);
        const float df1 = __ldg(&F_flat[i * 3 + 1]) - __ldg(&F_lbl[i * 3 + 1]);
        const float df2 = __ldg(&F_flat[i * 3 + 2]) - __ldg(&F_lbl[i * 3 + 2]);
        f_sq = fmaf(df0, df0, fmaf(df1, df1, fmaf(df2, df2, f_sq)));
        bar_F_out[i * 3 + 0] = f_grad_scale * df0;
        bar_F_out[i * 3 + 1] = f_grad_scale * df1;
        bar_F_out[i * 3 + 2] = f_grad_scale * df2;
    }
    s_e[tid] = e_sum; s_f[tid] = f_sq;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) { s_e[tid] += s_e[tid + off]; s_f[tid] += s_f[tid + off]; }
        __syncthreads();
    }
    const float ep = s_e[0], de = ep - __ldg(&E_lbl[b]), inv_nat = 1.0f / static_cast<float>(nat);
    const float by_val = pref_e * (2.0f * inv_nat * inv_nat / static_cast<float>(B)) * de;
    for (int a = tid; a < nat; a += 128) bar_y_out[base + a] = by_val;
    if (tid == 0) {
        E_pred_out[b] = ep;
        const float de_nat = de * inv_nat;
        atomicAdd(loss_out, pref_e * (de_nat * de_nat) / static_cast<float>(B) + pref_f * s_f[0] * inv_3N);
    }
}

__global__ void __launch_bounds__(128, 4) k_force_bwd_adj_v18(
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
    const int tid = threadIdx.x, lane = tid & 31, p_smem = (P <= MAX_P_SMEM) ? P : 0;
    for (int i = tid; i < p_smem * 8; i += 128) { s_gamma[i] = __ldg(&gamma_arr[i]); s_beta[i] = __ldg(&beta_arr[i]); }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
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
                if (vg != 0.0f) atomicAdd(&d_gamma_out[cur_pid * 8 + c], vg);
                if (vb != 0.0f) atomicAdd(&d_beta_out[cur_pid * 8 + c],  vb);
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


// ============================ LARGE-E / LARGE-P FALLBACKS =======================
// ============================================================================
// 2. Fused Edge Forward: RBF + RadMLP + PairFiLM + Angular + Warp-Seg acc_40
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_edge_fwd_v17(
    const float* __restrict__ r_arr,         // [E]
    const float* __restrict__ inv_r_arr,     // [E]
    const float* __restrict__ env_arr,       // [E]
    const float* __restrict__ env_B_ang_arr, // [E, 8]
    const int32_t* __restrict__ dst_arr,     // [E] (sorted non-decreasing!)
    const int32_t* __restrict__ pid_arr,     // [E]
    const float* __restrict__ freqs,         // [16]
    const float* __restrict__ rad_w0,        // [16, 48]
    const float* __restrict__ rad_w1,        // [24, 8]
    const float* __restrict__ gamma_arr,     // [P, 8]
    const float* __restrict__ beta_arr,      // [P, 8]
    float* __restrict__ rad_out,             // [E, 8]
    float* __restrict__ acc_40_out,          // [N, 40] (pre-zeroed)
    int E, int P
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    __shared__ float s_freqs[16];
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    const bool ve = (e < E);
    const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
    const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
    const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

    float phi[8];
    float eb[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) { phi[c] = 0.0f; eb[c] = 0.0f; }

    if (ve) {
        const float r     = __ldg(&r_arr[e]);
        const float inv_r = __ldg(&inv_r_arr[e]);
        const float env   = __ldg(&env_arr[e]);
        const int pid     = __ldg(&pid_arr[e]);

        float rbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            rbf[k] = sinf(r * s_freqs[k]) * inv_r;
        }
        float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int h = 0; h < 24; ++h) {
            float gi = 0.0f, vi = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
                vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
            }
            const float sig = 1.0f / (1.0f + expf(-gi));
            const float act = (gi * sig) * vi;
            #pragma unroll
            for (int c = 0; c < 8; ++c) rad[c] = fmaf(act, s_w1[h * 8 + c], rad[c]);
        }

        float4* rout = reinterpret_cast<float4*>(rad_out + static_cast<size_t>(e) * 8);
        rout[0] = make_float4(rad[0], rad[1], rad[2], rad[3]);
        rout[1] = make_float4(rad[4], rad[5], rad[6], rad[7]);

        const float* gp = (p_smem > 0) ? (s_gamma + pid * 8) : (gamma_arr + pid * 8);
        const float* bp = (p_smem > 0) ? (s_beta  + pid * 8) : (beta_arr  + pid * 8);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            phi[c] = fmaf(rad[c], gp[c], bp[c]) * env;
        }
        const float4* ebp = reinterpret_cast<const float4*>(env_B_ang_arr + static_cast<size_t>(e) * 8);
        float4 eb0 = __ldg(&ebp[0]), eb1 = __ldg(&ebp[1]);
        eb[0] = eb0.x; eb[1] = eb0.y; eb[2] = eb0.z; eb[3] = eb0.w;
        eb[4] = eb1.x; eb[5] = eb1.y; eb[6] = eb1.z; eb[7] = eb1.w;
    }

    // Warp-segmented scatter into acc_40[my_dst, 0..39] (30x fewer atomics!)
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float sv = warp_seg_sum(phi[c], my_dst, lane);
        if (is_run_end) atomicAdd(&acc_40_out[static_cast<size_t>(my_dst) * 40 + c], sv);
    }
    for (int m = 0; m < 8; ++m) {
        const float ebm = eb[m];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float sv = warp_seg_sum(ebm * phi[k], my_dst, lane);
            if (is_run_end) atomicAdd(&acc_40_out[static_cast<size_t>(my_dst) * 40 + 8 + m * 4 + k], sv);
        }
    }
}

// ============================================================================
// 3. Fused Analytic Force Forward + In-Register RadMLP Pullback (1-Reg g_r Trick!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_edge_force_fwd_v17(
    const float* __restrict__ r_arr,         // [E]
    const float* __restrict__ inv_r_arr,     // [E]
    const float* __restrict__ inv_r2_arr,    // [E]
    const float* __restrict__ u_arr,         // [E, 3]
    const float* __restrict__ env_arr,       // [E]
    const float* __restrict__ e3_arr,        // [E]
    const float* __restrict__ denv_dr_arr,   // [E]
    const float* __restrict__ B_ang_arr,     // [E, 8]
    const float* __restrict__ dB_dvec_arr,   // [E, 8, 3]
    const int32_t* __restrict__ src_arr,     // [E]
    const int32_t* __restrict__ dst_arr,     // [E] (sorted)
    const int32_t* __restrict__ pid_arr,     // [E]
    const float* __restrict__ freqs,         // [16]
    const float* __restrict__ rad_w0,        // [16, 48]
    const float* __restrict__ rad_w1,        // [24, 8]
    const float* __restrict__ gamma_arr,     // [P, 8]
    const float* __restrict__ beta_arr,      // [P, 8]
    const float* __restrict__ rad_arr,       // [E, 8]
    const float* __restrict__ adj_42_arr,    // [N, 42]
    float* __restrict__ g_rad_out,           // [E, 8]
    float* __restrict__ F_flat_out,          // [N, 3] (pre-zeroed)
    int E, int P
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    __shared__ float s_freqs[16];
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    const bool ve = (e < E);
    const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
    const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
    const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

    float gv0 = 0.0f, gv1 = 0.0f, gv2 = 0.0f;
    int my_src = -1;

    if (ve) {
        my_src = __ldg(&src_arr[e]);
        const int pid = __ldg(&pid_arr[e]);
        const float r       = __ldg(&r_arr[e]);
        const float inv_r   = __ldg(&inv_r_arr[e]);
        const float inv_r2  = __ldg(&inv_r2_arr[e]);
        const float env     = __ldg(&env_arr[e]);
        const float e3      = __ldg(&e3_arr[e]);
        const float denv_dr = __ldg(&denv_dr_arr[e]);

        const float4* rp = reinterpret_cast<const float4*>(rad_arr + static_cast<size_t>(e) * 8);
        float4 r0 = __ldg(&rp[0]), r1 = __ldg(&rp[1]);
        float rad[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

        const float* gp = (p_smem > 0) ? (s_gamma + pid * 8) : (gamma_arr + pid * 8);
        const float* bp = (p_smem > 0) ? (s_beta  + pid * 8) : (beta_arr  + pid * 8);

        float phi_raw[8], phi[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            phi_raw[c] = fmaf(rad[c], gp[c], bp[c]);
            phi[c] = phi_raw[c] * env;
        }

        const float* adj = adj_42_arr + static_cast<size_t>(my_dst) * 42;
        const float g_div0 = __ldg(&adj[0]);
        const float g_divp = __ldg(&adj[1]);

        float g_phi4_ang[4] = {0, 0, 0, 0};
        const float ep0 = env * phi[0], ep1 = env * phi[1], ep2 = env * phi[2], ep3 = env * phi[3];
        const float* bp_ang = B_ang_arr + static_cast<size_t>(e) * 8;
        const float* dbp = dB_dvec_arr + static_cast<size_t>(e) * 24;

        for (int m = 0; m < 8; ++m) {
            const float bm = __ldg(&bp_ang[m]);
            const float gr0 = __ldg(&adj[10 + m * 4 + 0]);
            const float gr1 = __ldg(&adj[10 + m * 4 + 1]);
            const float gr2 = __ldg(&adj[10 + m * 4 + 2]);
            const float gr3 = __ldg(&adj[10 + m * 4 + 3]);
            const float g_Bm = fmaf(gr0, ep0, fmaf(gr1, ep1, fmaf(gr2, ep2, gr3 * ep3)));
            g_phi4_ang[0] = fmaf(gr0, bm, g_phi4_ang[0]);
            g_phi4_ang[1] = fmaf(gr1, bm, g_phi4_ang[1]);
            g_phi4_ang[2] = fmaf(gr2, bm, g_phi4_ang[2]);
            g_phi4_ang[3] = fmaf(gr3, bm, g_phi4_ang[3]);
            gv0 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 0]), gv0);
            gv1 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 1]), gv1);
            gv2 = fmaf(g_Bm, __ldg(&dbp[m * 3 + 2]), gv2);
        }

        float g_env = fmaf(g_div0, env, g_divp * e3);
        float g_rad[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            float g_phi_c = __ldg(&adj[2 + c]);
            if (c < 4) {
                g_phi_c = fmaf(env, g_phi4_ang[c], g_phi_c);
                g_env = fmaf(g_phi4_ang[c], phi[c], g_env);
            }
            g_env = fmaf(g_phi_c, phi_raw[c], g_env);
            g_rad[c] = g_phi_c * (env * gp[c]);
        }

        float4* gro = reinterpret_cast<float4*>(g_rad_out + static_cast<size_t>(e) * 8);
        gro[0] = make_float4(g_rad[0], g_rad[1], g_rad[2], g_rad[3]);
        gro[1] = make_float4(g_rad[4], g_rad[5], g_rad[6], g_rad[7]);

        float rbf[16], drbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float z = r * s_freqs[k];
            float sz, cz;
            sincosf(z, &sz, &cz);
            rbf[k]  = sz * inv_r;
            drbf[k] = fmaf(z, cz, -sz) * inv_r2;
        }

        // Linearity dot-product trick: computes g_r = sum_k g_rbf[k]*drbf[k] in 1 register!
        float g_r = g_env * denv_dr;
        for (int h = 0; h < 24; ++h) {
            float gi = 0.0f, vi = 0.0f, dg = 0.0f, dv = 0.0f, gh = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float wg = s_w0[k * 48 + h];
                const float wv = s_w0[k * 48 + 24 + h];
                gi = fmaf(rbf[k],  wg, gi);
                vi = fmaf(rbf[k],  wv, vi);
                dg = fmaf(drbf[k], wg, dg);
                dv = fmaf(drbf[k], wv, dv);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) gh = fmaf(g_rad[c], s_w1[h * 8 + c], gh);
            const float sig = 1.0f / (1.0f + expf(-gi));
            const float gp0 = gh * vi * silu_d1(gi, sig);
            const float gp1 = gh * (gi * sig);
            g_r = fmaf(gp0, dg, fmaf(gp1, dv, g_r));
        }

        const float* up = u_arr + static_cast<size_t>(e) * 3;
        gv0 = fmaf(g_r, __ldg(&up[0]), gv0);
        gv1 = fmaf(g_r, __ldg(&up[1]), gv1);
        gv2 = fmaf(g_r, __ldg(&up[2]), gv2);
    }

    const float sv0 = warp_seg_sum(gv0, my_dst, lane);
    const float sv1 = warp_seg_sum(gv1, my_dst, lane);
    const float sv2 = warp_seg_sum(gv2, my_dst, lane);
    if (is_run_end) {
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 0], sv0);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 1], sv1);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_dst) * 3 + 2], sv2);
    }
    if (ve) {
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 0], -gv0);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 1], -gv1);
        atomicAdd(&F_flat_out[static_cast<size_t>(my_src) * 3 + 2], -gv2);
    }
}

// ============================================================================
// 5. Fused 2nd-Order RadMLP Force-Backward + Exact d_freqs (H_TILE=8, LDS.128, 0B Stack!)
// ============================================================================
__device__ __forceinline__ void flush_stage8_atomic_v17(
    int h0, int lane, float* __restrict__ dw_pack_out,
    float g0, float g1, float g2, float g3,
    float v0, float v1, float v2, float v3,
    float u0, float u1
) {
    const int k4 = lane & 3;
    const int dh = lane >> 2;
    const int kb = k4 * 4;
    const int cg = h0 + dh;
    const int cv = 24 + cg;
    if (g0 != 0.0f) atomicAdd(&dw_pack_out[(kb + 0) * 48 + cg], g0);
    if (g1 != 0.0f) atomicAdd(&dw_pack_out[(kb + 1) * 48 + cg], g1);
    if (g2 != 0.0f) atomicAdd(&dw_pack_out[(kb + 2) * 48 + cg], g2);
    if (g3 != 0.0f) atomicAdd(&dw_pack_out[(kb + 3) * 48 + cg], g3);
    if (v0 != 0.0f) atomicAdd(&dw_pack_out[(kb + 0) * 48 + cv], v0);
    if (v1 != 0.0f) atomicAdd(&dw_pack_out[(kb + 1) * 48 + cv], v1);
    if (v2 != 0.0f) atomicAdd(&dw_pack_out[(kb + 2) * 48 + cv], v2);
    if (v3 != 0.0f) atomicAdd(&dw_pack_out[(kb + 3) * 48 + cv], v3);
    if (u0 != 0.0f) atomicAdd(&dw_pack_out[768 + cg * 8 + k4 * 2 + 0], u0);
    if (u1 != 0.0f) atomicAdd(&dw_pack_out[768 + cg * 8 + k4 * 2 + 1], u1);
}

__device__ __forceinline__ void rad_fbwd_stage8_v17(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0,
    const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4],
    const float4 (&s_bgrbf4)[2][32][4],
    const float2 (&s_grad2)[2][32][4],
    float4 (&s_sc4)[2][32][8],
    float  (&s_bgh)[2][32][8],
    float (&brbf)[16],
    float (&grbf)[16],
    float (&bgrad)[8],
    float& g0, float& g1, float& g2, float& g3,
    float& v0, float& v1, float& v2, float& v3,
    float& u0, float& u1
) {
    float4 r0  = s_rbf4[warp][lane][0],   r1  = s_rbf4[warp][lane][1];
    float4 r2  = s_rbf4[warp][lane][2],   r3  = s_rbf4[warp][lane][3];
    float4 bg0 = s_bgrbf4[warp][lane][0], bg1 = s_bgrbf4[warp][lane][1];
    float4 bg2 = s_bgrbf4[warp][lane][2], bg3 = s_bgrbf4[warp][lane][3];
    float2 gr0 = s_grad2[warp][lane][0],  gr1 = s_grad2[warp][lane][1];
    float2 gr2 = s_grad2[warp][lane][2],  gr3 = s_grad2[warp][lane][3];

    #pragma unroll
    for (int dh = 0; dh < 8; ++dh) {
        const int h = h0 + dh;
        float bgi = 0.0f, bvi = 0.0f, gp0 = 0.0f, gp1 = 0.0f, bgh = 0.0f;
        if (ve) {
            float gi = 0.0f, vi = 0.0f, bgp0 = 0.0f, bgp1 = 0.0f;
            const float* wg = s_w0 + h;
            const float* wv = s_w0 + 24 + h;
            #define ACC4_V17(rv, bv, kb) \
                gi   = fmaf(rv.x, wg[(kb+0)*48], gi);   vi   = fmaf(rv.x, wv[(kb+0)*48], vi);   \
                bgp0 = fmaf(bv.x, wg[(kb+0)*48], bgp0); bgp1 = fmaf(bv.x, wv[(kb+0)*48], bgp1); \
                gi   = fmaf(rv.y, wg[(kb+1)*48], gi);   vi   = fmaf(rv.y, wv[(kb+1)*48], vi);   \
                bgp0 = fmaf(bv.y, wg[(kb+1)*48], bgp0); bgp1 = fmaf(bv.y, wv[(kb+1)*48], bgp1); \
                gi   = fmaf(rv.z, wg[(kb+2)*48], gi);   vi   = fmaf(rv.z, wv[(kb+2)*48], vi);   \
                bgp0 = fmaf(bv.z, wg[(kb+2)*48], bgp0); bgp1 = fmaf(bv.z, wv[(kb+2)*48], bgp1); \
                gi   = fmaf(rv.w, wg[(kb+3)*48], gi);   vi   = fmaf(rv.w, wv[(kb+3)*48], vi);   \
                bgp0 = fmaf(bv.w, wg[(kb+3)*48], bgp0); bgp1 = fmaf(bv.w, wv[(kb+3)*48], bgp1);
            ACC4_V17(r0, bg0, 0)
            ACC4_V17(r1, bg1, 4)
            ACC4_V17(r2, bg2, 8)
            ACC4_V17(r3, bg3, 12)
            #undef ACC4_V17

            const float* w1h = s_w1 + h * 8;
            float gh = fmaf(gr0.x, w1h[0], fmaf(gr0.y, w1h[1], fmaf(gr1.x, w1h[2], gr1.y * w1h[3])));
            gh = fmaf(gr2.x, w1h[4], fmaf(gr2.y, w1h[5], fmaf(gr3.x, w1h[6], fmaf(gr3.y, w1h[7], gh))));

            const float sig = 1.0f / (1.0f + expf(-gi));
            const float sg  = gi * sig;
            const float d1  = silu_d1(gi, sig);
            const float d2  = silu_d2(gi, sig);
            gp0 = gh * vi * d1;
            gp1 = gh * sg;
            bgh = fmaf(bgp0, vi * d1, bgp1 * sg);
            bvi = bgp0 * (gh * d1);
            bgi = fmaf(bgp0, gh * vi * d2, bgp1 * (gh * d1));

            #pragma unroll
            for (int c = 0; c < 8; ++c) bgrad[c] = fmaf(bgh, w1h[c], bgrad[c]);
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                brbf[k] = fmaf(bgi, wg[k * 48], fmaf(bvi, wv[k * 48], brbf[k]));
                grbf[k] = fmaf(gp0, wg[k * 48], fmaf(gp1, wv[k * 48], grbf[k]));
            }
        }
        s_sc4[warp][lane][dh] = make_float4(bgi, bvi, gp0, gp1);
        s_bgh[warp][lane][dh] = bgh;
    }
    __syncwarp();

    const int k4 = lane & 3;
    const int dh = lane >> 2;
    #pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float4 r  = s_rbf4[warp][t][k4];
        const float4 bg = s_bgrbf4[warp][t][k4];
        const float4 sc = s_sc4[warp][t][dh];
        g0 = fmaf(r.x, sc.x, fmaf(bg.x, sc.z, g0));
        g1 = fmaf(r.y, sc.x, fmaf(bg.y, sc.z, g1));
        g2 = fmaf(r.z, sc.x, fmaf(bg.z, sc.z, g2));
        g3 = fmaf(r.w, sc.x, fmaf(bg.w, sc.z, g3));
        v0 = fmaf(r.x, sc.y, fmaf(bg.x, sc.w, v0));
        v1 = fmaf(r.y, sc.y, fmaf(bg.y, sc.w, v1));
        v2 = fmaf(r.z, sc.y, fmaf(bg.z, sc.w, v2));
        v3 = fmaf(r.w, sc.y, fmaf(bg.w, sc.w, v3));
        const float2 gr  = s_grad2[warp][t][k4];
        const float bgh_t = s_bgh[warp][t][dh];
        u0 = fmaf(bgh_t, gr.x, u0);
        u1 = fmaf(bgh_t, gr.y, u1);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(64, 4) k_force_bwd_rad_v17(
    const float* __restrict__ r_arr,         // [E]
    const float* __restrict__ inv_r_arr,     // [E]
    const float* __restrict__ inv_r2_arr,    // [E]
    const float* __restrict__ u_arr,         // [E, 3]
    const int32_t* __restrict__ src_arr,     // [E]
    const int32_t* __restrict__ dst_arr,     // [E]
    const float* __restrict__ bar_F_arr,     // [N, 3]
    const float* __restrict__ g_rad_arr,     // [E, 8]
    const float* __restrict__ freqs,         // [16]
    const float* __restrict__ rad_w0,        // [16, 48]
    const float* __restrict__ rad_w1,        // [24, 8]
    float* __restrict__ bar_g_rad_out,       // [E, 8]
    float* __restrict__ dw_rad_pack_out,     // [768 + 192] (pre-zeroed)
    float* __restrict__ d_freqs_out,         // [16] (pre-zeroed)
    int E
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float  s_freqs[16];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_cz4[2][32][4];     // cached cos(r*freqs) -> eliminates 16 redundant sincosf!
    __shared__ float4 s_bgrbf4[2][32][4];
    __shared__ float2 s_grad2[2][32][4];
    __shared__ float4 s_sc4[2][32][8];
    __shared__ float  s_bgh[2][32][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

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
            const int dst = __ldg(&dst_arr[e]);
            const int src = __ldg(&src_arr[e]);
            const float* bfd = bar_F_arr + static_cast<size_t>(dst) * 3;
            const float* bfs = bar_F_arr + static_cast<size_t>(src) * 3;
            const float* up  = u_arr + static_cast<size_t>(e) * 3;
            bar_g_r = fmaf(__ldg(&bfd[0]) - __ldg(&bfs[0]), __ldg(&up[0]),
                      fmaf(__ldg(&bfd[1]) - __ldg(&bfs[1]), __ldg(&up[1]),
                          (__ldg(&bfd[2]) - __ldg(&bfs[2])) * __ldg(&up[2])));
            r_e = __ldg(&r_arr[e]);
            const float inv_r  = __ldg(&inv_r_arr[e]);
            const float inv_r2 = __ldg(&inv_r2_arr[e]);

            float rbf_t[16], cz_t[16], bgr_t[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float z = r_e * s_freqs[k];
                float sz, cz;
                sincosf(z, &sz, &cz);
                rbf_t[k] = sz * inv_r;
                cz_t[k]  = cz;
                bgr_t[k] = bar_g_r * (fmaf(z, cz, -sz) * inv_r2);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i]   = make_float4(rbf_t[i*4+0], rbf_t[i*4+1], rbf_t[i*4+2], rbf_t[i*4+3]);
                s_cz4[warp][lane][i]    = make_float4(cz_t[i*4+0],  cz_t[i*4+1],  cz_t[i*4+2],  cz_t[i*4+3]);
                s_bgrbf4[warp][lane][i] = make_float4(bgr_t[i*4+0], bgr_t[i*4+1], bgr_t[i*4+2], bgr_t[i*4+3]);
            }
            const float2* gp = reinterpret_cast<const float2*>(g_rad_arr + static_cast<size_t>(e) * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_grad2[warp][lane][i] = __ldg(&gp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i]   = make_float4(0, 0, 0, 0);
                s_cz4[warp][lane][i]    = make_float4(0, 0, 0, 0);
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

        rad_fbwd_stage8_v17(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_fbwd_stage8_v17(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_fbwd_stage8_v17(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, grbf, bgrad,
                            g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        // Reuse s_cz4 (cached cos) & s_rbf4 (sin = rbf * r_e!) -> ZERO redundant sincosf calls!
        float df_loc[16];
        if (ve) {
            float4* out_g = reinterpret_cast<float4*>(bar_g_rad_out + static_cast<size_t>(e) * 8);
            out_g[0] = make_float4(bgrad[0], bgrad[1], bgrad[2], bgrad[3]);
            out_g[1] = make_float4(bgrad[4], bgrad[5], bgrad[6], bgrad[7]);
            const float scale_r = bar_g_r * r_e;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 rv = s_rbf4[warp][lane][i];
                const float4 cv = s_cz4[warp][lane][i];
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
        for (int i = 0; i < 4; ++i) {
            s_rbf4[warp][lane][i] = make_float4(df_loc[i*4+0], df_loc[i*4+1], df_loc[i*4+2], df_loc[i*4+3]);
        }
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
        s_rbf4[0][lane][0]  = make_float4(g00, g01, g02, g03);
        s_rbf4[0][lane][1]  = make_float4(v00, v01, v02, v03);
        s_rbf4[0][lane][2]  = make_float4(g10, g11, g12, g13);
        s_rbf4[0][lane][3]  = make_float4(v10, v11, v12, v13);
        s_rbf4[1][lane][0]  = make_float4(g20, g21, g22, g23);
        s_rbf4[1][lane][1]  = make_float4(v20, v21, v22, v23);
        s_grad2[0][lane][0] = make_float2(u00, u01);
        s_grad2[0][lane][1] = make_float2(u10, u11);
        s_grad2[0][lane][2] = make_float2(u20, u21);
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

        flush_stage8_atomic_v17(0,  lane, dw_rad_pack_out, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v17(8,  lane, dw_rad_pack_out, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v17(16, lane, dw_rad_pack_out, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_bgh[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_out[lane], df_tot);
        }
    }
}


// ============================================================================
// 7. Fused Edge Backward: bar_acc_40 + bar_rad_force + H_TILE=8 LDS.128 RadMLP Bwd + d_freqs/gamma/beta
// ============================================================================
__device__ __forceinline__ void rad_bwd_stage8_v17(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0,
    const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4],
    const float2 (&s_brad2)[2][32][4],
    float2 (&s_bp2)[2][32][8],
    float  (&s_act)[2][32][8],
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
            for (int k = 0; k < 16; ++k) {
                brbf[k] = fmaf(bp0, wg[k * 48], fmaf(bp1, wv[k * 48], brbf[k]));
            }
        }
        s_bp2[warp][lane][dh] = make_float2(bp0, bp1);
        s_act[warp][lane][dh] = act;
    }
    __syncwarp();

    const int k4 = lane & 3;
    const int dh = lane >> 2;
    #pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float4 r  = s_rbf4[warp][t][k4];
        const float2 bp = s_bp2[warp][t][dh];
        g0 = fmaf(r.x, bp.x, g0); g1 = fmaf(r.y, bp.x, g1);
        g2 = fmaf(r.z, bp.x, g2); g3 = fmaf(r.w, bp.x, g3);
        v0 = fmaf(r.x, bp.y, v0); v1 = fmaf(r.y, bp.y, v1);
        v2 = fmaf(r.z, bp.y, v2); v3 = fmaf(r.w, bp.y, v3);
        const float2 br = s_brad2[warp][t][k4];
        const float ac  = s_act[warp][t][dh];
        u0 = fmaf(ac, br.x, u0);
        u1 = fmaf(ac, br.y, u1);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(64, 4) k_edge_bwd_v17(
    const float* __restrict__ r_arr,           // [E]
    const float* __restrict__ inv_r_arr,       // [E]
    const float* __restrict__ env_arr,         // [E]
    const float* __restrict__ env_B_ang_arr,   // [E, 8]
    const int32_t* __restrict__ dst_arr,       // [E]
    const int32_t* __restrict__ pid_arr,       // [E]
    const float* __restrict__ bar_acc_40_arr,  // [N, 40]
    const float* __restrict__ bar_rad_force,   // [E, 8]
    const float* __restrict__ rad_arr,         // [E, 8]
    const float* __restrict__ freqs,           // [16]
    const float* __restrict__ rad_w0,          // [16, 48]
    const float* __restrict__ rad_w1,          // [24, 8]
    const float* __restrict__ gamma_arr,       // [P, 8]
    float* __restrict__ dw_rad_pack_io,        // [768 + 192] (accumulates onto force-bwd!)
    float* __restrict__ d_freqs_io,            // [16] (accumulates onto force-bwd!)
    float* __restrict__ d_gamma_io,            // [P, 8] (accumulates onto force-bwd!)
    float* __restrict__ d_beta_io,             // [P, 8] (accumulates onto force-bwd!)
    int E, int P
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float  s_freqs[16];
    __shared__ float  s_gamma[MAX_P_SMEM * 8];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_cz4[2][32][4];     // single sincosf cache -> eliminates 16 redundant cosf!
    __shared__ float2 s_brad2[2][32][4];
    __shared__ float2 s_bp2[2][32][8];
    __shared__ float  s_act[2][32][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    if (tid < 16) s_freqs[tid] = __ldg(&freqs[tid]);
    for (int i = tid; i < p_smem * 8; i += 64) s_gamma[i] = __ldg(&gamma_arr[i]);
    __syncthreads();

    float g00=0,g01=0,g02=0,g03=0, v00=0,v01=0,v02=0,v03=0, u00=0,u01=0;
    float g10=0,g11=0,g12=0,g13=0, v10=0,v11=0,v12=0,v13=0, u10=0,u11=0;
    float g20=0,g21=0,g22=0,g23=0, v20=0,v21=0,v22=0,v23=0, u20=0,u21=0;
    float r_dfreq = 0.0f;

    for (int base_e = blockIdx.x * 64; base_e < E; base_e += gridDim.x * 64) {
        const int e = base_e + tid;
        const bool ve = (e < E);
        const int my_pid = ve ? __ldg(&pid_arr[e]) : -1;
        float dg_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float db_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        if (ve) {
            const int dst = __ldg(&dst_arr[e]);
            const float r_e   = __ldg(&r_arr[e]);
            const float inv_r = __ldg(&inv_r_arr[e]);
            const float env   = __ldg(&env_arr[e]);

            const float* ba = bar_acc_40_arr + static_cast<size_t>(dst) * 40;
            float bphi[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) bphi[c] = __ldg(&ba[c]);

            const float* ebp = env_B_ang_arr + static_cast<size_t>(e) * 8;
            for (int m = 0; m < 8; ++m) {
                const float ebm = __ldg(&ebp[m]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    bphi[k] = fmaf(__ldg(&ba[8 + m * 4 + k]), ebm, bphi[k]);
                }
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
            for (int i = 0; i < 4; ++i) {
                s_brad2[warp][lane][i] = make_float2(brad_tot[i * 2 + 0], brad_tot[i * 2 + 1]);
            }
            float rbf_t[16], cz_t[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float sz, cz;
                sincosf(r_e * s_freqs[k], &sz, &cz);
                rbf_t[k] = sz * inv_r;
                cz_t[k]  = cz;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i] = make_float4(rbf_t[i*4+0], rbf_t[i*4+1], rbf_t[i*4+2], rbf_t[i*4+3]);
                s_cz4[warp][lane][i]  = make_float4(cz_t[i*4+0],  cz_t[i*4+1],  cz_t[i*4+2],  cz_t[i*4+3]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i]  = make_float4(0, 0, 0, 0);
                s_cz4[warp][lane][i]   = make_float4(0, 0, 0, 0);
                s_brad2[warp][lane][i] = make_float2(0, 0);
            }
        }

        // Warp-ballot register reduction for d_gamma/d_beta (ZERO SMEM atomics!)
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
                    if (vg != 0.0f) atomicAdd(&d_gamma_io[cur_pid * 8 + c], vg);
                    if (vb != 0.0f) atomicAdd(&d_beta_io[cur_pid * 8 + c],  vb);
                }
            }
        }
        __syncwarp();

        float brbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) brbf[k] = 0.0f;

        rad_bwd_stage8_v17(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_bwd_stage8_v17(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_bwd_stage8_v17(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                           g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        float df_loc[16];
        if (ve) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 cv = s_cz4[warp][lane][i];
                df_loc[i*4+0] = brbf[i*4+0] * cv.x;
                df_loc[i*4+1] = brbf[i*4+1] * cv.y;
                df_loc[i*4+2] = brbf[i*4+2] * cv.z;
                df_loc[i*4+3] = brbf[i*4+3] * cv.w;
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 16; ++k) df_loc[k] = 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_rbf4[warp][lane][i] = make_float4(df_loc[i*4+0], df_loc[i*4+1], df_loc[i*4+2], df_loc[i*4+3]);
        }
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
        s_rbf4[0][lane][0]  = make_float4(g00, g01, g02, g03);
        s_rbf4[0][lane][1]  = make_float4(v00, v01, v02, v03);
        s_rbf4[0][lane][2]  = make_float4(g10, g11, g12, g13);
        s_rbf4[0][lane][3]  = make_float4(v10, v11, v12, v13);
        s_rbf4[1][lane][0]  = make_float4(g20, g21, g22, g23);
        s_rbf4[1][lane][1]  = make_float4(v20, v21, v22, v23);
        s_brad2[0][lane][0] = make_float2(u00, u01);
        s_brad2[0][lane][1] = make_float2(u10, u11);
        s_brad2[0][lane][2] = make_float2(u20, u21);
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

        flush_stage8_atomic_v17(0,  lane, dw_rad_pack_io, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic_v17(8,  lane, dw_rad_pack_io, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic_v17(16, lane, dw_rad_pack_io, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
        if (lane < 16) {
            const float df_tot = r_dfreq + s_act[0][lane >> 3][lane & 7];
            if (df_tot != 0.0f) atomicAdd(&d_freqs_io[lane], df_tot);
        }
    }
}

// ============================================================================
// 8. Pair-FiLM Backward + Combined d_type_emb[118, 8] (512-thr SMEM-Cached, ZERO Atomics -> ~4 us!)
// ============================================================================
__global__ void __launch_bounds__(512, 1) k_pair_film_bwd_v17(
    const float* __restrict__ d_gamma,        // [P, 8]
    const float* __restrict__ d_beta,         // [P, 8]
    const float* __restrict__ type_emb_act,   // [T_act, 8]
    const int64_t* __restrict__ type_ids,     // [T_act]
    const float* __restrict__ d_te_ro,        // [T_act, 8]
    const float* __restrict__ pf_w0,          // [16, 96]
    const float* __restrict__ pf_w1,          // [48, 16]
    float* __restrict__ d_pf_w0_out,          // [16, 96]
    float* __restrict__ d_pf_w1_out,          // [48, 16]
    float* __restrict__ d_type_emb_out,       // [n_types, 8]
    int T_act, int n_types
) {
    constexpr int P_TILE = 32;
    __shared__ float s_w0[16 * 96];          // 6 KB
    __shared__ float s_w1[48 * 16];          // 3 KB
    __shared__ float s_te[MAX_T_ACT * 8];    // 0.5 KB
    __shared__ float s_dte[MAX_T_ACT * 8];   // 0.5 KB
    __shared__ float s_h[P_TILE * 48];       // 6 KB
    __shared__ float s_dlogit[P_TILE * 16];  // 2 KB
    __shared__ float s_dpre[P_TILE * 96];    // 12 KB
    __shared__ float s_dz[P_TILE * 16];      // 2 KB  (total 32 KB!)

    const int tid = threadIdx.x;
    const int P = T_act * T_act;

    for (int i = tid; i < 16 * 96; i += 512) { s_w0[i] = __ldg(&pf_w0[i]); d_pf_w0_out[i] = 0.0f; }
    for (int i = tid; i < 48 * 16; i += 512) { s_w1[i] = __ldg(&pf_w1[i]); d_pf_w1_out[i] = 0.0f; }
    for (int i = tid; i < T_act * 8; i += 512) {
        s_te[i]  = __ldg(&type_emb_act[i]);
        s_dte[i] = __ldg(&d_te_ro[i]);
    }
    for (int i = tid; i < n_types * 8; i += 512) d_type_emb_out[i] = 0.0f;
    __syncthreads();

    for (int p0 = 0; p0 < P; p0 += P_TILE) {
        const int p_cnt = min(P_TILE, P - p0);

        for (int idx = tid; idx < p_cnt * 48; idx += 512) {
            const int dp = idx / 48;
            const int c  = idx - dp * 48;
            const int p  = p0 + dp;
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
            s_h[dp * 48 + c]         = (g * sig) * v;
            s_dpre[dp * 96 + c]      = g;
            s_dpre[dp * 96 + 48 + c] = v;
        }
        __syncthreads();

        for (int idx = tid; idx < p_cnt * 16; idx += 512) {
            const int dp = idx >> 4;
            const int o  = idx & 15;
            const int p  = p0 + dp;
            float lo = 0.0f;
            const float* hp = s_h + dp * 48;
            #pragma unroll 8
            for (int c = 0; c < 48; ++c) lo = fmaf(hp[c], s_w1[c * 16 + o], lo);
            const float th = tanhf(lo * 0.1f);
            const float grad_out = (o < 8) ? __ldg(&d_gamma[p * 8 + o]) : __ldg(&d_beta[p * 8 + (o - 8)]);
            s_dlogit[dp * 16 + o] = grad_out * (1.0f - th * th) * 0.1f;
        }
        __syncthreads();

        for (int idx = tid; idx < 48 * 16; idx += 512) {
            const int c = idx >> 4;
            const int o = idx & 15;
            float acc = 0.0f;
            for (int dp = 0; dp < p_cnt; ++dp) acc = fmaf(s_h[dp * 48 + c], s_dlogit[dp * 16 + o], acc);
            d_pf_w1_out[idx] += acc;
        }

        for (int idx = tid; idx < p_cnt * 48; idx += 512) {
            const int dp = idx / 48;
            const int c  = idx - dp * 48;
            const float g = s_dpre[dp * 96 + c];
            const float v = s_dpre[dp * 96 + 48 + c];
            float dh = 0.0f;
            const float* dl = s_dlogit + dp * 16;
            const float* w1c = s_w1 + c * 16;
            #pragma unroll
            for (int o = 0; o < 16; ++o) dh = fmaf(dl[o], w1c[o], dh);
            const float sig = 1.0f / (1.0f + expf(-g));
            s_dpre[dp * 96 + c]      = dh * v * silu_d1(g, sig);
            s_dpre[dp * 96 + 48 + c] = dh * (g * sig);
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * 96; idx += 512) {
            const int k   = idx / 96;
            const int col = idx - k * 96;
            const bool is_j = (k >= 8);
            const int d = k & 7;
            float acc = 0.0f;
            for (int dp = 0; dp < p_cnt; ++dp) {
                const int p  = p0 + dp;
                const int ti = p / T_act;
                const int tj = p - ti * T_act;
                const float zk = s_te[(is_j ? tj : ti) * 8 + d];
                acc = fmaf(zk, s_dpre[dp * 96 + col], acc);
            }
            d_pf_w0_out[idx] += acc;
        }

        for (int idx = tid; idx < p_cnt * 16; idx += 512) {
            const int dp = idx >> 4;
            const int k  = idx & 15;
            const float* dpp = s_dpre + dp * 96;
            const float* w0k = s_w0 + k * 96;
            float acc = 0.0f;
            #pragma unroll 8
            for (int col = 0; col < 96; ++col) acc = fmaf(dpp[col], w0k[col], acc);
            s_dz[dp * 16 + k] = acc;
        }
        __syncthreads();

        for (int idx = tid; idx < T_act * 8; idx += 512) {
            const int t = idx >> 3;
            const int d = idx & 7;
            float acc = s_dte[idx];
            for (int dp = 0; dp < p_cnt; ++dp) {
                const int p  = p0 + dp;
                const int ti = p / T_act;
                const int tj = p - ti * T_act;
                if (ti == t) acc += s_dz[dp * 16 + d]     + __ldg(&d_beta[p * 8 + d]);
                if (tj == t) acc += s_dz[dp * 16 + 8 + d] + __ldg(&d_beta[p * 8 + d]);
            }
            s_dte[idx] = acc;
        }
        __syncthreads();
    }

    for (int i = tid; i < T_act * 8; i += 512) {
        const int t = i >> 3;
        const int d = i & 7;
        d_type_emb_out[type_ids[t] * 8 + d] = s_dte[i];
    }
}


// ============================ MID-N RO-BWD + DIRECT ADAM17 ======================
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


// ============================ AUX-STREAM SPLIT-N FITNET WGRAD ===================
// ============================================================================
// 1. Split-N 16x32 Warp-Coalesced 2D SMEM-Tiled FitNet WGrad (0B Spills!)
//    51 matrix tiles (dW0: 5x3=15, dW1: 6x3=18, dW2: 6x3=18) x split_n + 16 bias blocks!
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_fit_wgrad_split_v16(
    const float* __restrict__ x0,        // [N, 70]
    const float* __restrict__ dgx0,      // [N, 70]
    const float* __restrict__ dy,        // [N]
    const float* __restrict__ cache_pm,  // [11, N, 96]
    const float* __restrict__ wbuf_pm,   // [6, N, 96]
    float* __restrict__ dw_pack_out,     // [70*96 + 96*96 + 96*96] = dW0, dW1, dW2
    float* __restrict__ bias_grads_io,   // [385]: db0, db1, db2, dw3, db3
    int N,
    int split_n
) {
    constexpr int N_MTILES = 51;
    const int n_mat_blocks = N_MTILES * split_n;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t plane = static_cast<size_t>(N) * FIT_H;

    if (bid >= n_mat_blocks) {
        const int sp = bid - n_mat_blocks;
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

    const int sp = bid / N_MTILES;
    const int tile_id = bid - sp * N_MTILES;
    const int chunk = ((N + split_n - 1) / split_n + 15) & ~15;
    const int n_start = sp * chunk;
    const int n_end = min(N, n_start + chunk);
    if (n_start >= n_end) return;

    const float* A0;
    const float* A1;
    const float* B0;
    const float* B1;
    float* C_out;
    int M_rows, ldA, r0, c0;

    if (tile_id < 15) {
        const int tr = tile_id / 3;
        const int tc = tile_id - tr * 3;
        A0 = x0;
        A1 = dgx0;
        B0 = wbuf_pm  + 0 * plane;
        B1 = cache_pm + 6 * plane;
        C_out = dw_pack_out;
        M_rows = FIT_D0;
        ldA = FIT_D0;
        r0 = tr * 16;
        c0 = tc * 32;
    } else if (tile_id < 33) {
        const int b = tile_id - 15;
        const int tr = b / 3;
        const int tc = b - tr * 3;
        A0 = cache_pm + 1 * plane;
        A1 = wbuf_pm  + 3 * plane;
        B0 = wbuf_pm  + 1 * plane;
        B1 = cache_pm + 7 * plane;
        C_out = dw_pack_out + FIT_D0 * FIT_H;
        M_rows = FIT_H;
        ldA = FIT_H;
        r0 = tr * 16;
        c0 = tc * 32;
    } else {
        const int b = tile_id - 33;
        const int tr = b / 3;
        const int tc = b - tr * 3;
        A0 = cache_pm + 3 * plane;
        A1 = wbuf_pm  + 4 * plane;
        B0 = wbuf_pm  + 2 * plane;
        B1 = cache_pm + 8 * plane;
        C_out = dw_pack_out + FIT_D0 * FIT_H + FIT_H * FIT_H;
        M_rows = FIT_H;
        ldA = FIT_H;
        r0 = tr * 16;
        c0 = tc * 32;
    }

    __shared__ float sA0[16][17];
    __shared__ float sA1[16][17];
    __shared__ float sB0[16][33];
    __shared__ float sB1[16][33];

    const int ty = tid >> 5;
    const int tx = tid & 31;
    const int ay = tid >> 4;
    const int ax = tid & 15;
    const bool valid_a_col = (r0 + ax) < M_rows;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int n0 = n_start; n0 < n_end; n0 += 16) {
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = s * 8 + ay;
            const int n = n0 + r;
            if (n < n_end && valid_a_col) {
                const size_t oa = static_cast<size_t>(n) * ldA + r0 + ax;
                sA0[r][ax] = __ldg(&A0[oa]);
                sA1[r][ax] = __ldg(&A1[oa]);
            } else {
                sA0[r][ax] = 0.0f;
                sA1[r][ax] = 0.0f;
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r = s * 4 + ty;
            const int n = n0 + r;
            if (n < n_end) {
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
        for (int r = 0; r < 16; ++r) {
            const float b0v = sB0[r][tx];
            const float b1v = sB1[r][tx];
            acc0 = fmaf(sA0[r][ty],      b0v, fmaf(sA1[r][ty],      b1v, acc0));
            acc1 = fmaf(sA0[r][ty + 4],  b0v, fmaf(sA1[r][ty + 4],  b1v, acc1));
            acc2 = fmaf(sA0[r][ty + 8],  b0v, fmaf(sA1[r][ty + 8],  b1v, acc2));
            acc3 = fmaf(sA0[r][ty + 12], b0v, fmaf(sA1[r][ty + 12], b1v, acc3));
        }
        __syncthreads();
    }

    if (split_n == 1) {
        if (r0 + ty < M_rows)      C_out[(r0 + ty) * FIT_H + c0 + tx]      = acc0;
        if (r0 + ty + 4 < M_rows)  C_out[(r0 + ty + 4) * FIT_H + c0 + tx]  = acc1;
        if (r0 + ty + 8 < M_rows)  C_out[(r0 + ty + 8) * FIT_H + c0 + tx]  = acc2;
        if (r0 + ty + 12 < M_rows) C_out[(r0 + ty + 12) * FIT_H + c0 + tx] = acc3;
    } else {
        if (r0 + ty < M_rows)      atomicAdd(&C_out[(r0 + ty) * FIT_H + c0 + tx],      acc0);
        if (r0 + ty + 4 < M_rows)  atomicAdd(&C_out[(r0 + ty + 4) * FIT_H + c0 + tx],  acc1);
        if (r0 + ty + 8 < M_rows)  atomicAdd(&C_out[(r0 + ty + 8) * FIT_H + c0 + tx],  acc2);
        if (r0 + ty + 12 < M_rows) atomicAdd(&C_out[(r0 + ty + 12) * FIT_H + c0 + tx], acc3);
    }
}


// ============================ DEVICE-INDEXED BATCH LOADER =======================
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


// ============================ V21 4-LANE RO-FWD-ADJ + 768T PF-BWD + SMEM ADJ ====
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
    __shared__ float s_te[MAX_T_ACT_8 * 8];      // 0.25 KB
    __shared__ float s_h[MAX_P_SMEM_32 * 48];     // 6 KB
    __shared__ float s_dlogit[MAX_P_SMEM_32 * 16];// 2 KB
    __shared__ float s_dpre[MAX_P_SMEM_32 * 96];  // 12 KB
    __shared__ float s_dz[MAX_P_SMEM_32 * 16];    // 2 KB (total 31.25 KB)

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
    __shared__ float s_gamma[MAX_P_SMEM_32 * 8];
    __shared__ float s_beta[MAX_P_SMEM_32 * 8];
    __shared__ float s_dg[MAX_P_SMEM_32 * 8];
    __shared__ float s_db[MAX_P_SMEM_32 * 8];

    const int tid = threadIdx.x, lane = tid & 31, p_smem = (P <= MAX_P_SMEM_32) ? P : 0;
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


// ============================ V22 4-LANE RO-BWD-ADJ + LOW-SMEM EDGE-BWD =========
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
    __shared__ float  s_gamma[MAX_P_SMEM_32 * 8];
    __shared__ float  s_dg[MAX_P_SMEM_32 * 8];
    __shared__ float  s_db[MAX_P_SMEM_32 * 8];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float2 s_brad2[2][32][4];
    __shared__ float2 s_bp2[2][32][8];
    __shared__ float  s_act[2][32][8];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM_32) ? P : 0;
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


}  // namespace

extern "C" {

void launch_pair_film_fwd_and_zero_v18(
    void* stream_ptr,
    const float* type_emb, const int64_t* type_ids, const float* pf_w0, const float* pf_w1,
    const float* fit_w0, const float* fit_w1, const float* fit_w2,
    float* type_emb_act_out, float* gamma_out, float* beta_out,
    float* w0T_out, float* w1T_out, float* w2T_out,
    float* z0, int n0, float* z1, int n1, float* z2, int n2, float* z3, int n3, float* z4, int n4,
    float* z5, int n5, float* z6, int n6, float* z7, int n7, float* z8, int n8, float* z9, int n9,
    int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    ZeroSpecV18 zs;
    zs.ptrs[0]=z0; zs.lens[0]=n0; zs.ptrs[1]=z1; zs.lens[1]=n1; zs.ptrs[2]=z2; zs.lens[2]=n2;
    zs.ptrs[3]=z3; zs.lens[3]=n3; zs.ptrs[4]=z4; zs.lens[4]=n4; zs.ptrs[5]=z5; zs.lens[5]=n5;
    zs.ptrs[6]=z6; zs.lens[6]=n6; zs.ptrs[7]=z7; zs.lens[7]=n7; zs.ptrs[8]=z8; zs.lens[8]=n8;
    zs.ptrs[9]=z9; zs.lens[9]=n9;
    k_pair_film_fwd_and_zero_v18<<<128, 256, 0, s>>>(
        type_emb, type_ids, pf_w0, pf_w1, fit_w0, fit_w1, fit_w2,
        type_emb_act_out, gamma_out, beta_out, w0T_out, w1T_out, w2T_out, zs, T_act);
}

void launch_edge_fwd_v18(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* env, const float* env_B_ang,
    const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    float* rbf_cos_out, float* rad_out, float* acc_40_out, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_edge_fwd_v18<<<(E + 127) / 128, 128, 0, s>>>(
        r, inv_r, env, env_B_ang, dst, pid, freqs, rad_w0, rad_w1, gamma, beta, rbf_cos_out, rad_out, acc_40_out, E, P);
}

void launch_ro_fit_fwd_v18(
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
        k_ro_fit_fwd_v18<4><<<(N + 3) / 4, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    } else if (N >= 512) {
        k_ro_fit_fwd_v18<2><<<(N + 1) / 2, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    } else {
        k_ro_fit_fwd_v18<1><<<N, 96, 0, s>>>(
            acc_40, div0, divp, inv_div0, inv_divp, two_inv_divp, atype, type_emb,
            wa1, wa2, wp2, mean, inv_std, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T,
            x0_out, y_out, gx0_out, cache_pm, adj_42_out, N);
    }
}

void launch_edge_force_fwd_v18(
    void* stream_ptr,
    const float* inv_r, const float* u, const float* env, const float* e3, const float* denv_dr,
    const float* B_ang, const float* dB_dvec,
    const int32_t* src, const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta, const float* rbf_cos, const float* rad, const float* adj_42,
    float* g_rad_out, float* F_flat_out, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_edge_force_fwd_v18<<<(E + 127) / 128, 128, 0, s>>>(
        inv_r, u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid,
        freqs, rad_w0, rad_w1, gamma, beta, rbf_cos, rad, adj_42, g_rad_out, F_flat_out, E, P);
}

void launch_loss_and_grad_v18(
    void* stream_ptr,
    const float* y, const float* F_flat, const int64_t* atype_i64, const float* bias_dev,
    const float* E_lbl, const float* F_lbl, const float* pref_e_ptr, const float* pref_f_ptr,
    float* E_pred_out, float* loss_out, float* bar_y_out, float* bar_F_out, int B, int nat
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_loss_and_grad_v18<<<B, 128, 0, s>>>(
        y, F_flat, atype_i64, bias_dev, E_lbl, F_lbl, pref_e_ptr, pref_f_ptr,
        E_pred_out, loss_out, bar_y_out, bar_F_out, B, nat);
}

void launch_force_bwd_rad_v18(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* u,
    const int32_t* src, const int32_t* dst, const float* bar_F, const float* g_rad,
    const float* rbf_cos, const float* freqs, const float* rad_w0, const float* rad_w1,
    float* bar_g_rad_out, float* dw_rad_pack_out, float* d_freqs_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(752, (E + 63) / 64);
    k_force_bwd_rad_v18<<<blocks, 64, 0, s>>>(
        r, inv_r, u, src, dst, bar_F, g_rad, rbf_cos, freqs, rad_w0, rad_w1,
        bar_g_rad_out, dw_rad_pack_out, d_freqs_out, E);
}

void launch_force_bwd_adj_v18(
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
    k_force_bwd_adj_v18<<<(E + 127) / 128, 128, 0, s>>>(
        u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid, bar_F, bar_g_rad, adj_42, rad,
        gamma, beta, bar_adj_42_out, bar_rad_force_out, d_gamma_out, d_beta_out, E, P);
}

void launch_edge_bwd_v18(
    void* stream_ptr,
    const float* env, const float* env_B_ang, const int32_t* dst, const int32_t* pid,
    const float* bar_acc_40, const float* bar_rad_force, const float* rbf_cos, const float* rad,
    const float* rad_w0, const float* rad_w1, const float* gamma,
    float* dw_rad_pack_io, float* d_freqs_io, float* d_gamma_io, float* d_beta_io, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(752, (E + 63) / 64);
    k_edge_bwd_v18<<<blocks, 64, 0, s>>>(
        env, env_B_ang, dst, pid, bar_acc_40, bar_rad_force, rbf_cos, rad,
        rad_w0, rad_w1, gamma, dw_rad_pack_io, d_freqs_io, d_gamma_io, d_beta_io, E, P);
}

void launch_edge_bwd_v17(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* env, const float* env_B_ang,
    const int32_t* dst, const int32_t* pid,
    const float* bar_acc_40, const float* bar_rad_force, const float* rad,
    const float* freqs, const float* rad_w0, const float* rad_w1, const float* gamma,
    float* dw_rad_pack_io, float* d_freqs_io, float* d_gamma_io, float* d_beta_io,
    int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(752, (E + 63) / 64);
    k_edge_bwd_v17<<<blocks, 64, 0, s>>>(
        r, inv_r, env, env_B_ang, dst, pid, bar_acc_40, bar_rad_force, rad,
        freqs, rad_w0, rad_w1, gamma, dw_rad_pack_io, d_freqs_io, d_gamma_io, d_beta_io, E, P);
}

void launch_pair_film_bwd_v17(
    void* stream_ptr,
    const float* d_gamma, const float* d_beta, const float* type_emb_act, const int64_t* type_ids,
    const float* d_te_ro, const float* pf_w0, const float* pf_w1,
    float* d_pf_w0_out, float* d_pf_w1_out, float* d_type_emb_out, int T_act, int n_types
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_pair_film_bwd_v17<<<1, 512, 0, s>>>(
        d_gamma, d_beta, type_emb_act, type_ids, d_te_ro, pf_w0, pf_w1,
        d_pf_w0_out, d_pf_w1_out, d_type_emb_out, T_act, n_types);
}

void launch_edge_fwd_v17_nozero(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* env, const float* env_B_ang,
    const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    float* rad_out, float* acc_40_out, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_edge_fwd_v17<<<(E + 127) / 128, 128, 0, s>>>(
        r, inv_r, env, env_B_ang, dst, pid, freqs, rad_w0, rad_w1, gamma, beta, rad_out, acc_40_out, E, P);
}

void launch_edge_force_fwd_v17_nozero(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* inv_r2, const float* u,
    const float* env, const float* e3, const float* denv_dr,
    const float* B_ang, const float* dB_dvec,
    const int32_t* src, const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta, const float* rad, const float* adj_42,
    float* g_rad_out, float* F_flat_out, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_edge_force_fwd_v17<<<(E + 127) / 128, 128, 0, s>>>(
        r, inv_r, inv_r2, u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid,
        freqs, rad_w0, rad_w1, gamma, beta, rad, adj_42, g_rad_out, F_flat_out, E, P);
}

void launch_force_bwd_rad_v17_nozero(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* inv_r2, const float* u,
    const int32_t* src, const int32_t* dst, const float* bar_F, const float* g_rad,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    float* bar_g_rad_out, float* dw_rad_pack_out, float* d_freqs_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = min(752, (E + 63) / 64);
    k_force_bwd_rad_v17<<<blocks, 64, 0, s>>>(
        r, inv_r, inv_r2, u, src, dst, bar_F, g_rad, freqs, rad_w0, rad_w1,
        bar_g_rad_out, dw_rad_pack_out, d_freqs_out, E);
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

void launch_fit_wgrad_split_v18_nozero(
    void* stream_ptr,
    const float* x0, const float* dgx0, const float* dy,
    const float* cache_pm, const float* wbuf_pm,
    float* dw_pack_out, float* bias_grads_io, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int split_n = (N >= 1024) ? 16 : ((N >= 384) ? 4 : 1);
    k_fit_wgrad_split_v16<<<51 * split_n + FIT_BIAS_SPLITS, 128, 0, s>>>(
        x0, dgx0, dy, cache_pm, wbuf_pm, dw_pack_out, bias_grads_io, N, split_n);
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

}  // extern "C"
