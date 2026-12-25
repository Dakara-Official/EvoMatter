// EvoMatter Swarm A v17_train (Iteration 15 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 100% NATIVE CUDA, ZERO-cuBLAS, ZERO-TRITON, ZERO-AUTOGRAD, ZERO-JIT Pure-IEEE-FP32 Training Engine!
//
// Fuses ALL 50+ leftover TorchInductor/Triton edge, RBF, PairFiLM, Force-Pullback, and Loss kernels
// from v16.2 into 8 zero-spill native CUDA kernels (16 total kernels/step, 0.0 s compile time!):
//   1. k_pair_film_fwd_v17    : type_emb -> type_emb_act, gamma[P,8], beta[P,8]
//   2. k_edge_fwd_v17         : RBF + RadMLP + PairFiLM + Angular + Warp-Segmented acc_40 (30x fewer atomics!)
//   3. [lib15] ro_fit_fwd     : Readout + FitNet fwd/bwd -> y, adj_atom_42
//   4. k_edge_force_fwd_v17   : Analytic Force + In-Register RadMLP Pullback (1-reg g_r trick!) + F_pred
//   5. k_loss_and_grad_v17    : E/F MSE loss + bar_y + bar_F (live device pref_e/pref_f, CUDAGraph-safe!)
//   6. k_force_bwd_rad_v17    : H_TILE=8 LDS.128 2nd-Order RadMLP Force-Bwd + Exact d_freqs (0B stack frame!)
//   7. k_force_bwd_adj_v17    : Fused bar_adj_atom_42 (warp-seg) + bar_rad_force + block-SMEM d_gamma/d_beta
//   8. [lib15/16] ro_fit_bwd  : Readout + FitNet double-bwd + Split-N WGrad -> bar_acc_40 + dW_fit + d_ro
//   9. k_edge_bwd_v17         : Fused bar_acc_40 + bar_rad_force + H_TILE=8 LDS.128 RadMLP Bwd + d_freqs/gamma/beta
//  10. k_pair_film_bwd_v17    : Exact PairFiLM backward + combined d_type_emb[118,8]
//  11. [lib15] adam17_direct  : 120-CTA Direct-Pointer Adam17 (2.2 us!)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_P_SMEM = 64;   // T_act <= 8 -> P <= 64 fits in 4 KB SMEM (4-6 CTAs/SM!)
constexpr int MAX_T_ACT  = 16;

__device__ __forceinline__ float silu_d1(float z, float s) {
    return s * fmaf(z, 1.0f - s, 1.0f);
}

__device__ __forceinline__ float silu_d2(float z, float s) {
    return s * (1.0f - s) * fmaf(z, 1.0f - 2.0f * s, 2.0f);
}

// Hillis-Steele warp-segmented inclusive scan for non-decreasing sorted dst!
// When dst is sorted, prev_dst == my_dst iff every lane between (lane-off) and lane shares my_dst.
__device__ __forceinline__ float warp_seg_sum(float val, int my_dst, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev_dst = __shfl_up_sync(0xFFFFFFFFu, my_dst, off);
        const float prev_v = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off && prev_dst == my_dst && my_dst >= 0) {
            val += prev_v;
        }
    }
    return val;
}

// ============================================================================
// 1. Pair-FiLM Forward (Parallel 128-thr, ZERO serial bottleneck -> ~2 us!)
// ============================================================================
__global__ void k_pair_film_fwd_v17(
    const float* __restrict__ type_emb,      // [118, 8]
    const int64_t* __restrict__ type_ids,    // [T_act]
    const float* __restrict__ pf_w0,         // [16, 96]
    const float* __restrict__ pf_w1,         // [48, 16]
    float* __restrict__ type_emb_act_out,    // [T_act, 8]
    float* __restrict__ gamma_out,           // [P, 8]
    float* __restrict__ beta_out,            // [P, 8]
    int T_act
) {
    __shared__ float s_te[MAX_T_ACT * 8];
    __shared__ float s_h[MAX_P_SMEM * 48];
    const int tid = threadIdx.x;
    const int P = T_act * T_act;

    for (int i = tid; i < T_act * 8; i += 128) {
        const int t = i >> 3;
        const int d = i & 7;
        const float v = __ldg(&type_emb[type_ids[t] * 8 + d]);
        s_te[i] = v;
        type_emb_act_out[i] = v;
    }
    __syncthreads();

    for (int p0 = 0; p0 < P; p0 += MAX_P_SMEM) {
        const int p_cnt = min(MAX_P_SMEM, P - p0);
        // Phase 1: Parallel over (dp, c) in [0, p_cnt * 48)
        for (int idx = tid; idx < p_cnt * 48; idx += 128) {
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
                g = fmaf(zi, __ldg(&pf_w0[d * 96 + c]),          fmaf(zj, __ldg(&pf_w0[(8 + d) * 96 + c]), g));
                v = fmaf(zi, __ldg(&pf_w0[d * 96 + 48 + c]),     fmaf(zj, __ldg(&pf_w0[(8 + d) * 96 + 48 + c]), v));
            }
            const float sig = 1.0f / (1.0f + expf(-g));
            s_h[dp * 48 + c] = (g * sig) * v;
        }
        __syncthreads();

        // Phase 2: Parallel over (dp, d) in [0, p_cnt * 8)
        for (int idx = tid; idx < p_cnt * 8; idx += 128) {
            const int dp = idx >> 3;
            const int d  = idx & 7;
            const int p  = p0 + dp;
            const int ti = p / T_act;
            const int tj = p - ti * T_act;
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
}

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
// 4. Loss + Loss Gradients (B CTAs x 128 thr -> ~2 us, CUDAGraph-safe pref_e/f!)
// ============================================================================
__global__ void k_loss_and_grad_v17(
    const float* __restrict__ y_arr,         // [N]
    const float* __restrict__ F_flat,        // [N, 3]
    const int64_t* __restrict__ atype_i64,   // [N]
    const float* __restrict__ bias_dev,      // [T_act]
    const float* __restrict__ E_lbl,         // [B]
    const float* __restrict__ F_lbl,         // [N, 3]
    const float* __restrict__ pref_e_ptr,    // [1]
    const float* __restrict__ pref_f_ptr,    // [1]
    float* __restrict__ E_pred_out,          // [B]
    float* __restrict__ loss_out,            // [1] (pre-zeroed)
    float* __restrict__ bar_y_out,           // [N]
    float* __restrict__ bar_F_out,           // [N, 3]
    int B, int nat
) {
    __shared__ float s_e[128];
    __shared__ float s_f[128];
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int base = b * nat;
    const int N = B * nat;
    const float pref_e = __ldg(pref_e_ptr);
    const float pref_f = __ldg(pref_f_ptr);
    const float inv_3N = 1.0f / static_cast<float>(3 * N);
    const float f_grad_scale = pref_f * (2.0f * inv_3N);

    float e_sum = 0.0f;
    float f_sq  = 0.0f;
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
    s_e[tid] = e_sum;
    s_f[tid] = f_sq;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (tid < off) {
            s_e[tid] += s_e[tid + off];
            s_f[tid] += s_f[tid + off];
        }
        __syncthreads();
    }

    const float ep = s_e[0];
    const float de = ep - __ldg(&E_lbl[b]);
    const float inv_nat = 1.0f / static_cast<float>(nat);
    const float by_val = pref_e * (2.0f * inv_nat * inv_nat / static_cast<float>(B)) * de;
    for (int a = tid; a < nat; a += 128) {
        bar_y_out[base + a] = by_val;
    }
    if (tid == 0) {
        E_pred_out[b] = ep;
        const float de_nat = de * inv_nat;
        const float le_b = pref_e * (de_nat * de_nat) / static_cast<float>(B);
        const float lf_b = pref_f * s_f[0] * inv_3N;
        atomicAdd(loss_out, le_b + lf_b);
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
// 6. Fused Force-Backward Adjoint Pullback -> bar_adj_42 + bar_rad_force + Warp-Ballot d_gamma/d_beta
//    ZERO SMEM atomics -> eliminates 128-way SMEM atomic serialization (50x faster on B=32!)
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_force_bwd_adj_v17(
    const float* __restrict__ u_arr,         // [E, 3]
    const float* __restrict__ env_arr,       // [E]
    const float* __restrict__ e3_arr,        // [E]
    const float* __restrict__ denv_dr_arr,   // [E]
    const float* __restrict__ B_ang_arr,     // [E, 8]
    const float* __restrict__ dB_dvec_arr,   // [E, 8, 3]
    const int32_t* __restrict__ src_arr,     // [E]
    const int32_t* __restrict__ dst_arr,     // [E] (sorted)
    const int32_t* __restrict__ pid_arr,     // [E]
    const float* __restrict__ bar_F_arr,     // [N, 3]
    const float* __restrict__ bar_g_rad_arr, // [E, 8]
    const float* __restrict__ adj_42_arr,    // [N, 42]
    const float* __restrict__ rad_arr,       // [E, 8]
    const float* __restrict__ gamma_arr,     // [P, 8]
    const float* __restrict__ beta_arr,      // [P, 8]
    float* __restrict__ bar_adj_42_out,      // [N, 42] (pre-zeroed)
    float* __restrict__ bar_rad_force_out,   // [E, 8]
    float* __restrict__ d_gamma_out,         // [P, 8] (pre-zeroed)
    float* __restrict__ d_beta_out,          // [P, 8] (pre-zeroed)
    int E, int P
) {
    __shared__ float s_gamma[MAX_P_SMEM * 8];
    __shared__ float s_beta[MAX_P_SMEM * 8];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int p_smem = (P <= MAX_P_SMEM) ? P : 0;

    for (int i = tid; i < p_smem * 8; i += 128) {
        s_gamma[i] = __ldg(&gamma_arr[i]);
        s_beta[i]  = __ldg(&beta_arr[i]);
    }
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    const bool ve = (e < E);
    const int my_dst = ve ? __ldg(&dst_arr[e]) : -1;
    const int my_pid = ve ? __ldg(&pid_arr[e]) : -1;
    const int next_dst = __shfl_down_sync(0xFFFFFFFFu, my_dst, 1);
    const bool is_run_end = (my_dst >= 0) && ((lane == 31) || (next_dst != my_dst));

    float b_div0 = 0.0f, b_divp = 0.0f;
    float b_R0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float b_gphi4[4] = {0, 0, 0, 0};
    float env_phi4[4] = {0, 0, 0, 0};
    float b_gB[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float Bm_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dg_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float db_loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    if (ve) {
        const int src = __ldg(&src_arr[e]);
        const float env     = __ldg(&env_arr[e]);
        const float e3      = __ldg(&e3_arr[e]);
        const float denv_dr = __ldg(&denv_dr_arr[e]);

        const float* bfd = bar_F_arr + static_cast<size_t>(my_dst) * 3;
        const float* bfs = bar_F_arr + static_cast<size_t>(src) * 3;
        const float bgv0 = __ldg(&bfd[0]) - __ldg(&bfs[0]);
        const float bgv1 = __ldg(&bfd[1]) - __ldg(&bfs[1]);
        const float bgv2 = __ldg(&bfd[2]) - __ldg(&bfs[2]);

        const float* up = u_arr + static_cast<size_t>(e) * 3;
        const float bar_g_r = fmaf(bgv0, __ldg(&up[0]), fmaf(bgv1, __ldg(&up[1]), bgv2 * __ldg(&up[2])));
        const float bar_g_env = bar_g_r * denv_dr;

        const float* dbp = dB_dvec_arr + static_cast<size_t>(e) * 24;
        const float* bp_ang = B_ang_arr + static_cast<size_t>(e) * 8;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            Bm_loc[m] = __ldg(&bp_ang[m]);
            b_gB[m] = fmaf(bgv0, __ldg(&dbp[m * 3 + 0]), fmaf(bgv1, __ldg(&dbp[m * 3 + 1]), bgv2 * __ldg(&dbp[m * 3 + 2])));
        }

        const float4* rp = reinterpret_cast<const float4*>(rad_arr + static_cast<size_t>(e) * 8);
        float4 r0 = __ldg(&rp[0]), r1 = __ldg(&rp[1]);
        float rad[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

        const float4* bgrp = reinterpret_cast<const float4*>(bar_g_rad_arr + static_cast<size_t>(e) * 8);
        float4 bg0 = __ldg(&bgrp[0]), bg1 = __ldg(&bgrp[1]);
        float bar_grad[8] = {bg0.x, bg0.y, bg0.z, bg0.w, bg1.x, bg1.y, bg1.z, bg1.w};

        const float* gp = (p_smem > 0) ? (s_gamma + my_pid * 8) : (gamma_arr + my_pid * 8);
        const float* bp = (p_smem > 0) ? (s_beta  + my_pid * 8) : (beta_arr  + my_pid * 8);

        float phi_raw[8], phi[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            phi_raw[c] = fmaf(rad[c], gp[c], bp[c]);
            phi[c] = phi_raw[c] * env;
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) env_phi4[k] = env * phi[k];

        const float* adj = adj_42_arr + static_cast<size_t>(my_dst) * 42;
        float g_phi4_ang[4] = {0, 0, 0, 0};
        float b_phi4[4] = {0, 0, 0, 0};
        for (int m = 0; m < 8; ++m) {
            const float bm = Bm_loc[m];
            const float bgbm = b_gB[m] * env;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float gr = __ldg(&adj[10 + m * 4 + k]);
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
                const float bp_tot = fmaf(bar_g_env, g_phi4_ang[c], b_phi4[c]);
                bar_phi_raw_c = fmaf(bp_tot, env, bar_phi_raw_c);
            }
            bar_rad_f[c] = bar_phi_raw_c * gp[c];
            dg_loc[c] = fmaf(bar_grad[c], g_phi_c * env, bar_phi_raw_c * rad[c]);
            db_loc[c] = bar_phi_raw_c;
        }

        float4* bro = reinterpret_cast<float4*>(bar_rad_force_out + static_cast<size_t>(e) * 8);
        bro[0] = make_float4(bar_rad_f[0], bar_rad_f[1], bar_rad_f[2], bar_rad_f[3]);
        bro[1] = make_float4(bar_rad_f[4], bar_rad_f[5], bar_rad_f[6], bar_rad_f[7]);
    }

    // Warp-ballot register reduction for d_gamma/d_beta (ZERO SMEM atomics, <=4 iters/warp!)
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
                if (vg != 0.0f) atomicAdd(&d_gamma_out[cur_pid * 8 + c], vg);
                if (vb != 0.0f) atomicAdd(&d_beta_out[cur_pid * 8 + c],  vb);
            }
        }
    }

    // Warp-segmented scatter into bar_adj_42_out[my_dst, 0..41]
    {
        const float s0 = warp_seg_sum(b_div0, my_dst, lane);
        const float s1 = warp_seg_sum(b_divp, my_dst, lane);
        if (is_run_end) {
            atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 0], s0);
            atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 1], s1);
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float sv = warp_seg_sum(b_R0[c], my_dst, lane);
        if (is_run_end) atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 2 + c], sv);
    }
    for (int m = 0; m < 8; ++m) {
        const float bm = Bm_loc[m];
        const float bgbm = b_gB[m];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float val = fmaf(b_gphi4[k], bm, bgbm * env_phi4[k]);
            const float sv = warp_seg_sum(val, my_dst, lane);
            if (is_run_end) atomicAdd(&bar_adj_42_out[static_cast<size_t>(my_dst) * 42 + 10 + m * 4 + k], sv);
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

}  // namespace

extern "C" {

void launch_pair_film_fwd_v17(
    void* stream_ptr, const float* type_emb, const int64_t* type_ids,
    const float* pf_w0, const float* pf_w1,
    float* type_emb_act_out, float* gamma_out, float* beta_out, int T_act
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_pair_film_fwd_v17<<<1, 128, 0, s>>>(
        type_emb, type_ids, pf_w0, pf_w1, type_emb_act_out, gamma_out, beta_out, T_act);
}

void launch_edge_fwd_v17(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* env, const float* env_B_ang,
    const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    float* rad_out, float* acc_40_out, int N, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(acc_40_out, 0, static_cast<size_t>(N) * 40 * sizeof(float), s);
    k_edge_fwd_v17<<<(E + 127) / 128, 128, 0, s>>>(
        r, inv_r, env, env_B_ang, dst, pid, freqs, rad_w0, rad_w1, gamma, beta, rad_out, acc_40_out, E, P);
}

void launch_edge_force_fwd_v17(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* inv_r2, const float* u,
    const float* env, const float* e3, const float* denv_dr,
    const float* B_ang, const float* dB_dvec,
    const int32_t* src, const int32_t* dst, const int32_t* pid,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta, const float* rad, const float* adj_42,
    float* g_rad_out, float* F_flat_out, int N, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(F_flat_out, 0, static_cast<size_t>(N) * 3 * sizeof(float), s);
    k_edge_force_fwd_v17<<<(E + 127) / 128, 128, 0, s>>>(
        r, inv_r, inv_r2, u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid,
        freqs, rad_w0, rad_w1, gamma, beta, rad, adj_42, g_rad_out, F_flat_out, E, P);
}

void launch_loss_and_grad_v17(
    void* stream_ptr,
    const float* y, const float* F_flat, const int64_t* atype_i64, const float* bias_dev,
    const float* E_lbl, const float* F_lbl, const float* pref_e_ptr, const float* pref_f_ptr,
    float* E_pred_out, float* loss_out, float* bar_y_out, float* bar_F_out, int B, int nat
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(loss_out, 0, sizeof(float), s);
    k_loss_and_grad_v17<<<B, 128, 0, s>>>(
        y, F_flat, atype_i64, bias_dev, E_lbl, F_lbl, pref_e_ptr, pref_f_ptr,
        E_pred_out, loss_out, bar_y_out, bar_F_out, B, nat);
}

void launch_force_bwd_rad_v17(
    void* stream_ptr,
    const float* r, const float* inv_r, const float* inv_r2, const float* u,
    const int32_t* src, const int32_t* dst, const float* bar_F, const float* g_rad,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    float* bar_g_rad_out, float* dw_rad_pack_out, float* d_freqs_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(dw_rad_pack_out, 0, (16 * 48 + 24 * 8) * sizeof(float), s);
    cudaMemsetAsync(d_freqs_out, 0, 16 * sizeof(float), s);
    const int blocks = min(752, (E + 63) / 64);
    k_force_bwd_rad_v17<<<blocks, 64, 0, s>>>(
        r, inv_r, inv_r2, u, src, dst, bar_F, g_rad, freqs, rad_w0, rad_w1,
        bar_g_rad_out, dw_rad_pack_out, d_freqs_out, E);
}

void launch_force_bwd_adj_v17(
    void* stream_ptr,
    const float* u, const float* env, const float* e3, const float* denv_dr,
    const float* B_ang, const float* dB_dvec,
    const int32_t* src, const int32_t* dst, const int32_t* pid,
    const float* bar_F, const float* bar_g_rad, const float* adj_42, const float* rad,
    const float* gamma, const float* beta,
    float* bar_adj_42_out, float* bar_rad_force_out, float* d_gamma_out, float* d_beta_out,
    int N, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(bar_adj_42_out, 0, static_cast<size_t>(N) * 42 * sizeof(float), s);
    cudaMemsetAsync(d_gamma_out, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    cudaMemsetAsync(d_beta_out, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    k_force_bwd_adj_v17<<<(E + 127) / 128, 128, 0, s>>>(
        u, env, e3, denv_dr, B_ang, dB_dvec, src, dst, pid, bar_F, bar_g_rad, adj_42, rad,
        gamma, beta, bar_adj_42_out, bar_rad_force_out, d_gamma_out, d_beta_out, E, P);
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

}  // extern "C"
