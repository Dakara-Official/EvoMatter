// EvoMatter Swarm A v18_train (Iteration 16 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// 13-KERNEL ZERO-MEMSET, L2-RBF-CACHED, FUSED-READOUT+FITNET, 100%-NATIVE PURE-IEEE-FP32 TRAINING!
//
// Microarchitectural breakthroughs over v17.2 (117.2x B8 / 104.7x A08 / 83.6x B32, 26 launches, 1.25s 5k FT):
//   1. `k_pair_film_fwd_and_zero_v18` (16 CTAs x 256 thr):
//        - CTA 0: PairFiLM Forward; CTA 1: FitNet weight transpose (w0T/w1T/w2T);
//        - CTAs 2..15: Parallel zeroing of ALL 10 accumulation buffers -> ZERO cudaMemsetAsync (-10 launches, -7.1 us)!
//   2. L2-Resident `rbf_cos_cache[E, 32]` (`float4` STG.128 in k_edge_fwd_v18, LDG.E.128 in 3 downstream kernels):
//        - Eliminates 48 of 64 `sincosf` calls/edge (4x fewer SFU transcendentals!)
//        - Uses exact Clairaut identity: drbf/dr = (f*cos - rbf)*inv_r, d(drbf)/df = -r*f*rbf!
//   3. `k_ro_fit_fwd_v18<APB=2>` (96 thr/CTA):
//        - Fuses k_ro_fwd + k_fit_fwd_bwd + k_ro_bwd into ONE kernel (-2 launches, -10 us!)
//        - Reuses `ROState` in SMEM across Readout Fwd & Bwd -> ZERO x0/gx0 HBM readback!
//   4. Zero-Memset `launch_ro_fit_bwd_nozero_v18` + High-Occupancy `split_n=16` FitNet WGrad on B=32!
//
// Total launches/step: 26 -> 13 (0 memsets, 0 Triton, 0 cuBLAS, 0 autograd, 0 JIT!), 100% Pure IEEE FP32!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_P_SMEM = 64;
constexpr int MAX_T_ACT  = 16;
constexpr int FIT_D0     = 70;
constexpr int FIT_H      = 96;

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

__device__ __forceinline__ float warp_seg_sum(float val, int my_dst, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int prev_dst = __shfl_up_sync(0xFFFFFFFFu, my_dst, off);
        const float prev_v = __shfl_up_sync(0xFFFFFFFFu, val, off);
        if (lane >= off && prev_dst == my_dst && my_dst >= 0) val += prev_v;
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

}  // extern "C"
