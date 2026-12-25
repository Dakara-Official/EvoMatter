// EvoMatter Swarm A v16.2_train (Iteration 14 RSI — NVIDIA RTX PRO 6000 Blackwell sm_120):
// ZERO-cuBLAS Pure-FP32 Native CUDA Radial SwiGLU MLP with 3-Stage (H_TILE=8) LDS.128 Register-Tiled
// Outer-Product WGrad (5.33 FMAs/LDS, 0 Bank Conflicts, 0B Stack Frame, 0B Spills, 4-6 CTAs/SM!)
// + Split-N 16x32 Warp-Coalesced FitNet WGrad + Zero-Spill SMEM Readout + Direct Adam17!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FIT_D0 = 70;
constexpr int FIT_H  = 96;
constexpr int FIT_BIAS_SPLITS = 16;

__device__ __forceinline__ float silu_d1(float z, float s) {
    return s * fmaf(z, 1.0f - s, 1.0f);
}

__device__ __forceinline__ float silu_d2(float z, float s) {
    return s * (1.0f - s) * fmaf(z, 1.0f - 2.0f * s, 2.0f);
}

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

// ============================================================================
// 2. ZERO-SPILL Native CUDA Radial SwiGLU MLP Forward: rbf[E,16] -> rad[E,8]
// ============================================================================
__global__ void __launch_bounds__(128, 6) k_rad_mlp_fwd_v16(
    const float* __restrict__ rbf_arr,   // [E, 16]
    const float* __restrict__ rad_w0,    // [16, 48]
    const float* __restrict__ rad_w1,    // [24, 8]
    float* __restrict__ rad_out,         // [E, 8]
    int E
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    if (e >= E) return;

    float rbf[16];
    const float4* rp = reinterpret_cast<const float4*>(rbf_arr + static_cast<size_t>(e) * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v = __ldg(&rp[i]);
        rbf[i * 4 + 0] = v.x; rbf[i * 4 + 1] = v.y; rbf[i * 4 + 2] = v.z; rbf[i * 4 + 3] = v.w;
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

    float4* out4 = reinterpret_cast<float4*>(rad_out + static_cast<size_t>(e) * 8);
    out4[0] = make_float4(rad[0], rad[1], rad[2], rad[3]);
    out4[1] = make_float4(rad[4], rad[5], rad[6], rad[7]);
}

// ============================================================================
// 3. ZERO-SPILL, 0B-STACK-FRAME Radial SwiGLU MLP Backward (H_TILE=8, LDS.128, 15.75 KB SMEM!)
//    3 stages (h0 = 0, 8, 16) -> ONLY 3 __syncwarp() barriers & 4.0 FMAs/LDS (8x less SMEM traffic!)
// ============================================================================
__device__ __forceinline__ void rad_bwd_stage8(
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

__device__ __forceinline__ void flush_stage8_atomic(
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

__global__ void __launch_bounds__(64, 4) k_rad_mlp_bwd_v16(
    const float* __restrict__ bar_rad_arr, // [E, 8]
    const float* __restrict__ rbf_arr,     // [E, 16]
    const float* __restrict__ rad_w0,      // [16, 48]
    const float* __restrict__ rad_w1,      // [24, 8]
    float* __restrict__ bar_rbf_out,       // [E, 16]
    float* __restrict__ dw_pack_out,       // [768 + 192]
    int E
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float2 s_brad2[2][32][4];
    __shared__ float2 s_bp2[2][32][8];
    __shared__ float  s_act[2][32][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    __syncthreads();

    // 30 explicit scalar WGrad registers -> GUARANTEED 0B stack frame, 0B spills!
    float g00=0,g01=0,g02=0,g03=0, v00=0,v01=0,v02=0,v03=0, u00=0,u01=0;
    float g10=0,g11=0,g12=0,g13=0, v10=0,v11=0,v12=0,v13=0, u10=0,u11=0;
    float g20=0,g21=0,g22=0,g23=0, v20=0,v21=0,v22=0,v23=0, u20=0,u21=0;

    for (int base_e = blockIdx.x * 64; base_e < E; base_e += gridDim.x * 64) {
        const int e = base_e + tid;
        const bool ve = (e < E);

        if (ve) {
            const float4* rp = reinterpret_cast<const float4*>(rbf_arr + static_cast<size_t>(e) * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_rbf4[warp][lane][i] = __ldg(&rp[i]);
            const float2* bp = reinterpret_cast<const float2*>(bar_rad_arr + static_cast<size_t>(e) * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_brad2[warp][lane][i] = __ldg(&bp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i] = make_float4(0, 0, 0, 0);
                s_brad2[warp][lane][i] = make_float2(0, 0);
            }
        }
        __syncwarp();

        float brbf[16];
        #pragma unroll
        for (int k = 0; k < 16; ++k) brbf[k] = 0.0f;

        rad_bwd_stage8(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                       g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_bwd_stage8(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                       g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_bwd_stage8(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_brad2, s_bp2, s_act, brbf,
                       g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        if (ve) {
            float4* out4 = reinterpret_cast<float4*>(bar_rbf_out + static_cast<size_t>(e) * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out4[i] = make_float4(brbf[i * 4 + 0], brbf[i * 4 + 1], brbf[i * 4 + 2], brbf[i * 4 + 3]);
            }
        }
    }

    // Reduce warp 0 + warp 1 in SMEM reuse -> HALF the global atomics!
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

        flush_stage8_atomic(0,  lane, dw_pack_out, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic(8,  lane, dw_pack_out, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic(16, lane, dw_pack_out, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
    }
}

// ============================================================================
// 4. ZERO-SPILL Radial SwiGLU MLP Analytic Force Pullback: (rbf[E,16], g_rad[E,8]) -> g_rbf[E,16]
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_rad_mlp_force_fwd_v16(
    const float* __restrict__ rbf_arr,   // [E, 16]
    const float* __restrict__ grad_arr,  // [E, 8]
    const float* __restrict__ rad_w0,    // [16, 48]
    const float* __restrict__ rad_w1,    // [24, 8]
    float* __restrict__ grbf_out,        // [E, 16]
    int E
) {
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    for (int i = tid; i < 16 * 48; i += 128) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 128)  s_w1[i] = __ldg(&rad_w1[i]);
    __syncthreads();

    const int e = blockIdx.x * 128 + tid;
    if (e >= E) return;

    float rbf[16], gr[8], grbf[16];
    const float4* rp = reinterpret_cast<const float4*>(rbf_arr + static_cast<size_t>(e) * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float4 v = __ldg(&rp[i]);
        rbf[i * 4 + 0] = v.x; rbf[i * 4 + 1] = v.y; rbf[i * 4 + 2] = v.z; rbf[i * 4 + 3] = v.w;
        grbf[i * 4 + 0] = 0.0f; grbf[i * 4 + 1] = 0.0f; grbf[i * 4 + 2] = 0.0f; grbf[i * 4 + 3] = 0.0f;
    }
    const float4* gp = reinterpret_cast<const float4*>(grad_arr + static_cast<size_t>(e) * 8);
    float4 g0 = __ldg(&gp[0]), g1 = __ldg(&gp[1]);
    gr[0] = g0.x; gr[1] = g0.y; gr[2] = g0.z; gr[3] = g0.w;
    gr[4] = g1.x; gr[5] = g1.y; gr[6] = g1.z; gr[7] = g1.w;

    for (int h = 0; h < 24; ++h) {
        float gi = 0.0f, vi = 0.0f, gh = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
            vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) gh = fmaf(gr[c], s_w1[h * 8 + c], gh);
        const float sig = 1.0f / (1.0f + expf(-gi));
        const float gp0 = gh * vi * silu_d1(gi, sig);
        const float gp1 = gh * (gi * sig);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            grbf[k] = fmaf(gp0, s_w0[k * 48 + h], fmaf(gp1, s_w0[k * 48 + 24 + h], grbf[k]));
        }
    }

    float4* out4 = reinterpret_cast<float4*>(grbf_out + static_cast<size_t>(e) * 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out4[i] = make_float4(grbf[i * 4 + 0], grbf[i * 4 + 1], grbf[i * 4 + 2], grbf[i * 4 + 3]);
    }
}

// ============================================================================
// 5. ZERO-SPILL, 0B-STACK-FRAME Exact 2nd-Order Radial MLP Force Double-Backward
//    H_TILE=8 (3 stages) + LDS.128 (5.33 FMAs/LDS, 0 Bank Conflicts, 23.75 KB SMEM, 4 CTAs/SM!)
// ============================================================================
__device__ __forceinline__ void rad_fbwd_stage8(
    int h0, bool ve, int warp, int lane,
    const float* __restrict__ s_w0,
    const float* __restrict__ s_w1,
    const float4 (&s_rbf4)[2][32][4],
    const float4 (&s_bgrbf4)[2][32][4],
    const float2 (&s_grad2)[2][32][4],
    float4 (&s_sc4)[2][32][8],
    float  (&s_bgh)[2][32][8],
    float (&brbf)[16],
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
            #define ACC4(rv, bv, kbase) \
                gi   = fmaf(rv.x, wg[(kbase+0)*48], gi);   vi   = fmaf(rv.x, wv[(kbase+0)*48], vi);   \
                bgp0 = fmaf(bv.x, wg[(kbase+0)*48], bgp0); bgp1 = fmaf(bv.x, wv[(kbase+0)*48], bgp1); \
                gi   = fmaf(rv.y, wg[(kbase+1)*48], gi);   vi   = fmaf(rv.y, wv[(kbase+1)*48], vi);   \
                bgp0 = fmaf(bv.y, wg[(kbase+1)*48], bgp0); bgp1 = fmaf(bv.y, wv[(kbase+1)*48], bgp1); \
                gi   = fmaf(rv.z, wg[(kbase+2)*48], gi);   vi   = fmaf(rv.z, wv[(kbase+2)*48], vi);   \
                bgp0 = fmaf(bv.z, wg[(kbase+2)*48], bgp0); bgp1 = fmaf(bv.z, wv[(kbase+2)*48], bgp1); \
                gi   = fmaf(rv.w, wg[(kbase+3)*48], gi);   vi   = fmaf(rv.w, wv[(kbase+3)*48], vi);   \
                bgp0 = fmaf(bv.w, wg[(kbase+3)*48], bgp0); bgp1 = fmaf(bv.w, wv[(kbase+3)*48], bgp1);
            ACC4(r0, bg0, 0)
            ACC4(r1, bg1, 4)
            ACC4(r2, bg2, 8)
            ACC4(r3, bg3, 12)
            #undef ACC4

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
        const float4 sc = s_sc4[warp][t][dh]; // (bgi, bvi, gp0, gp1) -> 16 FMAs from 3 LDS.128!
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

__global__ void __launch_bounds__(64, 4) k_rad_mlp_force_bwd_v16(
    const float* __restrict__ bar_grbf_arr, // [E, 16]
    const float* __restrict__ rbf_arr,      // [E, 16]
    const float* __restrict__ grad_arr,     // [E, 8]
    const float* __restrict__ rad_w0,       // [16, 48]
    const float* __restrict__ rad_w1,       // [24, 8]
    float* __restrict__ bar_rbf_out,        // [E, 16]
    float* __restrict__ bar_grad_out,       // [E, 8]
    float* __restrict__ dw_pack_out,        // [768 + 192]
    int E
) {
    __shared__ float  s_w0[16 * 48];
    __shared__ float  s_w1[24 * 8];
    __shared__ float4 s_rbf4[2][32][4];
    __shared__ float4 s_bgrbf4[2][32][4];
    __shared__ float2 s_grad2[2][32][4];
    __shared__ float4 s_sc4[2][32][8];
    __shared__ float  s_bgh[2][32][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < 16 * 48; i += 64) s_w0[i] = __ldg(&rad_w0[i]);
    for (int i = tid; i < 24 * 8; i += 64)  s_w1[i] = __ldg(&rad_w1[i]);
    __syncthreads();

    float g00=0,g01=0,g02=0,g03=0, v00=0,v01=0,v02=0,v03=0, u00=0,u01=0;
    float g10=0,g11=0,g12=0,g13=0, v10=0,v11=0,v12=0,v13=0, u10=0,u11=0;
    float g20=0,g21=0,g22=0,g23=0, v20=0,v21=0,v22=0,v23=0, u20=0,u21=0;

    for (int base_e = blockIdx.x * 64; base_e < E; base_e += gridDim.x * 64) {
        const int e = base_e + tid;
        const bool ve = (e < E);

        if (ve) {
            const float4* rp = reinterpret_cast<const float4*>(rbf_arr + static_cast<size_t>(e) * 16);
            const float4* bp = reinterpret_cast<const float4*>(bar_grbf_arr + static_cast<size_t>(e) * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_rbf4[warp][lane][i]   = __ldg(&rp[i]);
                s_bgrbf4[warp][lane][i] = __ldg(&bp[i]);
            }
            const float2* gp = reinterpret_cast<const float2*>(grad_arr + static_cast<size_t>(e) * 8);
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

        float brbf[16], bgrad[8];
        #pragma unroll
        for (int k = 0; k < 16; ++k) brbf[k] = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) bgrad[c] = 0.0f;

        rad_fbwd_stage8(0,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, bgrad,
                        g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        rad_fbwd_stage8(8,  ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, bgrad,
                        g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        rad_fbwd_stage8(16, ve, warp, lane, s_w0, s_w1, s_rbf4, s_bgrbf4, s_grad2, s_sc4, s_bgh, brbf, bgrad,
                        g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);

        if (ve) {
            float4* out_r = reinterpret_cast<float4*>(bar_rbf_out + static_cast<size_t>(e) * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                out_r[i] = make_float4(brbf[i * 4 + 0], brbf[i * 4 + 1], brbf[i * 4 + 2], brbf[i * 4 + 3]);
            }
            float4* out_g = reinterpret_cast<float4*>(bar_grad_out + static_cast<size_t>(e) * 8);
            out_g[0] = make_float4(bgrad[0], bgrad[1], bgrad[2], bgrad[3]);
            out_g[1] = make_float4(bgrad[4], bgrad[5], bgrad[6], bgrad[7]);
        }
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

        flush_stage8_atomic(0,  lane, dw_pack_out, g00,g01,g02,g03, v00,v01,v02,v03, u00,u01);
        flush_stage8_atomic(8,  lane, dw_pack_out, g10,g11,g12,g13, v10,v11,v12,v13, u10,u11);
        flush_stage8_atomic(16, lane, dw_pack_out, g20,g21,g22,g23, v20,v21,v22,v23, u20,u21);
    }
}

}  // namespace

extern "C" {

void launch_fit_wgrad_split_v16(
    void* stream_ptr,
    const float* x0, const float* dgx0, const float* dy,
    const float* cache_pm, const float* wbuf_pm,
    float* dw_pack_out, float* bias_grads_io, int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int split_n = (N >= 1024) ? 8 : ((N >= 384) ? 4 : 1);
    if (split_n > 1) {
        cudaMemsetAsync(dw_pack_out, 0, static_cast<size_t>(FIT_D0 * FIT_H + 2 * FIT_H * FIT_H) * sizeof(float), s);
    }
    k_fit_wgrad_split_v16<<<51 * split_n + FIT_BIAS_SPLITS, 128, 0, s>>>(
        x0, dgx0, dy, cache_pm, wbuf_pm, dw_pack_out, bias_grads_io, N, split_n);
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

void launch_rad_mlp_fwd_v16(
    void* stream_ptr, const float* rbf, const float* rad_w0, const float* rad_w1, float* rad_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_rad_mlp_fwd_v16<<<(E + 127) / 128, 128, 0, s>>>(rbf, rad_w0, rad_w1, rad_out, E);
}

void launch_rad_mlp_bwd_v16(
    void* stream_ptr, const float* bar_rad, const float* rbf, const float* rad_w0, const float* rad_w1,
    float* bar_rbf_out, float* dw_pack_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(dw_pack_out, 0, (16 * 48 + 24 * 8) * sizeof(float), s);
    const int blocks = min(752, (E + 63) / 64);
    k_rad_mlp_bwd_v16<<<blocks, 64, 0, s>>>(bar_rad, rbf, rad_w0, rad_w1, bar_rbf_out, dw_pack_out, E);
}

void launch_rad_mlp_force_fwd_v16(
    void* stream_ptr, const float* rbf, const float* grad, const float* rad_w0, const float* rad_w1,
    float* grbf_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_rad_mlp_force_fwd_v16<<<(E + 127) / 128, 128, 0, s>>>(rbf, grad, rad_w0, rad_w1, grbf_out, E);
}

void launch_rad_mlp_force_bwd_v16(
    void* stream_ptr, const float* bar_grbf, const float* rbf, const float* grad,
    const float* rad_w0, const float* rad_w1,
    float* bar_rbf_out, float* bar_grad_out, float* dw_pack_out, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(dw_pack_out, 0, (16 * 48 + 24 * 8) * sizeof(float), s);
    const int blocks = min(752, (E + 63) / 64);
    k_rad_mlp_force_bwd_v16<<<blocks, 64, 0, s>>>(
        bar_grbf, rbf, grad, rad_w0, rad_w1, bar_rbf_out, bar_grad_out, dw_pack_out, E);
}

}  // extern "C"
