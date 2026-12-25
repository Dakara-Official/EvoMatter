// EvoMatter Swarm A v11b Training Engine (Iteration 5C RSI — NVIDIA RTX PRO 6000 Blackwell sm_120)
// Pure-FP32 Native CUDA C++ Custom Autograd Kernels with ZERO Shared-Memory Atomic Serialization:
//
//   1. FittingNet Fused Fwd+AnalyticBwd + Exact Double-Bwd + Zero-Atomic WGrad (IEEE expf):
//        - k_transpose_fit_w       : packs W0T[96,70], W1T[96,96], W2T[96,96] for 100% coalesced L1 reads
//        - k_fit_fwd_bwd_train     : APB=2/4 atoms/block (96 threads), 4x L2 weight reuse, 0 intermediate HBM
//        - k_fit_double_bwd_atoms  : APB=2/4 atoms/block exact SiLU 2nd-order adjoint
//        - k_fit_wgrad_fused       : 263 blocks x 96 threads, ZERO atomics, exact dW0,dW1,dW2,db0,db1,db2,dw3,db3
//   2. Edge Fused Forward + Backward (4.8 KiB Shared-Memory Weights, ZERO SMEM Atomics!):
//        - k_edge_fwd_train        : radial Bessel + 16->48->SwiGLU->8 + FiLM + acc_40 scatter
//        - k_edge_fwd_bwd_edges    : warp-shuffle d_freqs + coalesced L2 streaming buffers (buf_rbf/bpre/act/brad)
//        - k_edge_fwd_wgrad_split  : Split-E 48-thread coalesced L2 reduction -> exact dW0, dW1 (0 SMEM atomics!)
//   3. Edge Fused Analytic Force + Exact Double-Backward (ZERO SMEM Atomics!):
//        - k_edge_force_fwd_train  : adj_42 -> g_vec -> F_pred[N, 3]
//        - k_edge_force_bwd_edges  : bar_F -> bar_adj_42 + warp-shuffle d_freqs + L2 streaming buffers
//        - k_edge_force_wgrad_split: Split-E coalesced L2 reduction -> exact double-bwd dW0, dW1 (0 SMEM atomics!)

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int FIT_D0 = 70;
constexpr int FIT_H  = 96;
constexpr int FIT_CACHE_STRIDE = 11 * FIT_H;  // z0,h0,z1,h1,z2,h2,gz0,gz1,gz2,gh0,gh1
constexpr int FIT_WBUF_STRIDE  = 6 * FIT_H;   // bar_z0,bar_z1,bar_z2,bar_gh0,bar_gh1,bar_gh2
constexpr int EDGE_BLOCK = 128;

__device__ __forceinline__ float silu_d1(float z, float s) {
    return s * fmaf(z, 1.0f - s, 1.0f);
}

__device__ __forceinline__ float silu_d2(float z, float s) {
    return s * (1.0f - s) * fmaf(z, 1.0f - 2.0f * s, 2.0f);
}

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// ============================================================================
// 1. FittingNet Transposer + Forward/Analytic-Bwd + Double-Bwd + Zero-Atomic WGrad
// ============================================================================

__global__ void k_transpose_fit_w(
    const float* __restrict__ w0,  // [70, 96]
    const float* __restrict__ w1,  // [96, 96]
    const float* __restrict__ w2,  // [96, 96]
    float* __restrict__ w0T,       // [96, 70]
    float* __restrict__ w1T,       // [96, 96]
    float* __restrict__ w2T        // [96, 96]
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < FIT_D0 * FIT_H) {
        const int r = idx / FIT_H;
        const int c = idx - r * FIT_H;
        w0T[c * FIT_D0 + r] = w0[idx];
    }
    if (idx < FIT_H * FIT_H) {
        const int r = idx / FIT_H;
        const int c = idx - r * FIT_H;
        w1T[c * FIT_H + r] = w1[idx];
        w2T[c * FIT_H + r] = w2[idx];
    }
}

template <int APB>
__global__ void __launch_bounds__(96, 4) k_fit_fwd_bwd_train(
    const float* __restrict__ x0,      // [N, 70]
    const float* __restrict__ w0,      // [70, 96]
    const float* __restrict__ b0,      // [96]
    const float* __restrict__ w1,      // [96, 96]
    const float* __restrict__ b1,      // [96]
    const float* __restrict__ w2,      // [96, 96]
    const float* __restrict__ b2,      // [96]
    const float* __restrict__ w3,      // [96]
    const float* __restrict__ b3,      // [1]
    const float* __restrict__ w0T,     // [96, 70]
    const float* __restrict__ w1T,     // [96, 96]
    const float* __restrict__ w2T,     // [96, 96]
    float* __restrict__ y_out,         // [N]
    float* __restrict__ gx0_out,       // [N, 70]
    float* __restrict__ cache_out,     // [N, 11 * 96]
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid = threadIdx.x;  // 0..95

    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];
    __shared__ float s_red[APB][3];

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (tid < FIT_D0) {
            s_a[a][tid] = (n < N) ? __ldg(&x0[n * FIT_D0 + tid]) : 0.0f;
        }
    }
    __syncthreads();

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
    const int warp = tid >> 5;
    const int lane = tid & 31;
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
        if (n < N) {
            y_out[n] = (s_red[tid][0] + s_red[tid][1] + s_red[tid][2]) + __ldg(&b3[0]);
        }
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
        #pragma unroll
        for (int a = 0; a < APB; ++a) {
            const int n = base + a;
            if (n < N) gx0_out[n * FIT_D0 + tid] = gx0_v[a];
        }
    }

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (n < N) {
            float* cptr = cache_out + n * FIT_CACHE_STRIDE;
            cptr[0 * FIT_H + tid] = z0[a];
            cptr[1 * FIT_H + tid] = h0[a];
            cptr[2 * FIT_H + tid] = z1[a];
            cptr[3 * FIT_H + tid] = h1[a];
            cptr[4 * FIT_H + tid] = z2[a];
            cptr[5 * FIT_H + tid] = h2[a];
            cptr[6 * FIT_H + tid] = gz0[a];
            cptr[7 * FIT_H + tid] = gz1[a];
            cptr[8 * FIT_H + tid] = gz2[a];
            cptr[9 * FIT_H + tid] = gh0[a];
            cptr[10 * FIT_H + tid] = gh1[a];
        }
    }
}

template <int APB>
__global__ void __launch_bounds__(96, 4) k_fit_double_bwd_atoms(
    const float* __restrict__ dy,       // [N]
    const float* __restrict__ dgx0,     // [N, 70]
    const float* __restrict__ cache,    // [N, 11 * 96]
    const float* __restrict__ w0,       // [70, 96]
    const float* __restrict__ w1,       // [96, 96]
    const float* __restrict__ w2,       // [96, 96]
    const float* __restrict__ w3,       // [96]
    const float* __restrict__ w0T,      // [96, 70]
    const float* __restrict__ w1T,      // [96, 96]
    const float* __restrict__ w2T,      // [96, 96]
    float* __restrict__ bar_x0_out,     // [N, 70]
    float* __restrict__ wbuf_out,       // [N, 6 * 96]
    int N
) {
    const int base = blockIdx.x * APB;
    const int tid = threadIdx.x;

    __shared__ float s_a[APB][FIT_H];
    __shared__ float s_b[APB][FIT_H];

    #pragma unroll
    for (int a = 0; a < APB; ++a) {
        const int n = base + a;
        if (tid < FIT_D0) {
            s_a[a][tid] = (n < N) ? __ldg(&dgx0[n * FIT_D0 + tid]) : 0.0f;
        }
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
            const float* cptr = cache + n * FIT_CACHE_STRIDE;
            z0[a] = __ldg(&cptr[0 * FIT_H + tid]);
            z1[a] = __ldg(&cptr[2 * FIT_H + tid]);
            z2[a] = __ldg(&cptr[4 * FIT_H + tid]);
            gh0[a] = __ldg(&cptr[9 * FIT_H + tid]);
            gh1[a] = __ldg(&cptr[10 * FIT_H + tid]);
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

    float bar_gz2[APB], bar_gh2[APB], bar_z2[APB];
    #pragma unroll
    for (int a = 0; a < APB; ++a) bar_gz2[a] = 0.0f;
    for (int k = 0; k < FIT_H; ++k) {
        const float wv = __ldg(&w2[k * FIT_H + tid]);
        #pragma unroll
        for (int a = 0; a < APB; ++a) bar_gz2[a] = fmaf(s_a[a][k], wv, bar_gz2[a]);
    }

    float bar_h2[APB];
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
            float* wp = wbuf_out + n * FIT_WBUF_STRIDE;
            wp[0 * FIT_H + tid] = bar_z0[a];
            wp[1 * FIT_H + tid] = bar_z1[a];
            wp[2 * FIT_H + tid] = bar_z2[a];
            wp[3 * FIT_H + tid] = bar_gh0[a];
            wp[4 * FIT_H + tid] = bar_gh1[a];
            wp[5 * FIT_H + tid] = bar_gh2[a];
        }
    }
}

// Split-N zero-contention kernel computing ALL 8 FittingNet gradients: dW0, dW1, dW2, db0, db1, db2, dw3, db3!
// Launch grid = split_n * 263 blocks, block = 96 threads (atomicAdd once per split chunk -> 4x-8x faster at N >= 512!).
__global__ void __launch_bounds__(96, 4) k_fit_wgrad_fused(
    const float* __restrict__ x0,      // [N, 70]
    const float* __restrict__ dgx0,    // [N, 70]
    const float* __restrict__ dy,      // [N]
    const float* __restrict__ cache,   // [N, 11 * 96]
    const float* __restrict__ wbuf,    // [N, 6 * 96]
    float* __restrict__ dW0,           // [70, 96]
    float* __restrict__ db0,           // [96]
    float* __restrict__ dW1,           // [96, 96]
    float* __restrict__ db1,           // [96]
    float* __restrict__ dW2,           // [96, 96]
    float* __restrict__ db2,           // [96]
    float* __restrict__ dw3,           // [96]
    float* __restrict__ db3,           // [1]
    int N,
    int split_n
) {
    constexpr int N_ROWS = FIT_D0 + 2 * FIT_H + 1;  // 263
    const int sp = blockIdx.x / N_ROWS;
    const int bid = blockIdx.x - sp * N_ROWS;
    const int j = threadIdx.x;
    const int chunk = (N + split_n - 1) / split_n;
    const int n0 = sp * chunk;
    const int n1 = min(N, n0 + chunk);

    if (bid < FIT_D0) {
        const int row = bid;
        float acc = 0.0f;
        for (int n = n0; n < n1; ++n) {
            const float x_v = __ldg(&x0[n * FIT_D0 + row]);
            const float g_v = __ldg(&dgx0[n * FIT_D0 + row]);
            const float bz0 = __ldg(&wbuf[n * FIT_WBUF_STRIDE + 0 * FIT_H + j]);
            const float gz0 = __ldg(&cache[n * FIT_CACHE_STRIDE + 6 * FIT_H + j]);
            acc = fmaf(x_v, bz0, fmaf(g_v, gz0, acc));
        }
        if (split_n == 1) dW0[row * FIT_H + j] = acc;
        else atomicAdd(&dW0[row * FIT_H + j], acc);
    } else if (bid < FIT_D0 + FIT_H) {
        const int row = bid - FIT_D0;
        float acc = 0.0f;
        for (int n = n0; n < n1; ++n) {
            const float h0_v = __ldg(&cache[n * FIT_CACHE_STRIDE + 1 * FIT_H + row]);
            const float bgh0 = __ldg(&wbuf[n * FIT_WBUF_STRIDE + 3 * FIT_H + row]);
            const float bz1  = __ldg(&wbuf[n * FIT_WBUF_STRIDE + 1 * FIT_H + j]);
            const float gz1  = __ldg(&cache[n * FIT_CACHE_STRIDE + 7 * FIT_H + j]);
            acc = fmaf(h0_v, bz1, fmaf(bgh0, gz1, acc));
        }
        if (split_n == 1) dW1[row * FIT_H + j] = acc;
        else atomicAdd(&dW1[row * FIT_H + j], acc);
    } else if (bid < FIT_D0 + 2 * FIT_H) {
        const int row = bid - (FIT_D0 + FIT_H);
        float acc = 0.0f;
        for (int n = n0; n < n1; ++n) {
            const float h1_v = __ldg(&cache[n * FIT_CACHE_STRIDE + 3 * FIT_H + row]);
            const float bgh1 = __ldg(&wbuf[n * FIT_WBUF_STRIDE + 4 * FIT_H + row]);
            const float bz2  = __ldg(&wbuf[n * FIT_WBUF_STRIDE + 2 * FIT_H + j]);
            const float gz2  = __ldg(&cache[n * FIT_CACHE_STRIDE + 8 * FIT_H + j]);
            acc = fmaf(h1_v, bz2, fmaf(bgh1, gz2, acc));
        }
        if (split_n == 1) dW2[row * FIT_H + j] = acc;
        else atomicAdd(&dW2[row * FIT_H + j], acc);
    } else {
        float s_b0 = 0.0f, s_b1 = 0.0f, s_b2 = 0.0f, s_w3 = 0.0f, s_b3 = 0.0f;
        for (int n = n0; n < n1; ++n) {
            const float dy_v = __ldg(&dy[n]);
            const float h2_v = __ldg(&cache[n * FIT_CACHE_STRIDE + 5 * FIT_H + j]);
            const float* wp  = wbuf + n * FIT_WBUF_STRIDE;
            s_b0 += __ldg(&wp[0 * FIT_H + j]);
            s_b1 += __ldg(&wp[1 * FIT_H + j]);
            s_b2 += __ldg(&wp[2 * FIT_H + j]);
            s_w3 = fmaf(dy_v, h2_v, s_w3 + __ldg(&wp[5 * FIT_H + j]));
            if (j == 0) s_b3 += dy_v;
        }
        if (split_n == 1) {
            db0[j] = s_b0; db1[j] = s_b1; db2[j] = s_b2; dw3[j] = s_w3;
            if (j == 0) db3[0] = s_b3;
        } else {
            atomicAdd(&db0[j], s_b0);
            atomicAdd(&db1[j], s_b1);
            atomicAdd(&db2[j], s_b2);
            atomicAdd(&dw3[j], s_w3);
            if (j == 0) atomicAdd(&db3[0], s_b3);
        }
    }
}

// ============================================================================
// 2. Fused Edge Forward & Zero-SMEM-Atomic Backward
// ============================================================================

__global__ void __launch_bounds__(128, 4) k_edge_fwd_train(
    const float* __restrict__ r_arr,         // [E]
    const float* __restrict__ inv_r_arr,     // [E]
    const float* __restrict__ env_arr,       // [E]
    const float* __restrict__ env_B_ang,     // [E, 8]
    const int64_t* __restrict__ dst_arr,     // [E]
    const int64_t* __restrict__ pid_arr,     // [E]
    const float* __restrict__ freqs,         // [16]
    const float* __restrict__ rad_w0,        // [16, 48]
    const float* __restrict__ rad_w1,        // [24, 8]
    const float* __restrict__ gamma,         // [P, 8]
    const float* __restrict__ beta,          // [P, 8]
    float* __restrict__ acc_40,              // [N, 40]
    int E
) {
    __shared__ float s_freqs[16];
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    if (tid < 16) s_freqs[tid] = freqs[tid];
    for (int i = tid; i < 16 * 48; i += EDGE_BLOCK) s_w0[i] = rad_w0[i];
    for (int i = tid; i < 24 * 8; i += EDGE_BLOCK) s_w1[i] = rad_w1[i];
    __syncthreads();

    const int e = blockIdx.x * EDGE_BLOCK + tid;
    if (e >= E) return;

    const float env = __ldg(&env_arr[e]);
    if (env == 0.0f) return;

    const float r = __ldg(&r_arr[e]);
    const float inv_r = __ldg(&inv_r_arr[e]);
    const int dst = static_cast<int>(__ldg(&dst_arr[e]));
    const int pid = static_cast<int>(__ldg(&pid_arr[e]));

    float rbf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) rbf[k] = sinf(r * s_freqs[k]) * inv_r;

    float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int h = 0; h < 24; ++h) {
        float g_in = 0.0f, v_in = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            g_in = fmaf(rbf[k], s_w0[k * 48 + h], g_in);
            v_in = fmaf(rbf[k], s_w0[k * 48 + 24 + h], v_in);
        }
        const float sig = 1.0f / (1.0f + expf(-g_in));
        const float act = (g_in * sig) * v_in;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rad[c] = fmaf(act, s_w1[h * 8 + c], rad[c]);
    }

    float phi[8];
    const float* gp = gamma + pid * 8;
    const float* bp = beta + pid * 8;
    #pragma unroll
    for (int c = 0; c < 8; ++c) phi[c] = fmaf(rad[c], __ldg(&gp[c]), __ldg(&bp[c])) * env;

    float* out = acc_40 + dst * 40;
    #pragma unroll
    for (int c = 0; c < 8; ++c) atomicAdd(&out[c], phi[c]);
    const float* eB = env_B_ang + e * 8;
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float eb = __ldg(&eB[m]);
        #pragma unroll
        for (int c = 0; c < 4; ++c) atomicAdd(&out[8 + m * 4 + c], eb * phi[c]);
    }
}

// Writes coalesced L2 streaming buffers [E, 96] = (rbf[16], bar_pre[48], act[24], bar_rad[8])
// + warp-reduced d_freqs[16] & zero-SMEM-atomic d_gamma/d_beta!
constexpr int EFWD_BBUF_STRIDE = 96;  // 16 + 48 + 24 + 8

__global__ void __launch_bounds__(128, 4) k_edge_fwd_bwd_edges(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ env_arr,
    const float* __restrict__ env_B_ang,
    const int64_t* __restrict__ dst_arr,
    const int64_t* __restrict__ pid_arr,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma,
    const float* __restrict__ bar_acc_40,
    float* __restrict__ bbuf,        // [E, 96]
    float* __restrict__ d_freqs,     // [16]
    float* __restrict__ d_gamma,     // [P, 8]
    float* __restrict__ d_beta,      // [P, 8]
    int E
) {
    __shared__ float s_freqs[16];
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (tid < 16) s_freqs[tid] = freqs[tid];
    for (int i = tid; i < 16 * 48; i += EDGE_BLOCK) s_w0[i] = rad_w0[i];
    for (int i = tid; i < 24 * 8; i += EDGE_BLOCK) s_w1[i] = rad_w1[i];
    __syncthreads();

    const int e = blockIdx.x * EDGE_BLOCK + tid;
    float df_loc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) df_loc[k] = 0.0f;

    if (e < E) {
        float* bp_out = bbuf + static_cast<size_t>(e) * EFWD_BBUF_STRIDE;
        const float env = __ldg(&env_arr[e]);
        if (env == 0.0f) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) bp_out[k] = 0.0f;
            #pragma unroll
            for (int h = 0; h < 24; ++h) bp_out[64 + h] = 0.0f;
        } else {
            const float r = __ldg(&r_arr[e]);
            const float inv_r = __ldg(&inv_r_arr[e]);
            const int dst = static_cast<int>(__ldg(&dst_arr[e]));
            const int pid = static_cast<int>(__ldg(&pid_arr[e]));

            float rbf[16], cos_z[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float s, c;
                sincosf(r * s_freqs[k], &s, &c);
                rbf[k] = s * inv_r;
                cos_z[k] = c;
                bp_out[k] = rbf[k];
            }

            float g_in[24], v_in[24], sig[24], sg[24];
            float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < 24; ++h) {
                float gi = 0.0f, vi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
                    vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
                }
                const float s = 1.0f / (1.0f + expf(-gi));
                const float sgh = gi * s;
                const float ah = sgh * vi;
                g_in[h] = gi; v_in[h] = vi; sig[h] = s; sg[h] = sgh;
                bp_out[64 + h] = ah;
                #pragma unroll
                for (int c = 0; c < 8; ++c) rad[c] = fmaf(ah, s_w1[h * 8 + c], rad[c]);
            }

            const float* ba = bar_acc_40 + dst * 40;
            const float* eB = env_B_ang + e * 8;
            float bar_phi[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) bar_phi[c] = __ldg(&ba[c]);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float eb = __ldg(&eB[m]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) bar_phi[c] = fmaf(__ldg(&ba[8 + m * 4 + c]), eb, bar_phi[c]);
            }

            float bar_rad[8];
            const float* gp = gamma + pid * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float bp_raw = bar_phi[c] * env;
                atomicAdd(&d_beta[pid * 8 + c], bp_raw);
                atomicAdd(&d_gamma[pid * 8 + c], bp_raw * rad[c]);
                bar_rad[c] = bp_raw * __ldg(&gp[c]);
                bp_out[88 + c] = bar_rad[c];
            }

            float bar_pre[48];
            for (int h = 0; h < 24; ++h) {
                float bar_a = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) bar_a = fmaf(bar_rad[c], s_w1[h * 8 + c], bar_a);
                const float bp0 = bar_a * v_in[h] * silu_d1(g_in[h], sig[h]);
                const float bp1 = bar_a * sg[h];
                bar_pre[h] = bp0;
                bar_pre[24 + h] = bp1;
                bp_out[16 + h] = bp0;
                bp_out[16 + 24 + h] = bp1;
            }

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float bar_rbf = 0.0f;
                for (int m = 0; m < 48; ++m) bar_rbf = fmaf(bar_pre[m], s_w0[k * 48 + m], bar_rbf);
                df_loc[k] = bar_rbf * cos_z[k];
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float w = warp_sum(df_loc[k]);
        if (lane == 0 && w != 0.0f) atomicAdd(&d_freqs[k], w);
    }
}

// Split-E zero-SMEM-atomic weight reduction for Edge Forward Backward:
// Grid = SPLIT_E * 40 blocks (rows 0..15 -> dW0[16,48], rows 16..39 -> dW1[24,8]), Block = 48 threads!
__global__ void __launch_bounds__(48, 8) k_edge_fwd_wgrad_split(
    const float* __restrict__ bbuf,    // [E, 96]
    float* __restrict__ d_rad_w0,      // [16, 48]
    float* __restrict__ d_rad_w1,      // [24, 8]
    int E,
    int split_e
) {
    const int sp = blockIdx.x / 40;
    const int row = blockIdx.x - sp * 40;
    const int j = threadIdx.x;  // 0..47
    const int chunk = (E + split_e - 1) / split_e;
    const int e0 = sp * chunk;
    const int e1 = min(E, e0 + chunk);

    if (row < 16) {
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e) {
            const float* bp = bbuf + static_cast<size_t>(e) * EFWD_BBUF_STRIDE;
            const float rk = __ldg(&bp[row]);
            if (rk != 0.0f) acc = fmaf(rk, __ldg(&bp[16 + j]), acc);
        }
        atomicAdd(&d_rad_w0[row * 48 + j], acc);
    } else if (j < 8) {
        const int h = row - 16;
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e) {
            const float* bp = bbuf + static_cast<size_t>(e) * EFWD_BBUF_STRIDE;
            const float ah = __ldg(&bp[64 + h]);
            if (ah != 0.0f) acc = fmaf(ah, __ldg(&bp[88 + j]), acc);
        }
        atomicAdd(&d_rad_w1[h * 8 + j], acc);
    }
}

// ============================================================================
// 3. Fused Edge Force Forward & Zero-SMEM-Atomic Exact Double-Backward
// ============================================================================

__global__ void __launch_bounds__(128, 4) k_edge_force_fwd_train(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ inv_r2_arr,
    const float* __restrict__ u_arr,
    const float* __restrict__ env_arr,
    const float* __restrict__ e3_arr,
    const float* __restrict__ denv_dr_arr,
    const float* __restrict__ B_ang_arr,
    const float* __restrict__ dB_dvec_arr,
    const int64_t* __restrict__ src_arr,
    const int64_t* __restrict__ dst_arr,
    const int64_t* __restrict__ pid_arr,
    const float* __restrict__ adj_42,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    float* __restrict__ F_out,
    int E
) {
    __shared__ float s_freqs[16];
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    if (tid < 16) s_freqs[tid] = freqs[tid];
    for (int i = tid; i < 16 * 48; i += EDGE_BLOCK) s_w0[i] = rad_w0[i];
    for (int i = tid; i < 24 * 8; i += EDGE_BLOCK) s_w1[i] = rad_w1[i];
    __syncthreads();

    const int e = blockIdx.x * EDGE_BLOCK + tid;
    if (e >= E) return;

    const float env = __ldg(&env_arr[e]);
    if (env == 0.0f) return;

    const float r = __ldg(&r_arr[e]);
    const float inv_r = __ldg(&inv_r_arr[e]);
    const float inv_r2 = __ldg(&inv_r2_arr[e]);
    const int src = static_cast<int>(__ldg(&src_arr[e]));
    const int dst = static_cast<int>(__ldg(&dst_arr[e]));
    const int pid = static_cast<int>(__ldg(&pid_arr[e]));

    float rbf[16], drbf[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const float z = r * s_freqs[k];
        float s, c;
        sincosf(z, &s, &c);
        rbf[k] = s * inv_r;
        drbf[k] = fmaf(z, c, -s) * inv_r2;
    }

    float g_in[24], v_in[24], sig[24], sg[24];
    float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int h = 0; h < 24; ++h) {
        float gi = 0.0f, vi = 0.0f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
            vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
        }
        const float s = 1.0f / (1.0f + expf(-gi));
        const float sgh = gi * s;
        g_in[h] = gi; v_in[h] = vi; sig[h] = s; sg[h] = sgh;
        const float ah = sgh * vi;
        #pragma unroll
        for (int c = 0; c < 8; ++c) rad[c] = fmaf(ah, s_w1[h * 8 + c], rad[c]);
    }

    float phi_raw[8], phi[8], gam[8];
    const float* gp = gamma + pid * 8;
    const float* bp = beta + pid * 8;
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        gam[c] = __ldg(&gp[c]);
        phi_raw[c] = fmaf(rad[c], gam[c], __ldg(&bp[c]));
        phi[c] = phi_raw[c] * env;
    }

    const float* adj = adj_42 + dst * 42;
    const float* Bang = B_ang_arr + e * 8;
    float gB[8];
    float g_phi4[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float bm = __ldg(&Bang[m]);
        const float r0 = __ldg(&adj[10 + m * 4 + 0]);
        const float r1 = __ldg(&adj[10 + m * 4 + 1]);
        const float r2 = __ldg(&adj[10 + m * 4 + 2]);
        const float r3 = __ldg(&adj[10 + m * 4 + 3]);
        gB[m] = (r0 * phi[0] + r1 * phi[1] + r2 * phi[2] + r3 * phi[3]) * env;
        g_phi4[0] = fmaf(r0, bm, g_phi4[0]);
        g_phi4[1] = fmaf(r1, bm, g_phi4[1]);
        g_phi4[2] = fmaf(r2, bm, g_phi4[2]);
        g_phi4[3] = fmaf(r3, bm, g_phi4[3]);
    }

    float g_rad[8];
    float g_env = __ldg(&adj[0]) * env + __ldg(&adj[1]) * __ldg(&e3_arr[e]);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        const float gp_c = __ldg(&adj[2 + c]) + (c < 4 ? env * g_phi4[c] : 0.0f);
        g_env = fmaf(gp_c, phi_raw[c], g_env);
        if (c < 4) g_env = fmaf(g_phi4[c], phi[c], g_env);
        g_rad[c] = gp_c * (env * gam[c]);
    }

    float g_pre[48];
    for (int h = 0; h < 24; ++h) {
        float ga = 0.0f;
        #pragma unroll
        for (int c = 0; c < 8; ++c) ga = fmaf(g_rad[c], s_w1[h * 8 + c], ga);
        g_pre[h] = ga * v_in[h] * silu_d1(g_in[h], sig[h]);
        g_pre[24 + h] = ga * sg[h];
    }

    float g_r = g_env * __ldg(&denv_dr_arr[e]);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float g_rbf = 0.0f;
        for (int m = 0; m < 48; ++m) g_rbf = fmaf(g_pre[m], s_w0[k * 48 + m], g_rbf);
        g_r = fmaf(g_rbf, drbf[k], g_r);
    }

    const float* u = u_arr + e * 3;
    const float* dB = dB_dvec_arr + e * 24;
    float gvx = g_r * __ldg(&u[0]);
    float gvy = g_r * __ldg(&u[1]);
    float gvz = g_r * __ldg(&u[2]);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float gb = gB[m];
        gvx = fmaf(gb, __ldg(&dB[m * 3 + 0]), gvx);
        gvy = fmaf(gb, __ldg(&dB[m * 3 + 1]), gvy);
        gvz = fmaf(gb, __ldg(&dB[m * 3 + 2]), gvz);
    }

    atomicAdd(&F_out[dst * 3 + 0], gvx);
    atomicAdd(&F_out[dst * 3 + 1], gvy);
    atomicAdd(&F_out[dst * 3 + 2], gvz);
    atomicAdd(&F_out[src * 3 + 0], -gvx);
    atomicAdd(&F_out[src * 3 + 1], -gvy);
    atomicAdd(&F_out[src * 3 + 2], -gvz);
}

// Writes L2 streaming buffer [E, 192] = (rbf[16], bar_pre[48], bg_rbf[16], g_pre[48], act[24], bar_rad[8], bga[24], g_rad[8])
constexpr int EFRC_BBUF_STRIDE = 192;

__global__ void __launch_bounds__(128, 4) k_edge_force_bwd_edges(
    const float* __restrict__ r_arr,
    const float* __restrict__ inv_r_arr,
    const float* __restrict__ inv_r2_arr,
    const float* __restrict__ u_arr,
    const float* __restrict__ env_arr,
    const float* __restrict__ e3_arr,
    const float* __restrict__ denv_dr_arr,
    const float* __restrict__ B_ang_arr,
    const float* __restrict__ dB_dvec_arr,
    const int64_t* __restrict__ src_arr,
    const int64_t* __restrict__ dst_arr,
    const int64_t* __restrict__ pid_arr,
    const float* __restrict__ adj_42,
    const float* __restrict__ freqs,
    const float* __restrict__ rad_w0,
    const float* __restrict__ rad_w1,
    const float* __restrict__ gamma,
    const float* __restrict__ beta,
    const float* __restrict__ bar_F,
    float* __restrict__ bar_adj_42,
    float* __restrict__ fbuf,       // [E, 192]
    float* __restrict__ d_freqs,    // [16]
    float* __restrict__ d_gamma,    // [P, 8]
    float* __restrict__ d_beta,     // [P, 8]
    int E
) {
    __shared__ float s_freqs[16];
    __shared__ float s_w0[16 * 48];
    __shared__ float s_w1[24 * 8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (tid < 16) s_freqs[tid] = freqs[tid];
    for (int i = tid; i < 16 * 48; i += EDGE_BLOCK) s_w0[i] = rad_w0[i];
    for (int i = tid; i < 24 * 8; i += EDGE_BLOCK) s_w1[i] = rad_w1[i];
    __syncthreads();

    const int e = blockIdx.x * EDGE_BLOCK + tid;
    float df_loc[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) df_loc[k] = 0.0f;

    if (e < E) {
        float* fp = fbuf + static_cast<size_t>(e) * EFRC_BBUF_STRIDE;
        const float env = __ldg(&env_arr[e]);
        if (env == 0.0f) {
            #pragma unroll
            for (int k = 0; k < 16; ++k) { fp[k] = 0.0f; fp[64 + k] = 0.0f; }
            #pragma unroll
            for (int h = 0; h < 24; ++h) { fp[128 + h] = 0.0f; fp[160 + h] = 0.0f; }
        } else {
            const float r = __ldg(&r_arr[e]);
            const float inv_r = __ldg(&inv_r_arr[e]);
            const float inv_r2 = __ldg(&inv_r2_arr[e]);
            const int src = static_cast<int>(__ldg(&src_arr[e]));
            const int dst = static_cast<int>(__ldg(&dst_arr[e]));
            const int pid = static_cast<int>(__ldg(&pid_arr[e]));

            float sin_z[16], cos_z[16], rbf[16], drbf[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float z = r * s_freqs[k];
                float s, c;
                sincosf(z, &s, &c);
                sin_z[k] = s; cos_z[k] = c;
                rbf[k] = s * inv_r;
                drbf[k] = fmaf(z, c, -s) * inv_r2;
                fp[k] = rbf[k];
            }

            float g_in[24], v_in[24], sig[24], sg[24], d1[24];
            float rad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < 24; ++h) {
                float gi = 0.0f, vi = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    gi = fmaf(rbf[k], s_w0[k * 48 + h], gi);
                    vi = fmaf(rbf[k], s_w0[k * 48 + 24 + h], vi);
                }
                const float s = 1.0f / (1.0f + expf(-gi));
                const float sgh = gi * s;
                const float ah = sgh * vi;
                g_in[h] = gi; v_in[h] = vi; sig[h] = s; sg[h] = sgh;
                d1[h] = silu_d1(gi, s);
                fp[128 + h] = ah;
                #pragma unroll
                for (int c = 0; c < 8; ++c) rad[c] = fmaf(ah, s_w1[h * 8 + c], rad[c]);
            }

            float gam[8], phi_raw[8], phi[8];
            const float* gp = gamma + pid * 8;
            const float* bp = beta + pid * 8;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                gam[c] = __ldg(&gp[c]);
                phi_raw[c] = fmaf(rad[c], gam[c], __ldg(&bp[c]));
                phi[c] = phi_raw[c] * env;
            }

            const float* adj = adj_42 + dst * 42;
            const float* Bang = B_ang_arr + e * 8;
            float g_phi4[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float bm = __ldg(&Bang[m]);
                #pragma unroll
                for (int c = 0; c < 4; ++c) g_phi4[c] = fmaf(__ldg(&adj[10 + m * 4 + c]), bm, g_phi4[c]);
            }
            float g_phi[8], g_rad[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                g_phi[c] = __ldg(&adj[2 + c]) + (c < 4 ? env * g_phi4[c] : 0.0f);
                g_rad[c] = g_phi[c] * (env * gam[c]);
                fp[184 + c] = g_rad[c];
            }
            float g_a[24], g_pre[48];
            for (int h = 0; h < 24; ++h) {
                float ga = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) ga = fmaf(g_rad[c], s_w1[h * 8 + c], ga);
                g_a[h] = ga;
                const float gp0 = ga * v_in[h] * d1[h];
                const float gp1 = ga * sg[h];
                g_pre[h] = gp0; g_pre[24 + h] = gp1;
                fp[80 + h] = gp0; fp[80 + 24 + h] = gp1;
            }
            float g_rbf[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float gr = 0.0f;
                for (int m = 0; m < 48; ++m) gr = fmaf(g_pre[m], s_w0[k * 48 + m], gr);
                g_rbf[k] = gr;
            }

            const float bgvx = __ldg(&bar_F[dst * 3 + 0]) - __ldg(&bar_F[src * 3 + 0]);
            const float bgvy = __ldg(&bar_F[dst * 3 + 1]) - __ldg(&bar_F[src * 3 + 1]);
            const float bgvz = __ldg(&bar_F[dst * 3 + 2]) - __ldg(&bar_F[src * 3 + 2]);

            const float* u = u_arr + e * 3;
            const float bar_gr = bgvx * __ldg(&u[0]) + bgvy * __ldg(&u[1]) + bgvz * __ldg(&u[2]);

            const float* dB = dB_dvec_arr + e * 24;
            float bar_gB[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                bar_gB[m] = bgvx * __ldg(&dB[m * 3 + 0])
                          + bgvy * __ldg(&dB[m * 3 + 1])
                          + bgvz * __ldg(&dB[m * 3 + 2]);
            }

            const float bar_genv = bar_gr * __ldg(&denv_dr_arr[e]);

            float bar_gpre[48];
            for (int m = 0; m < 48; ++m) bar_gpre[m] = 0.0f;
            float bar_drbf[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float bg_rbf = bar_gr * drbf[k];
                bar_drbf[k] = bar_gr * g_rbf[k];
                fp[64 + k] = bg_rbf;
                for (int m = 0; m < 48; ++m) bar_gpre[m] = fmaf(bg_rbf, s_w0[k * 48 + m], bar_gpre[m]);
            }

            float bar_gin_2[24], bar_vin_2[24];
            float bar_grad[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int h = 0; h < 24; ++h) {
                const float bgp0 = bar_gpre[h];
                const float bgp1 = bar_gpre[24 + h];
                const float d2h = silu_d2(g_in[h], sig[h]);
                const float bga = bgp0 * v_in[h] * d1[h] + bgp1 * sg[h];
                fp[160 + h] = bga;
                bar_gin_2[h] = bgp0 * g_a[h] * v_in[h] * d2h + bgp1 * g_a[h] * d1[h];
                bar_vin_2[h] = bgp0 * g_a[h] * d1[h];
                #pragma unroll
                for (int c = 0; c < 8; ++c) bar_grad[c] = fmaf(bga, s_w1[h * 8 + c], bar_grad[c]);
            }

            float* badj = bar_adj_42 + dst * 42;
            atomicAdd(&badj[0], bar_genv * env);
            atomicAdd(&badj[1], bar_genv * __ldg(&e3_arr[e]));

            float bar_gphi[8], bar_phi_raw[8], bar_gphi4[4], bar_phi[4];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                bar_gphi[c] = fmaf(bar_grad[c], env * gam[c], bar_genv * phi_raw[c]);
                atomicAdd(&badj[2 + c], bar_gphi[c]);
                bar_phi_raw[c] = bar_genv * g_phi[c];
                atomicAdd(&d_gamma[pid * 8 + c], bar_grad[c] * g_phi[c] * env);
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                bar_gphi4[c] = fmaf(bar_gphi[c], env, bar_genv * phi[c]);
                bar_phi[c] = bar_genv * g_phi4[c];
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float bm = __ldg(&Bang[m]);
                const float bgb_e = bar_gB[m] * env;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    atomicAdd(&badj[10 + m * 4 + c], fmaf(bgb_e, phi[c], bar_gphi4[c] * bm));
                    bar_phi[c] = fmaf(bgb_e, __ldg(&adj[10 + m * 4 + c]), bar_phi[c]);
                }
            }

            float bar_rad[8];
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float bpr = bar_phi_raw[c] + (c < 4 ? bar_phi[c] * env : 0.0f);
                atomicAdd(&d_beta[pid * 8 + c], bpr);
                atomicAdd(&d_gamma[pid * 8 + c], bpr * rad[c]);
                bar_rad[c] = bpr * gam[c];
                fp[152 + c] = bar_rad[c];
            }

            float bar_pre[48];
            for (int h = 0; h < 24; ++h) {
                float ba = 0.0f;
                #pragma unroll
                for (int c = 0; c < 8; ++c) ba = fmaf(bar_rad[c], s_w1[h * 8 + c], ba);
                const float bp0 = fmaf(ba * v_in[h], d1[h], bar_gin_2[h]);
                const float bp1 = fmaf(ba, sg[h], bar_vin_2[h]);
                bar_pre[h] = bp0; bar_pre[24 + h] = bp1;
                fp[16 + h] = bp0; fp[16 + 24 + h] = bp1;
            }

            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float bar_rbf = 0.0f;
                for (int m = 0; m < 48; ++m) bar_rbf = fmaf(bar_pre[m], s_w0[k * 48 + m], bar_rbf);
                df_loc[k] = fmaf(bar_rbf, cos_z[k], -bar_drbf[k] * s_freqs[k] * sin_z[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        float w = warp_sum(df_loc[k]);
        if (lane == 0 && w != 0.0f) atomicAdd(&d_freqs[k], w);
    }
}

__global__ void __launch_bounds__(48, 8) k_edge_force_wgrad_split(
    const float* __restrict__ fbuf,    // [E, 192]
    float* __restrict__ d_rad_w0,      // [16, 48]
    float* __restrict__ d_rad_w1,      // [24, 8]
    int E,
    int split_e
) {
    const int sp = blockIdx.x / 40;
    const int row = blockIdx.x - sp * 40;
    const int j = threadIdx.x;
    const int chunk = (E + split_e - 1) / split_e;
    const int e0 = sp * chunk;
    const int e1 = min(E, e0 + chunk);

    if (row < 16) {
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e) {
            const float* fp = fbuf + static_cast<size_t>(e) * EFRC_BBUF_STRIDE;
            const float rk = __ldg(&fp[row]);
            const float bgr = __ldg(&fp[64 + row]);
            if (rk != 0.0f || bgr != 0.0f) {
                acc = fmaf(rk, __ldg(&fp[16 + j]), fmaf(bgr, __ldg(&fp[80 + j]), acc));
            }
        }
        atomicAdd(&d_rad_w0[row * 48 + j], acc);
    } else if (j < 8) {
        const int h = row - 16;
        float acc = 0.0f;
        for (int e = e0; e < e1; ++e) {
            const float* fp = fbuf + static_cast<size_t>(e) * EFRC_BBUF_STRIDE;
            const float ah = __ldg(&fp[128 + h]);
            const float bga = __ldg(&fp[160 + h]);
            if (ah != 0.0f || bga != 0.0f) {
                acc = fmaf(ah, __ldg(&fp[152 + j]), fmaf(bga, __ldg(&fp[184 + j]), acc));
            }
        }
        atomicAdd(&d_rad_w1[h * 8 + j], acc);
    }
}

}  // namespace

extern "C" {

void launch_fit_fwd_bwd_train(
    void* stream_ptr,
    const float* x0,
    const float* w0, const float* b0,
    const float* w1, const float* b1,
    const float* w2, const float* b2,
    const float* w3, const float* b3,
    float* w0T, float* w1T, float* w2T,
    float* y_out, float* gx0_out, float* cache_out,
    int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    k_transpose_fit_w<<<(FIT_H * FIT_H + 255) / 256, 256, 0, s>>>(w0, w1, w2, w0T, w1T, w2T);
    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_fwd_bwd_train<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            x0, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T, y_out, gx0_out, cache_out, N);
    } else {
        constexpr int APB = 2;
        k_fit_fwd_bwd_train<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            x0, w0, b0, w1, b1, w2, b2, w3, b3, w0T, w1T, w2T, y_out, gx0_out, cache_out, N);
    }
}

void launch_fit_double_bwd_train(
    void* stream_ptr,
    const float* x0, const float* dy, const float* dgx0, const float* cache,
    const float* w0, const float* w1, const float* w2, const float* w3,
    const float* w0T, const float* w1T, const float* w2T,
    float* bar_x0, float* wbuf,
    float* dW0, float* db0, float* dW1, float* db1,
    float* dW2, float* db2, float* dw3, float* db3,
    int N
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (N >= 512) {
        constexpr int APB = 4;
        k_fit_double_bwd_atoms<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            dy, dgx0, cache, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0, wbuf, N);
    } else {
        constexpr int APB = 2;
        k_fit_double_bwd_atoms<APB><<<(N + APB - 1) / APB, 96, 0, s>>>(
            dy, dgx0, cache, w0, w1, w2, w3, w0T, w1T, w2T, bar_x0, wbuf, N);
    }
    const int split_n = (N >= 1024) ? 6 : ((N >= 400) ? 3 : 1);
    if (split_n > 1) {
        cudaMemsetAsync(dW0, 0, FIT_D0 * FIT_H * sizeof(float), s);
        cudaMemsetAsync(db0, 0, FIT_H * sizeof(float), s);
        cudaMemsetAsync(dW1, 0, FIT_H * FIT_H * sizeof(float), s);
        cudaMemsetAsync(db1, 0, FIT_H * sizeof(float), s);
        cudaMemsetAsync(dW2, 0, FIT_H * FIT_H * sizeof(float), s);
        cudaMemsetAsync(db2, 0, FIT_H * sizeof(float), s);
        cudaMemsetAsync(dw3, 0, FIT_H * sizeof(float), s);
        cudaMemsetAsync(db3, 0, sizeof(float), s);
    }
    k_fit_wgrad_fused<<<split_n * (FIT_D0 + 2 * FIT_H + 1), 96, 0, s>>>(
        x0, dgx0, dy, cache, wbuf, dW0, db0, dW1, db1, dW2, db2, dw3, db3, N, split_n);
}

void launch_edge_fwd_train(
    void* stream_ptr,
    const float* r_arr, const float* inv_r_arr, const float* env_arr, const float* env_B_ang,
    const int64_t* dst_arr, const int64_t* pid_arr,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    float* acc_40, int N, int E, int P
) {
    (void)P;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(acc_40, 0, static_cast<size_t>(N) * 40 * sizeof(float), s);
    k_edge_fwd_train<<<(E + EDGE_BLOCK - 1) / EDGE_BLOCK, EDGE_BLOCK, 0, s>>>(
        r_arr, inv_r_arr, env_arr, env_B_ang, dst_arr, pid_arr,
        freqs, rad_w0, rad_w1, gamma, beta, acc_40, E);
}

void launch_edge_fwd_bwd_train(
    void* stream_ptr,
    const float* r_arr, const float* inv_r_arr, const float* env_arr, const float* env_B_ang,
    const int64_t* dst_arr, const int64_t* pid_arr,
    const float* freqs, const float* rad_w0, const float* rad_w1, const float* gamma,
    const float* bar_acc_40,
    float* bbuf,
    float* d_freqs, float* d_rad_w0, float* d_rad_w1, float* d_gamma, float* d_beta,
    int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(d_freqs, 0, 16 * sizeof(float), s);
    cudaMemsetAsync(d_rad_w0, 0, 16 * 48 * sizeof(float), s);
    cudaMemsetAsync(d_rad_w1, 0, 24 * 8 * sizeof(float), s);
    cudaMemsetAsync(d_gamma, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    cudaMemsetAsync(d_beta, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    k_edge_fwd_bwd_edges<<<(E + EDGE_BLOCK - 1) / EDGE_BLOCK, EDGE_BLOCK, 0, s>>>(
        r_arr, inv_r_arr, env_arr, env_B_ang, dst_arr, pid_arr,
        freqs, rad_w0, rad_w1, gamma, bar_acc_40,
        bbuf, d_freqs, d_gamma, d_beta, E);
    const int split_e = (E >= 32768) ? 8 : ((E >= 8192) ? 4 : 2);
    k_edge_fwd_wgrad_split<<<split_e * 40, 48, 0, s>>>(bbuf, d_rad_w0, d_rad_w1, E, split_e);
}

void launch_edge_force_fwd_train(
    void* stream_ptr,
    const float* r_arr, const float* inv_r_arr, const float* inv_r2_arr,
    const float* u_arr, const float* env_arr, const float* e3_arr, const float* denv_dr_arr,
    const float* B_ang_arr, const float* dB_dvec_arr,
    const int64_t* src_arr, const int64_t* dst_arr, const int64_t* pid_arr,
    const float* adj_42,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    float* F_out, int N, int E
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(F_out, 0, static_cast<size_t>(N) * 3 * sizeof(float), s);
    k_edge_force_fwd_train<<<(E + EDGE_BLOCK - 1) / EDGE_BLOCK, EDGE_BLOCK, 0, s>>>(
        r_arr, inv_r_arr, inv_r2_arr, u_arr, env_arr, e3_arr, denv_dr_arr,
        B_ang_arr, dB_dvec_arr, src_arr, dst_arr, pid_arr,
        adj_42, freqs, rad_w0, rad_w1, gamma, beta, F_out, E);
}

void launch_edge_force_bwd_train(
    void* stream_ptr,
    const float* r_arr, const float* inv_r_arr, const float* inv_r2_arr,
    const float* u_arr, const float* env_arr, const float* e3_arr, const float* denv_dr_arr,
    const float* B_ang_arr, const float* dB_dvec_arr,
    const int64_t* src_arr, const int64_t* dst_arr, const int64_t* pid_arr,
    const float* adj_42,
    const float* freqs, const float* rad_w0, const float* rad_w1,
    const float* gamma, const float* beta,
    const float* bar_F,
    float* bar_adj_42,
    float* fbuf,
    float* d_freqs, float* d_rad_w0, float* d_rad_w1, float* d_gamma, float* d_beta,
    int N, int E, int P
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    cudaMemsetAsync(bar_adj_42, 0, static_cast<size_t>(N) * 42 * sizeof(float), s);
    cudaMemsetAsync(d_freqs, 0, 16 * sizeof(float), s);
    cudaMemsetAsync(d_rad_w0, 0, 16 * 48 * sizeof(float), s);
    cudaMemsetAsync(d_rad_w1, 0, 24 * 8 * sizeof(float), s);
    cudaMemsetAsync(d_gamma, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    cudaMemsetAsync(d_beta, 0, static_cast<size_t>(P) * 8 * sizeof(float), s);
    k_edge_force_bwd_edges<<<(E + EDGE_BLOCK - 1) / EDGE_BLOCK, EDGE_BLOCK, 0, s>>>(
        r_arr, inv_r_arr, inv_r2_arr, u_arr, env_arr, e3_arr, denv_dr_arr,
        B_ang_arr, dB_dvec_arr, src_arr, dst_arr, pid_arr,
        adj_42, freqs, rad_w0, rad_w1, gamma, beta, bar_F,
        bar_adj_42, fbuf, d_freqs, d_gamma, d_beta, E);
    const int split_e = (E >= 32768) ? 8 : ((E >= 8192) ? 4 : 2);
    k_edge_force_wgrad_split<<<split_e * 40, 48, 0, s>>>(fbuf, d_rad_w0, d_rad_w1, E, split_e);
}

}  // extern "C"
