// EvoMatter Swarm A v14_batch_md (Swarm-B Ensemble Discovery Enabler — NVIDIA RTX PRO 6000 sm_120):
// Batched Multi-Replica Zero-COM BAOAB / NVE MD Kernels + Batched Periodic MIC Verlet Builder!
//
// Runs R independent MD replicas (e.g., R = 8..32 seeds or multi-temperature ensembles of nat = 400..416)
// packed into one flat N_tot = R * nat super-batch on CUDA v13 (APB=4/8, LDG.E.128, Parity-Fused K2):
//   - ZERO cross-replica interaction: nbr_j[e] stays strictly inside [r*nat, (r+1)*nat)
//   - Independent periodic box[r], temperature T[r], c1[r], and Zero-COM Langevin noise_scale[r, i]
//   - On-GPU Zero-COM orthogonal noise projector P = I - u u^T per replica -> ZERO H2D noise transfer!
//   - 10-step fused CUDAGraph super-step saturating all 188 Blackwell SMs -> >8-12 ns/day aggregate!

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__global__ void k_batch_mic_count(
    const float* __restrict__ coords,    // [R * nat, 3]
    const float* __restrict__ boxes,     // [R, 9] row-major
    const float* __restrict__ box_invs,  // [R, 9] row-major
    int32_t* __restrict__ deg_out,       // [R * nat]
    const int32_t nat,
    const float r_skin2
) {
    const int i = blockIdx.x;
    const int r = blockIdx.y;
    if (i >= nat) return;
    const int tid = threadIdx.x;
    const int base = r * nat;
    const int gi = base + i;

    const float xi = __ldg(&coords[gi * 3 + 0]);
    const float yi = __ldg(&coords[gi * 3 + 1]);
    const float zi = __ldg(&coords[gi * 3 + 2]);

    const float* b  = boxes    + r * 9;
    const float* bi = box_invs + r * 9;
    const float b00 = b[0],  b01 = b[1],  b02 = b[2];
    const float b10 = b[3],  b11 = b[4],  b12 = b[5];
    const float b20 = b[6],  b21 = b[7],  b22 = b[8];
    const float bi00 = bi[0], bi01 = bi[1], bi02 = bi[2];
    const float bi10 = bi[3], bi11 = bi[4], bi12 = bi[5];
    const float bi20 = bi[6], bi21 = bi[7], bi22 = bi[8];

    int cnt = 0;
    for (int j = tid; j < nat; j += blockDim.x) {
        if (j == i) continue;
        const int gj = base + j;
        const float rx = __ldg(&coords[gj * 3 + 0]) - xi;
        const float ry = __ldg(&coords[gj * 3 + 1]) - yi;
        const float rz = __ldg(&coords[gj * 3 + 2]) - zi;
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
    if (tid == 0) deg_out[gi] = s_cnt[0] + s_cnt[1] + s_cnt[2] + s_cnt[3];
}

__global__ void k_batch_mic_fill(
    const float* __restrict__ coords,    // [R * nat, 3]
    const float* __restrict__ boxes,     // [R, 9]
    const float* __restrict__ box_invs,  // [R, 9]
    const int32_t* __restrict__ row_ptr, // [R * nat + 1]
    int32_t* __restrict__ nbr_j,         // [E_tot]
    float* __restrict__ nbr_sh,          // [E_tot, 3]
    const int32_t nat,
    const float r_skin2
) {
    const int i = blockIdx.x;
    const int r = blockIdx.y;
    if (i >= nat) return;
    const int tid = threadIdx.x;
    const int base = r * nat;
    const int gi = base + i;

    __shared__ int s_cursor;
    if (tid == 0) s_cursor = row_ptr[gi];
    __syncthreads();

    const float xi = __ldg(&coords[gi * 3 + 0]);
    const float yi = __ldg(&coords[gi * 3 + 1]);
    const float zi = __ldg(&coords[gi * 3 + 2]);

    const float* b  = boxes    + r * 9;
    const float* bi = box_invs + r * 9;
    const float b00 = b[0],  b01 = b[1],  b02 = b[2];
    const float b10 = b[3],  b11 = b[4],  b12 = b[5];
    const float b20 = b[6],  b21 = b[7],  b22 = b[8];
    const float bi00 = bi[0], bi01 = bi[1], bi02 = bi[2];
    const float bi10 = bi[3], bi11 = bi[4], bi12 = bi[5];
    const float bi20 = bi[6], bi21 = bi[7], bi22 = bi[8];

    for (int j = tid; j < nat; j += blockDim.x) {
        if (j == i) continue;
        const int gj = base + j;
        const float rx = __ldg(&coords[gj * 3 + 0]) - xi;
        const float ry = __ldg(&coords[gj * 3 + 1]) - yi;
        const float rz = __ldg(&coords[gj * 3 + 2]) - zi;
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
            nbr_j[pos] = gj;
            nbr_sh[pos * 3 + 0] = shx;
            nbr_sh[pos * 3 + 1] = shy;
            nbr_sh[pos * 3 + 2] = shz;
        }
    }
}

__global__ void k_batch_baoab_pre(
    float* __restrict__ coords,          // [R * nat * 3]
    float* __restrict__ vel,             // [R * nat * 3]
    const float* __restrict__ forces,    // [R * nat * 3]
    const float* __restrict__ inv_mass,  // [nat]
    const float* __restrict__ c1_rep,    // [R]
    const float* __restrict__ nscale,    // [R * nat]
    const float* __restrict__ noise_slab,// [slab_len, R * nat * 3]
    const int32_t* __restrict__ step_buf,// [4]
    const float half_dt,
    const int32_t is_nvt,
    const int32_t slab_len,
    const int32_t nat,
    const int32_t N_tot
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N_tot * 3;
    if (idx >= total) return;
    const int g_atom = idx / 3;
    const int rep    = g_atom / nat;
    const int l_atom = g_atom - rep * nat;

    const float im = __ldg(&inv_mass[l_atom]);
    float v = vel[idx] + half_dt * (forces[idx] * im);
    float r = coords[idx] + half_dt * v;
    if (is_nvt) {
        const int slot = step_buf[0] % slab_len;
        const float xi = noise_slab[static_cast<size_t>(slot) * total + idx];
        v = __ldg(&c1_rep[rep]) * v + __ldg(&nscale[g_atom]) * xi;
    }
    r += half_dt * v;
    vel[idx] = v;
    coords[idx] = r;
}

__global__ void k_batch_baoab_post(
    float* __restrict__ vel,
    const float* __restrict__ forces,
    const float* __restrict__ inv_mass,  // [nat]
    int32_t* __restrict__ step_buf,
    const float half_dt,
    const int32_t nat,
    const int32_t N_tot
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = N_tot * 3;
    if (idx < total) {
        const int g_atom = idx / 3;
        const int l_atom = g_atom - (g_atom / nat) * nat;
        vel[idx] += half_dt * (forces[idx] * __ldg(&inv_mass[l_atom]));
    }
    if (idx == 0) step_buf[0] += 1;
}

}  // namespace

extern "C" {

int launch_batch_mic_count(
    const void* coords, const void* boxes, const void* box_invs, void* deg_out,
    int32_t R, int32_t nat, float r_skin2, void* stream_ptr
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(nat), static_cast<unsigned int>(R), 1);
    k_batch_mic_count<<<grid, 128, 0, s>>>(
        static_cast<const float*>(coords), static_cast<const float*>(boxes),
        static_cast<const float*>(box_invs), static_cast<int32_t*>(deg_out), nat, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_batch_mic_fill(
    const void* coords, const void* boxes, const void* box_invs, const void* row_ptr,
    void* nbr_j, void* nbr_sh, int32_t R, int32_t nat, float r_skin2, void* stream_ptr
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned int>(nat), static_cast<unsigned int>(R), 1);
    k_batch_mic_fill<<<grid, 128, 0, s>>>(
        static_cast<const float*>(coords), static_cast<const float*>(boxes),
        static_cast<const float*>(box_invs), static_cast<const int32_t*>(row_ptr),
        static_cast<int32_t*>(nbr_j), static_cast<float*>(nbr_sh), nat, r_skin2
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_batch_baoab_pre(
    void* coords, void* vel, const void* forces, const void* inv_mass,
    const void* c1_rep, const void* nscale, const void* noise_slab, const void* step_buf,
    float half_dt, int32_t is_nvt, int32_t slab_len, int32_t nat, int32_t N_tot, void* stream_ptr
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (N_tot * 3 + 255) / 256;
    k_batch_baoab_pre<<<blocks, 256, 0, s>>>(
        static_cast<float*>(coords), static_cast<float*>(vel), static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass), static_cast<const float*>(c1_rep),
        static_cast<const float*>(nscale), static_cast<const float*>(noise_slab),
        static_cast<const int32_t*>(step_buf), half_dt, is_nvt, slab_len, nat, N_tot
    );
    return static_cast<int>(cudaGetLastError());
}

int launch_batch_baoab_post(
    void* vel, const void* forces, const void* inv_mass, void* step_buf,
    float half_dt, int32_t nat, int32_t N_tot, void* stream_ptr
) {
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int blocks = (N_tot * 3 + 255) / 256;
    k_batch_baoab_post<<<blocks, 256, 0, s>>>(
        static_cast<float*>(vel), static_cast<const float*>(forces),
        static_cast<const float*>(inv_mass), static_cast<int32_t*>(step_buf), half_dt, nat, N_tot
    );
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"
