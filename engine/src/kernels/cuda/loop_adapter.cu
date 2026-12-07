// src/kernels/cuda/loop_adapter.cu - Looped Qwen4-35B-A3B (q4_lite, STRATA_WITH_LOOP) safetensors loader & CUDA/HIP kernels.
//
// Unified device backend for all three looped-core checkpoint families parsed by loop_adapter_parse_config:
//   1. Sol62-v1 (format == "mlx_serve_looped_qwen4_exp_v1"): transposed *_t matrices, 0-centred [4, 2048] norms (1 + w),
//      pre-tanh'd pass.{p}.* gates (one_plus_dkappa_tanh -> dk_eff = v - 1), sparse mixer.{l}.*, s_hat_rms_match + delta_rms_match.
//   2. alesha_v3 & upstream gated_workspace (format == ""): 1-centred [8192] norms, core_steps.{i}.mixer.* (sparse or dense
//      via LoopAdapter::mixer_at), per-pass folded gates (tanh-folded when delta_rms_match), Zero-LoRA fast-path (skips upload
//      and hook registration whenever max_abs(b_eff) == 0).
//   3. strata_dual_coda_loop_v1 (dual_coda == true): anchor restart on extra passes, mixers.{l}.* with SiLU bottleneck on
//      (m_prev - x), block-output LoRAs (scale 0.25) and sticky-</think> coda LoRA attenuation.
//
// RDNA2 HIP (gfx1030, Wave32) notes:
//   * Uses f32_from_f16 / bf16_from_f32 / f32_from_bf16 bit helpers (zero __half2float intrinsics).
//   * WorkspaceEntry and CrossPassMixer projection matrices are stored in BF16 on device; batched prefill uses cublasGemmEx
//     (CUDA_R_16BF -> CUDA_R_32F, CUBLAS_COMPUTE_32F) backed by a pre-allocated workspace and load-time non-capturing pre-warm
//     at T=1 and T=16 so rocBLAS/Tensile never allocates inside hipStreamBeginCapture.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "loop_adapter.cu warp reductions assume Wave32 (RDNA2/RDNA3)"
#endif

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 256;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 17;  // T <= 16 decode/verify windows run direct Wave32 kernels (capture-free)
constexpr size_t kBlasWorkspaceBytes = 4ull << 20;
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::map<std::string, std::string> meta;
    std::vector<LoopTensorEntry> entries;
    uint64_t data_base = 0;
    if (!loop_safetensors_header(path, meta, &entries, &data_base, err)) return false;

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "loop_adapter: cannot open " + path;
        return false;
    }
    std::vector<uint8_t> raw;
    for (const LoopTensorEntry& e : entries) {
        uint64_t nelem = 1;
        for (int64_t dim : e.shape) {
            if (dim < 0) {
                err = "loop_adapter: negative shape dimension in '" + e.name + "'";
                return false;
            }
            nelem *= (uint64_t) dim;
        }
        const uint64_t nbytes = e.end - e.begin;
        raw.resize((size_t) nbytes);
        if (nbytes > 0) {
            f.seekg((std::streamoff) (data_base + e.begin), std::ios::beg);
            f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
            if (!f) {
                err = "loop_adapter: truncated tensor data for '" + e.name + "'";
                return false;
            }
        }
        HostTensor ht;
        ht.shape = e.shape;
        ht.data.resize((size_t) nelem);
        if (e.dtype == "F32") {
            if (nbytes != nelem * 4) {
                err = "loop_adapter: F32 byte size mismatch for '" + e.name + "'";
                return false;
            }
            if (nbytes > 0) std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (e.dtype == "BF16") {
            if (nbytes != nelem * 2) {
                err = "loop_adapter: BF16 byte size mismatch for '" + e.name + "'";
                return false;
            }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t) i] = f32_from_bf16(src[i]);
        } else if (e.dtype == "F16") {
            if (nbytes != nelem * 2) {
                err = "loop_adapter: F16 byte size mismatch for '" + e.name + "'";
                return false;
            }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[(size_t) i] = f32_from_f16(src[i]);
        } else {
            err = "loop_adapter: unsupported dtype '" + e.dtype + "' for '" + e.name + "'";
            return false;
        }
        out.emplace(e.name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

std::vector<float> transpose_2d(const std::vector<float>& src, int rows, int cols) {
    std::vector<float> dst((size_t) rows * (size_t) cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[(size_t) c * (size_t) rows + (size_t) r] = src[(size_t) r * (size_t) cols + (size_t) c];
        }
    }
    return dst;
}

float max_abs_vec(const std::vector<float>& v) {
    float m = 0.0f;
    for (float x : v) {
        const float ax = std::fabs(x);
        if (ax > m) m = ax;
    }
    return m;
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;     // [hc_dim] FP32 (1-centred effective weights)
    float* norm_a_w = nullptr;     // [hc_dim] FP32 (1-centred effective weights)
    uint16_t* entry_a = nullptr;   // [entry_rank, 2 * hc_dim] BF16 row-major
    uint16_t* entry_b = nullptr;   // [hc_dim, entry_rank] BF16 row-major
    std::vector<float*> gs_eff;    // per extra pass [hc_dim] FP32 (pre-folded)
    std::vector<float*> gm_eff;    // per extra pass [hc_dim] FP32 (pre-folded)
};

struct CrossPassMixerStepDev {
    bool present = false;
    float* norm_w = nullptr;       // [hc_dim] FP32 (1-centred effective weights)
    uint16_t* mix_a = nullptr;     // [mixer_rank, hc_dim] BF16 row-major
    uint16_t* mix_b = nullptr;     // [hc_dim, mixer_rank] BF16 row-major
    std::vector<float*> g_eff;     // per extra pass [hc_dim] FP32
    std::vector<float*> dk_eff;    // per extra pass [hc_dim] FP32 (effective delta_kappa: R_out = x + dk*x + g*delta)
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    void* d_blas_ws = nullptr;
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;

    // Fixed scratch buffers (zero token-path allocs, CUDA/HIP-Graph safe)
    float* d_lora_tmp = nullptr;       // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;    // [kChunkTok, kMaxRank] (dedicated for shared-expert side stream)
    float* d_f16_tmp = nullptr;        // [kChunkTok, max_f16_in_dim] (only allocated when total_lora_hooks > 0)
    int max_f16_in_dim = 0;
    float* d_ws_ns = nullptr;          // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;          // [kChunkTok, hc_dim] (also reused for delta [nt, hc_dim])
    float* d_ws_rms = nullptr;         // [kChunkTok, hc] (rms_a)
    float* d_ws_rms_ns = nullptr;      // [kChunkTok, hc] (rms_ns when s_hat_rms_match)
    uint16_t* d_bf16_act = nullptr;    // [kChunkTok, 2 * hc_dim] BF16 activation staging for cublasGemmEx
    uint16_t* d_bf16_tmp = nullptr;    // [kChunkTok, kMaxRank] BF16 rank staging for cublasGemmEx
    float* d_zero = nullptr;           // [hc_dim] zeros (dual-coda mixer has no delta_kappa term)

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    uint16_t* upload_bf16(const std::vector<float>& v, std::string& err) {
        std::vector<uint16_t> bf(v.size());
        for (size_t i = 0; i < v.size(); ++i) bf[i] = bf16_from_f32(v[i]);
        uint16_t* p = static_cast<uint16_t*>(alloc_dev(bf.size() * sizeof(uint16_t), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, bf.data(), bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        d_blas_ws = nullptr;
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        d_ws_rms_ns = nullptr;
        d_bf16_act = nullptr;
        d_bf16_tmp = nullptr;
        d_zero = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ GPU KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float smem[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum_f(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < 8) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_x_out [n_tok, hc] stores sqrt(mean(x^2) + eps);
// Optional rms_y_out [n_tok, hc] stores sqrt(mean(out^2) + eps) (used by s_hat_rms_match).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_x_out,
                                       float* __restrict__ rms_y_out, int n_embd, int hc, float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum_x = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float v = xr[i];
        sum_x += v * v;
    }
    const float tot_x = block_sum_256(sum_x);
    const float ms_x = tot_x / (float) n_embd + eps;
    const float inv_x = rsqrtf(ms_x);
    if (tid == 0 && rms_x_out != nullptr) {
        rms_x_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms_x);
    }

    float sum_y = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float yv = xr[i] * inv_x * wr[i];
        yr[i] = yv;
        if (rms_y_out != nullptr) sum_y += yv * yv;
    }
    if (rms_y_out != nullptr) {
        const float tot_y = block_sum_256(sum_y);
        if (tid == 0) {
            rms_y_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(tot_y / (float) n_embd + eps);
        }
    }
}

// Convert contiguous FP32 buffer to BF16 for cublasGemmEx
__global__ void f32_to_bf16_flat_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (idx < n) dst[idx] = bf16_from_f32(src[idx]);
}

// Pack [ns, na] ([nt, hc_dim] + [nt, hc_dim]) into contiguous [nt, 2 * hc_dim] BF16 for single cublasGemmEx call
__global__ void pack_ns_na_bf16_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                       uint16_t* __restrict__ dst, int hc_dim, int nt) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t row_w = (size_t) (2 * hc_dim);
    const size_t total = (size_t) nt * row_w;
    if (idx >= total) return;
    const int t = (int) (idx / row_w);
    const int c = (int) (idx % row_w);
    const float v = (c < hc_dim) ? ns[(size_t) t * (size_t) hc_dim + (size_t) c]
                                 : na[(size_t) t * (size_t) hc_dim + (size_t) (c - hc_dim)];
    dst[idx] = bf16_from_f32(v);
}

// BF16 down-projection over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_bf16_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                             const uint16_t* __restrict__ entry_a, float* __restrict__ tmp,
                                             int hc_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const uint16_t* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += 256) {
        sum += nsr[k] * f32_from_bf16(ar[k]) + nar[k] * f32_from_bf16(ar[hc_dim + k]);
    }
    const float tot = block_sum_256(sum);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

// BF16 down-projection: tmp[t, r] = sum_k x[t, k] * A_bf16[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void proj_a_bf16_kernel(const float* __restrict__ x, int x_ld, const uint16_t* __restrict__ a,
                                   float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const uint16_t* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += 256) sum += xr[k] * f32_from_bf16(ar[k]);
    const float tot = block_sum_256(sum);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

// BF16 up-projection into delta [nt, out_dim]: delta[t, o] = sum_r tmp[t, r] * B_bf16[o, r]
// Caches tmp[t, 0..rank-1] in shared memory for reuse across 256 output rows.
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void proj_b_bf16_kernel(const float* __restrict__ tmp, const uint16_t* __restrict__ b_bf16,
                                   float* __restrict__ out, int out_dim, int rank) {
    __shared__ float s_tmp[kMaxRank];
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    for (int r = tid; r < rank; r += 256) s_tmp[r] = tr[r];
    __syncthreads();

    const int o = blockIdx.x * 256 + tid;
    if (o >= out_dim) return;
    const uint16_t* br = b_bf16 + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += s_tmp[r] * f32_from_bf16(br[r]);
    out[(size_t) t * (size_t) out_dim + (size_t) o] = acc;
}

// Unified WorkspaceEntry stream-wise combine on precomputed delta [nt, hc_dim]:
//   scale_s = s_hat_rms_match ? (rms_a[t, c] / rms_ns[t, c]) : rms_a[t, c]
//   s_hat   = ns[t, c, d] * scale_s
//   scale_d = delta_rms_match ? (rms_a[t, c] / rms(delta[t, c, :])) : 1.0f
//   R_out   = a + gs_eff * (s_hat - a) + gm_eff * (delta * scale_d)
// Launch: grid(hc, n_tok), block(256)
__global__ void workspace_combine_delta_stream_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                                      const float* __restrict__ rms_a,
                                                      const float* __restrict__ rms_ns,
                                                      const float* __restrict__ delta,
                                                      const float* __restrict__ gs_eff,
                                                      const float* __restrict__ gm_eff, float* __restrict__ R_out,
                                                      int n_embd, int hc, bool s_hat_rms_match,
                                                      bool delta_rms_match, float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t wbase = (size_t) c * (size_t) n_embd;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const size_t r_idx = (size_t) t * (size_t) hc + (size_t) c;
    const float ra = rms_a[r_idx];
    const float scale_s = s_hat_rms_match ? (ra / rms_ns[r_idx]) : ra;

    float scale_d = 1.0f;
    if (delta_rms_match) {
        float sum_d = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            const float dv = delta[base + (size_t) i];
            sum_d += dv * dv;
        }
        const float rms_d = sqrtf(block_sum_256(sum_d) / (float) n_embd + eps);
        scale_d = ra / rms_d;
    }

    for (int i = tid; i < n_embd; i += 256) {
        const size_t idx = base + (size_t) i;
        const size_t j = wbase + (size_t) i;
        const float af = anchor[idx];
        const float s_hat = ns[idx] * scale_s;
        const float dv = delta[idx] * scale_d;
        R_out[idx] = af + gs_eff[j] * (s_hat - af) + gm_eff[j] * dv;
    }
}

// Unified CrossPassMixer stream-wise combine on precomputed delta [nt, hc_dim]:
//   scale_d = delta_rms_match ? (rms(x[t, c, :]) / rms(delta[t, c, :])) : 1.0f
//   R_out   = x + dk_eff * x + g_eff * (delta * scale_d)
// Safe when R_out aliases x.
// Launch: grid(hc, n_tok), block(256)
__global__ void mixer_combine_delta_stream_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                                  const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                                  float* __restrict__ R_out, int n_embd, int hc,
                                                  bool delta_rms_match, float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t wbase = (size_t) c * (size_t) n_embd;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;

    float scale_d = 1.0f;
    if (delta_rms_match) {
        float sum_x = 0.0f;
        float sum_d = 0.0f;
        for (int i = tid; i < n_embd; i += 256) {
            const float xv = x[base + (size_t) i];
            const float dv = delta[base + (size_t) i];
            sum_x += xv * xv;
            sum_d += dv * dv;
        }
        __shared__ float s_x[8], s_d[8];
        const int lane = tid & 31, warp = tid >> 5;
        sum_x = warp_sum_f(sum_x);
        sum_d = warp_sum_f(sum_d);
        if (lane == 0) {
            s_x[warp] = sum_x;
            s_d[warp] = sum_d;
        }
        __syncthreads();
        if (warp == 0) {
            float tx = (tid < 8) ? s_x[tid] : 0.0f;
            float td = (tid < 8) ? s_d[tid] : 0.0f;
            tx = warp_sum_f(tx);
            td = warp_sum_f(td);
            if (tid == 0) {
                const float rms_x = sqrtf(tx / (float) n_embd + eps);
                const float rms_d = sqrtf(td / (float) n_embd + eps);
                s_x[0] = rms_x / rms_d;
            }
        }
        __syncthreads();
        scale_d = s_x[0];
    }

    for (int i = tid; i < n_embd; i += 256) {
        const size_t idx = base + (size_t) i;
        const size_t j = wbase + (size_t) i;
        const float xv = x[idx];
        R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * (delta[idx] * scale_d);
    }
}

// Project A (FP32 LoRA): tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += 256) sum += xr[k] * ar[k];
    const float tot = block_sum_256(sum);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += 256) {
        sum += f32_from_f16(xr[k]) * ar[k];
    }
    const float tot = block_sum_256(sum);
    if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    __shared__ float s_tmp[kMaxRank];
    const int tid = threadIdx.x;
    const int t = blockIdx.y;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    for (int r = tid; r < rank; r += 256) s_tmp[r] = tr[r];
    __syncthreads();

    const int o = blockIdx.x * 256 + tid;
    if (o >= out_dim) return;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += s_tmp[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// Elementwise FP16 -> FP32 row pack for BLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = f32_from_f16(src[(size_t) r * (size_t) src_ld + (size_t) c]);
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match and Sol62 outlier soft-clamp.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float dv = cv - rr[i];
        sc += cv * cv;
        sd += dv * dv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sd = warp_sum_f(sd);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < 8) ? s1[tid] : 0.0f;
        float t2 = (tid < 8) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_d = sqrtf(t2 / (float) n_embd + 1e-6f);
            const float ratio = rms_d / rms_c;
            s1[0] = rms_c;
            s2[0] = (ratio > 2.0f) ? (omega * (2.0f / ratio)) : omega;
        }
    }
    __syncthreads();
    const float rms_c = s1[0];
    const float w_eff = s2[0];

    float sb = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float bv = cv + w_eff * (cv - rr[i]);
        sb += bv * bv;
    }
    sb = warp_sum_f(sb);
    if (lane == 0) s1[warp] = sb;
    __syncthreads();
    if (warp == 0) {
        float tb = (tid < 8) ? s1[tid] : 0.0f;
        tb = warp_sum_f(tb);
        if (tid == 0) {
            const float rms_b = sqrtf(tb / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float bv = cv + w_eff * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (Graph-safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_per_tok_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                              float* __restrict__ R_out, const float* __restrict__ omega_per_tok,
                                              int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += 256) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sd = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float dv = cv - rr[i];
        sc += cv * cv;
        sd += dv * dv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sd = warp_sum_f(sd);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sd; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < 8) ? s1[tid] : 0.0f;
        float t2 = (tid < 8) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_d = sqrtf(t2 / (float) n_embd + 1e-6f);
            const float ratio = rms_d / rms_c;
            s1[0] = rms_c;
            s2[0] = (ratio > 2.0f) ? (omega * (2.0f / ratio)) : omega;
        }
    }
    __syncthreads();
    const float rms_c = s1[0];
    const float w_eff = s2[0];

    float sb = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float bv = cv + w_eff * (cv - rr[i]);
        sb += bv * bv;
    }
    sb = warp_sum_f(sb);
    if (lane == 0) s1[warp] = sb;
    __syncthreads();
    if (warp == 0) {
        float tb = (tid < 8) ? s1[tid] : 0.0f;
        tb = warp_sum_f(tb);
        if (tid == 0) {
            const float rms_b = sqrtf(tb / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += 256) {
        const float cv = cr[i];
        const float bv = cv + w_eff * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// strata_dual_coda_loop_v1 mixer, step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]
// Launch: grid(n_tok), block(256)
__global__ void dual_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ w1, float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += 256) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    const float tot = block_sum_256(sum);
    const float inv = rsqrtf(tot / (float) hc_dim + eps);
    for (int k = tid; k < hc_dim; k += 256) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

__global__ void silu_inplace_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// tmp[t, :] *= cd where flag[t] > 0.5 (dual-coda LoRA after-</think> attenuation)
__global__ void scale_rows_flag_kernel(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag,
                                       float cd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * rank) return;
    if (flag[idx / rank] > 0.5f) tmp[idx] *= cd;
}

// ================================ UPLOAD HELPERS ================================

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    if (pfx.empty() || pfx.back() == '.') return true;
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() && itb == tensors.end()) return true;  // both absent is normal (e.g. GDN vs QSA or Sol62)
    if (ita == tensors.end() || itb == tensors.end()) {
        err = "loop_adapter: incomplete LoRA pair (missing lora_a or lora_b) for " + pfx;
        return false;
    }
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if ((itp == tensors.end()) != (itr == tensors.end())) {
            err = "loop_adapter: incomplete LoRA pass/rem delta pair for " + pfx;
            return false;
        }
        if (itp != tensors.end()) {
            if (itp->second.shape.size() != 2 || itr->second.shape.size() != 2 ||
                itp->second.shape[1] != rank || itr->second.shape[1] != rank ||
                itp->second.shape[0] <= 0 || itr->second.shape[0] != itp->second.shape[0]) {
                err = "loop_adapter: invalid LoRA pass/rem delta shape for " + pfx;
                return false;
            }
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    // Zero-LoRA fast-path (alesha_v3 / strip_zero_loras): skip device upload and hook registration when B is identically 0.
    if (max_abs_vec(b_eff) == 0.0f || max_abs_vec(ta.data) == 0.0f) {
        dst = LoopLoraPair{};
        return true;
    }
    dst.a = st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

void prewarm_blas(LoopAdapterStore& st, const LoopAdapter& cfg) {
    if (st.blas == nullptr) return;
    cudaStream_t warm_s = nullptr;
    if (cudaStreamCreateWithFlags(&warm_s, cudaStreamNonBlocking) != cudaSuccess) warm_s = nullptr;
    bool blas_ok = (cublasSetStream(st.blas, warm_s) == CUBLAS_STATUS_SUCCESS);

    const int hc_dim = (int) cfg.hc_dim;
    const float one = 1.0f, zero = 0.0f;
    const int warm_nts[3] = {1, 16, kChunkTok};

    const CrossPassMixerStepDev* first_mx = nullptr;
    for (const auto& mx : st.mixers) {
        if (mx.present && mx.mix_a != nullptr && mx.mix_b != nullptr) {
            first_mx = &mx;
            break;
        }
    }

    for (int nt : warm_nts) {
        if (!blas_ok) break;
        if (st.we.entry_a != nullptr && st.we.entry_b != nullptr && cfg.entry_rank > 0) {
            if (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, cfg.entry_rank, nt, 2 * hc_dim, &one, st.we.entry_a,
                             CUDA_R_16BF, 2 * hc_dim, st.d_bf16_act, CUDA_R_16BF, 2 * hc_dim, &zero, st.d_lora_tmp,
                             CUDA_R_32F, cfg.entry_rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS ||
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, cfg.entry_rank, &one, st.we.entry_b,
                             CUDA_R_16BF, cfg.entry_rank, st.d_bf16_tmp, CUDA_R_16BF, cfg.entry_rank, &zero, st.d_ws_na,
                             CUDA_R_32F, hc_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                blas_ok = false;
                break;
            }
        }
        if (first_mx != nullptr && cfg.mixer_rank > 0) {
            if (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, cfg.mixer_rank, nt, hc_dim, &one, first_mx->mix_a,
                             CUDA_R_16BF, hc_dim, st.d_bf16_act, CUDA_R_16BF, hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F,
                             cfg.mixer_rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS ||
                cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, cfg.mixer_rank, &one, first_mx->mix_b,
                             CUDA_R_16BF, cfg.mixer_rank, st.d_bf16_tmp, CUDA_R_16BF, cfg.mixer_rank, &zero, st.d_ws_na,
                             CUDA_R_32F, hc_dim, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                blas_ok = false;
                break;
            }
        }
        if (cfg.total_lora_hooks > 0 && st.d_f16_tmp != nullptr) {
            for (const auto& lp : st.core_loras) {
                if (!lp.valid()) continue;
                if (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp.rank, nt, lp.in_dim, &one, lp.a, CUDA_R_32F,
                                 lp.in_dim, st.d_f16_tmp, CUDA_R_32F, lp.in_dim, &zero, st.d_lora_tmp, CUDA_R_32F,
                                 lp.rank, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
                    blas_ok = false;
                }
                break;
            }
        }
    }

    if (warm_s != nullptr) {
        if (cudaStreamSynchronize(warm_s) != cudaSuccess) blas_ok = false;
        cudaStreamDestroy(warm_s);
    } else {
        if (cudaDeviceSynchronize() != cudaSuccess) blas_ok = false;
    }
    if (!blas_ok) {
        std::fprintf(stderr, "strata loop_adapter: cuBLAS/hipBLAS pre-warm failed; disabling BLAS and using Wave32 kernels\n");
        cublasDestroy(st.blas);
        st.blas = nullptr;
        return;
    }
    cublasSetStream(st.blas, nullptr);
}

bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = (total_hooks > 0) ? max_in_dim : 0;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    if (!st.d_lora_tmp) { st.reset(); return false; }
    if (total_hooks > 0) {
        st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
        st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
        if (!st.d_sh_lora_tmp || !st.d_f16_tmp) { st.reset(); return false; }
    }
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    st.d_ws_rms_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    st.d_bf16_act =
        static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * (size_t) (2 * cfg.hc_dim) * sizeof(uint16_t), err));
    st.d_bf16_tmp = static_cast<uint16_t*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(uint16_t), err));
    st.d_blas_ws = st.alloc_dev(kBlasWorkspaceBytes, err);
    if (!st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms || !st.d_ws_rms_ns || !st.d_bf16_act || !st.d_bf16_tmp ||
        !st.d_blas_ws) {
        st.reset();
        return false;
    }

    // Zero the scratch buffers once so load-time BLAS pre-warm never multiplies uninitialized NaNs.
    cudaMemset(st.d_bf16_act, 0, (size_t) kChunkTok * (size_t) (2 * cfg.hc_dim) * sizeof(uint16_t));
    cudaMemset(st.d_bf16_tmp, 0, (size_t) kChunkTok * kMaxRank * sizeof(uint16_t));
    if (st.d_f16_tmp != nullptr) {
        cudaMemset(st.d_f16_tmp, 0, (size_t) kChunkTok * (size_t) max_in_dim * sizeof(float));
    }

    if (cublasCreate(&st.blas) == CUBLAS_STATUS_SUCCESS) {
        cublasSetWorkspace(st.blas, st.d_blas_ws, kBlasWorkspaceBytes);
    } else {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }

    cfg.total_lora_hooks = total_hooks;
    prewarm_blas(st, cfg);
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py)
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.num_passes - 1;
    if (extra_p > 2) {
        err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)";
        return false;
    }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        if (!cfg.mixer_at(i)) continue;
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] ||
            (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        if (cfg.mixer_rank <= 0 || cfg.mixer_rank > kMaxRank) {
            err = "loop_adapter: dual-coda mixer rank exceeds " + std::to_string(kMaxRank);
            return false;
        }
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));
        auto& mx = st.mixers[(size_t) i];
        mx.present = true;
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_bf16(ma->data, err);
        mx.mix_b = st.upload_bf16(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] ||
            ta->shape[0] <= 0 || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        if (max_abs_vec(b_eff) == 0.0f || max_abs_vec(ta->data) == 0.0f) {
            dst = LoopLoraPair{};
            return true;
        }
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p) {
        for (int i = 0; i < core_len; ++i) {
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." +
                                      std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]])) {
                    return false;
                }
            }
        }
    }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        for (int k = 0; k < 2; ++k) {
            const std::string b =
                "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) {
                return false;
            }
        }
    }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) {
        err = "loop_adapter: meta.cd_omega is shorter than the coda";
        return false;
    }
    return true;
}

// Sol62-v1 (format == "mlx_serve_looped_qwen4_exp_v1")
bool upload_sol62_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                        std::string& err) {
    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };
    auto find_sol62_pass_tensor = [&](int p, const std::string& suffix) -> const HostTensor* {
        for (int cand = p; cand >= 1; --cand) {
            auto it = tensors.find("pass." + std::to_string(cand) + "." + suffix);
            if (it != tensors.end()) return &it->second;
        }
        err = "loop_adapter: missing tensor 'pass." + std::to_string(p) + "." + suffix + "'";
        return nullptr;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int hc_dim = (int) cfg.hc_dim;

    // 1. WorkspaceEntry
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea_t = req("workspace_entry.entry_a_t");
        const HostTensor* eb_t = req("workspace_entry.entry_b_t");
        if (!ns_w || !na_w || !ea_t || !eb_t) return false;
        if ((int) ns_w->data.size() != hc_dim || (int) na_w->data.size() != hc_dim || ea_t->shape.size() != 2 ||
            ea_t->shape[0] != 2 * hc_dim || eb_t->shape.size() != 2 || eb_t->shape[0] != ea_t->shape[1] ||
            eb_t->shape[1] != hc_dim) {
            err = "loop_adapter: Sol62 workspace_entry tensor shape mismatch";
            return false;
        }
        cfg.entry_rank = (int) ea_t->shape[1];
        if (cfg.entry_rank <= 0 || cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            return false;
        }
        std::vector<float> ns_vec(ns_w->data), na_vec(na_w->data);
        if (cfg.zero_centered_norm) {
            for (float& v : ns_vec) v += 1.0f;
            for (float& v : na_vec) v += 1.0f;
        }
        const std::vector<float> ea = transpose_2d(ea_t->data, 2 * hc_dim, cfg.entry_rank);
        const std::vector<float> eb = transpose_2d(eb_t->data, cfg.entry_rank, hc_dim);
        st.we.norm_s_w = st.upload_f32(ns_vec, err);
        st.we.norm_a_w = st.upload_f32(na_vec, err);
        st.we.entry_a = st.upload_bf16(ea, err);
        st.we.entry_b = st.upload_bf16(eb, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) return false;

        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        for (int p = 1; p < num_passes; ++p) {
            const HostTensor* gs = find_sol62_pass_tensor(p, "workspace_entry.gs_tanh");
            const HostTensor* gm = find_sol62_pass_tensor(p, "workspace_entry.gm_tanh");
            if (!gs || !gm) return false;
            if ((int) gs->data.size() != hc_dim || (int) gm->data.size() != hc_dim) {
                err = "loop_adapter: Sol62 workspace_entry gate shape mismatch";
                return false;
            }
            st.we.gs_eff[(size_t) (p - 1)] = st.upload_f32(gs->data, err);
            st.we.gm_eff[(size_t) (p - 1)] = st.upload_f32(gm->data, err);
            if (!st.we.gs_eff[(size_t) (p - 1)] || !st.we.gm_eff[(size_t) (p - 1)]) return false;
        }
    }

    // 2. Sparse CrossPassMixers (mixer.{layer}.*)
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        if (!cfg.mixer_at(i)) continue;
        const int layer = cfg.core_start + i;
        const std::string pfx = "mixer." + std::to_string(layer) + ".";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma_t = req(pfx + "mix_a_t");
        const HostTensor* mb_t = req(pfx + "mix_b_t");
        if (!nw || !ma_t || !mb_t) return false;
        if ((int) nw->data.size() != hc_dim || ma_t->shape.size() != 2 || ma_t->shape[0] != hc_dim ||
            mb_t->shape.size() != 2 || mb_t->shape[0] != ma_t->shape[1] || mb_t->shape[1] != hc_dim) {
            err = "loop_adapter: Sol62 mixer shape mismatch at layer " + std::to_string(layer);
            return false;
        }
        const int r = (int) ma_t->shape[1];
        if (r <= 0 || r > kMaxRank) {
            err = "loop_adapter: Sol62 mixer rank exceeds " + std::to_string(kMaxRank);
            return false;
        }
        cfg.mixer_rank = r;
        std::vector<float> nw_vec(nw->data);
        if (cfg.zero_centered_norm) {
            for (float& v : nw_vec) v += 1.0f;
        }
        const std::vector<float> ma = transpose_2d(ma_t->data, hc_dim, r);
        const std::vector<float> mb = transpose_2d(mb_t->data, r, hc_dim);
        auto& mx = st.mixers[(size_t) i];
        mx.present = true;
        mx.norm_w = st.upload_f32(nw_vec, err);
        mx.mix_a = st.upload_bf16(ma, err);
        mx.mix_b = st.upload_bf16(mb, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) return false;

        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        for (int p = 1; p < num_passes; ++p) {
            const HostTensor* gt = find_sol62_pass_tensor(p, pfx + "gamma_tanh");
            const HostTensor* opdk = find_sol62_pass_tensor(p, pfx + "one_plus_dkappa_tanh");
            if (!gt || !opdk) return false;
            if ((int) gt->data.size() != hc_dim || (int) opdk->data.size() != hc_dim) {
                err = "loop_adapter: Sol62 mixer gate shape mismatch at layer " + std::to_string(layer);
                return false;
            }
            std::vector<float> dk_vec(opdk->data);
            for (float& v : dk_vec) v -= 1.0f;  // kernel computes xv + dk_eff * xv = (1 + dk_eff) * xv
            mx.g_eff[(size_t) (p - 1)] = st.upload_f32(gt->data, err);
            mx.dk_eff[(size_t) (p - 1)] = st.upload_f32(dk_vec, err);
            if (!mx.g_eff[(size_t) (p - 1)] || !mx.dk_eff[(size_t) (p - 1)]) return false;
        }
    }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     std::string& err) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;
    const bool per_pass_cond = cfg.per_pass_conditioning;

    if (cfg.format == kLoopFormatSol62) {
        if (!upload_sol62_parts(st, tensors, cfg, err)) { st.reset(); return false; }
    } else {
        auto req = [&](const std::string& name) -> const HostTensor* {
            auto it = tensors.find(name);
            if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
            return &it->second;
        };

        // 1. WorkspaceEntry (alesha_v3 & upstream gated_workspace)
        {
            const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
            const HostTensor* na_w = req("workspace_entry.norm_a.weight");
            const HostTensor* ea = req("workspace_entry.entry_a");
            const HostTensor* eb = req("workspace_entry.entry_b");
            const HostTensor* gsb = req("workspace_entry.g_state_base");
            const HostTensor* gmb = req("workspace_entry.g_mix_base");
            if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
            if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
                ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
                eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0] ||
                (int64_t) gsb->data.size() != cfg.hc_dim || (int64_t) gmb->data.size() != cfg.hc_dim) {
                err = "loop_adapter: workspace_entry tensor shape mismatch";
                st.reset();
                return false;
            }
            cfg.entry_rank = (int) ea->shape[0];
            if (cfg.entry_rank <= 0 || cfg.entry_rank > kMaxRank) {
                err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
                st.reset();
                return false;
            }
            std::vector<float> ns_vec(ns_w->data), na_vec(na_w->data);
            if (cfg.zero_centered_norm) {
                for (float& v : ns_vec) v += 1.0f;
                for (float& v : na_vec) v += 1.0f;
            }
            st.we.norm_s_w = st.upload_f32(ns_vec, err);
            st.we.norm_a_w = st.upload_f32(na_vec, err);
            st.we.entry_a = st.upload_bf16(ea->data, err);
            st.we.entry_b = st.upload_bf16(eb->data, err);
            if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
                st.reset();
                return false;
            }
            st.we.gs_eff.resize((size_t) extra_p, nullptr);
            st.we.gm_eff.resize((size_t) extra_p, nullptr);
            auto it_gsp = tensors.find("workspace_entry.g_state_pass");
            auto it_gsr = tensors.find("workspace_entry.g_state_rem");
            auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
            auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
            const int we_cond_cnt = (int) (it_gsp != tensors.end()) + (int) (it_gsr != tensors.end()) +
                                    (int) (it_gmp != tensors.end()) + (int) (it_gmr != tensors.end());
            if (per_pass_cond && we_cond_cnt != 0 && we_cond_cnt != 4) {
                err = "loop_adapter: incomplete workspace_entry pass/rem gate set";
                st.reset();
                return false;
            }
            int we_nsl = 0;
            if (per_pass_cond && we_cond_cnt == 4) {
                const HostTensor* conds[4] = {&it_gsp->second, &it_gsr->second, &it_gmp->second, &it_gmr->second};
                we_nsl = (conds[0]->shape.size() == 2) ? (int) conds[0]->shape[0] : 0;
                for (const HostTensor* ct : conds) {
                    if (ct->shape.size() != 2 || (int) ct->shape[0] != we_nsl || we_nsl <= 0 ||
                        ct->shape[1] != cfg.hc_dim) {
                        err = "loop_adapter: workspace_entry pass/rem gate shape mismatch";
                        st.reset();
                        return false;
                    }
                }
            }
            for (int p = 1; p < num_passes; ++p) {
                const int p_idx = p - 1;
                const int rem_idx = num_passes - 1 - p;
                std::vector<float> gs = gsb->data;
                std::vector<float> gm = gmb->data;
                if (per_pass_cond && we_cond_cnt == 4) {
                    const int pi = clamp_slot(p_idx, we_nsl, max_slot);
                    const int ri = clamp_slot(rem_idx, we_nsl, max_slot);
                    for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                        gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                          it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                        gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                          it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    }
                }
                for (float& v : gs) v = std::tanh(v);
                if (cfg.delta_rms_match) {
                    for (float& v : gm) v = std::tanh(v);
                }
                st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
                st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
                if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                    st.reset();
                    return false;
                }
            }
        }

        // 2. CrossPassMixers [core_len] (sparse via cfg.mixer_at(i) or dense)
        st.mixers.resize((size_t) core_len);
        for (int i = 0; i < core_len; ++i) {
            if (!cfg.mixer_at(i)) continue;
            const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
            const HostTensor* nw = req(pfx + "norm.weight");
            const HostTensor* ma = req(pfx + "mix_a");
            const HostTensor* mb = req(pfx + "mix_b");
            const HostTensor* gm = req(pfx + "gamma");
            const HostTensor* dk = req(pfx + "delta_kappa");
            if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
            if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
                mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0] ||
                (int64_t) gm->data.size() != cfg.hc_dim || (int64_t) dk->data.size() != cfg.hc_dim) {
                err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
                st.reset();
                return false;
            }
            const int r = (int) ma->shape[0];
            if (r <= 0 || r > kMaxRank) {
                err = "loop_adapter: mixer rank exceeds " + std::to_string(kMaxRank);
                st.reset();
                return false;
            }
            cfg.mixer_rank = r;
            std::vector<float> nw_vec(nw->data);
            if (cfg.zero_centered_norm) {
                for (float& v : nw_vec) v += 1.0f;
            }
            auto& mx = st.mixers[(size_t) i];
            mx.present = true;
            mx.norm_w = st.upload_f32(nw_vec, err);
            mx.mix_a = st.upload_bf16(ma->data, err);
            mx.mix_b = st.upload_bf16(mb->data, err);
            if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
            mx.g_eff.resize((size_t) extra_p, nullptr);
            mx.dk_eff.resize((size_t) extra_p, nullptr);
            auto it_gp = tensors.find(pfx + "gamma_pass");
            auto it_gr = tensors.find(pfx + "gamma_rem");
            auto it_dp = tensors.find(pfx + "dkappa_pass");
            auto it_dr = tensors.find(pfx + "dkappa_rem");
            const int mx_cond_cnt = (int) (it_gp != tensors.end()) + (int) (it_gr != tensors.end()) +
                                    (int) (it_dp != tensors.end()) + (int) (it_dr != tensors.end());
            if (per_pass_cond && mx_cond_cnt != 0 && mx_cond_cnt != 4) {
                err = "loop_adapter: incomplete mixer pass/rem gate set at core step " + std::to_string(i);
                st.reset();
                return false;
            }
            int mx_nsl = 0;
            if (per_pass_cond && mx_cond_cnt == 4) {
                const HostTensor* conds[4] = {&it_gp->second, &it_gr->second, &it_dp->second, &it_dr->second};
                mx_nsl = (conds[0]->shape.size() == 2) ? (int) conds[0]->shape[0] : 0;
                for (const HostTensor* ct : conds) {
                    if (ct->shape.size() != 2 || (int) ct->shape[0] != mx_nsl || mx_nsl <= 0 ||
                        ct->shape[1] != cfg.hc_dim) {
                        err = "loop_adapter: mixer pass/rem gate shape mismatch at core step " + std::to_string(i);
                        st.reset();
                        return false;
                    }
                }
            }
            for (int p = 1; p < num_passes; ++p) {
                const int p_idx = p - 1;
                const int rem_idx = num_passes - 1 - p;
                std::vector<float> gv = gm->data;
                std::vector<float> dv = dk->data;
                if (per_pass_cond && mx_cond_cnt == 4) {
                    const int pi = clamp_slot(p_idx, mx_nsl, max_slot);
                    const int ri = clamp_slot(rem_idx, mx_nsl, max_slot);
                    for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                        gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                          it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                        dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                          it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    }
                }
                if (cfg.delta_rms_match) {
                    for (float& v : gv) v = std::tanh(v);
                    for (float& v : dv) v = std::tanh(v);
                }
                mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
                mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
                if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
            }
        }
    }

    // 3. Core per-pass LoRAs (Zero-LoRA fast-path inside upload_folded_lora skips all-zero B tensors)
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                const char* sfx = target_suffix((LoopTarget) t);
                if (sfx[0] == '\0') continue;
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + sfx, cfg.lora_alpha, p_idx, rem_idx, per_pass_cond,
                                        max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            const char* sfx = target_suffix((LoopTarget) t);
            if (sfx[0] == '\0') continue;
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + sfx, cfg.lora_alpha, -1, -1, false, max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + BLAS pre-warm
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

void loop_adapter_free() {
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
}

bool loop_adapter_load(const LoopAdapterOptions& opt, std::string& summary, std::string& err) {
    loop_adapter_free();
    LoopAdapter cfg;
    if (!loop_adapter_parse_config(opt, cfg, err)) return false;
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' or dual-coda is implemented (got '" + cfg.mode + "')";
        return false;
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(cfg.ckpt_path, tensors, err)) return false;

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    summary = loop_adapter_summary(g_pub);
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.loaded()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, err);
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (la.dual_coda) {
        if (R_out != anchor) {
            cudaMemcpyAsync(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs);
        }
        return;
    }
    if (pass_idx < 0 || (size_t) pass_idx >= st.we.gs_eff.size()) return;
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, la.s_hat_rms_match ? st.d_ws_rms_ns : nullptr, n_embd, hc,
            kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, nullptr, n_embd, hc, kRmsEps);

        bool ran_blas = false;
        if (use_blas) {
            const size_t cat_elems = (size_t) nt * (size_t) (2 * hc_dim);
            pack_ns_na_bf16_kernel<<<(unsigned) ((cat_elems + 255) / 256), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.d_bf16_act, hc_dim, nt);
            const cublasStatus_t s1 = cublasGemmEx(
                st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, 2 * hc_dim, &one, st.we.entry_a, CUDA_R_16BF,
                2 * hc_dim, st.d_bf16_act, CUDA_R_16BF, 2 * hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F, rank,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (s1 == CUBLAS_STATUS_SUCCESS) {
                const size_t mid_elems = (size_t) nt * (size_t) rank;
                f32_to_bf16_flat_kernel<<<(unsigned) ((mid_elems + 255) / 256), 256, 0, cs>>>(
                    st.d_lora_tmp, st.d_bf16_tmp, mid_elems);
                // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
                const cublasStatus_t s2 = cublasGemmEx(
                    st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, CUDA_R_16BF, rank,
                    st.d_bf16_tmp, CUDA_R_16BF, rank, &zero, st.d_ws_na, CUDA_R_32F, hc_dim, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                ran_blas = (s2 == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (!ran_blas) {
            workspace_proj_a_bf16_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim]
            proj_b_bf16_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                st.d_lora_tmp, st.we.entry_b, st.d_ws_na, hc_dim, rank);
        }
        workspace_combine_delta_stream_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_rms_ns, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
            st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, la.s_hat_rms_match, la.delta_rms_match, kRmsEps);
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (core_step < 0 || (size_t) core_step >= st.mixers.size() || !la.mixer_at(core_step) ||
        !st.mixers[(size_t) core_step].present) {
        if (R_out != x) {
            cudaMemcpyAsync(R_out, x, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        }
        return;
    }
    const auto& mx = st.mixers[(size_t) core_step];
    if (pass_idx < 0 || (size_t) pass_idx >= mx.g_eff.size()) return;
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

        if (la.dual_coda) {
            dual_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x_ptr, mp_ptr, mx.norm_w, st.d_ws_ns, hc_dim, kRmsEps);
        } else {
            grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
                mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, nullptr, n_embd, hc, kRmsEps);
        }

        bool ran_blas = false;
        if (use_blas) {
            const size_t in_elems = (size_t) nt * (size_t) hc_dim;
            f32_to_bf16_flat_kernel<<<(unsigned) ((in_elems + 255) / 256), 256, 0, cs>>>(
                st.d_ws_ns, st.d_bf16_act, in_elems);
            const cublasStatus_t s1 = cublasGemmEx(
                st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, CUDA_R_16BF, hc_dim,
                st.d_bf16_act, CUDA_R_16BF, hc_dim, &zero, st.d_lora_tmp, CUDA_R_32F, rank,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (s1 == CUBLAS_STATUS_SUCCESS) {
                if (la.dual_coda) {
                    silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                }
                const size_t mid_elems = (size_t) nt * (size_t) rank;
                f32_to_bf16_flat_kernel<<<(unsigned) ((mid_elems + 255) / 256), 256, 0, cs>>>(
                    st.d_lora_tmp, st.d_bf16_tmp, mid_elems);
                const cublasStatus_t s2 = cublasGemmEx(
                    st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, CUDA_R_16BF, rank,
                    st.d_bf16_tmp, CUDA_R_16BF, rank, &zero, st.d_ws_na, CUDA_R_32F, hc_dim, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                ran_blas = (s2 == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (!ran_blas) {
            proj_a_bf16_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            if (la.dual_coda) {
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
            }
            proj_b_bf16_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                st.d_lora_tmp, mx.mix_b, st.d_ws_na, hc_dim, rank);
        }
        mixer_combine_delta_stream_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, n_embd, hc,
            !la.dual_coda && la.delta_rms_match, kRmsEps);
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = (is_sh && st.d_sh_lora_tmp != nullptr) ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        bool ran_blas = false;
        if (use_blas) {
            const cublasStatus_t s1 = cublasGemmEx(
                st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, CUDA_R_32F,
                lp->in_dim, xp, CUDA_R_32F, x_ld, &zero, tmp, CUDA_R_32F, lp->rank, CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT);
            if (s1 == CUBLAS_STATUS_SUCCESS) {
                const cublasStatus_t s2 = cublasGemmEx(
                    st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, CUDA_R_32F,
                    lp->rank, tmp, CUDA_R_32F, lp->rank, &one, yp, CUDA_R_32F, y_ld, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                ran_blas = (s2 == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (!ran_blas) {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = (is_sh && st.d_sh_lora_tmp != nullptr) ? st.d_sh_lora_tmp : st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && st.d_f16_tmp != nullptr &&
                           lp->in_dim <= st.max_f16_in_dim);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        bool ran_blas = false;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
                xp, x_ld, st.d_f16_tmp, lp->in_dim, nt);
            const cublasStatus_t s1 = cublasGemmEx(
                st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, CUDA_R_32F,
                lp->in_dim, st.d_f16_tmp, CUDA_R_32F, lp->in_dim, &zero, tmp, CUDA_R_32F, lp->rank,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (s1 == CUBLAS_STATUS_SUCCESS) {
                const cublasStatus_t s2 = cublasGemmEx(
                    st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, CUDA_R_32F,
                    lp->rank, tmp, CUDA_R_32F, lp->rank, &one, yp, CUDA_R_32F, y_ld, CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT);
                ran_blas = (s2 == CUBLAS_STATUS_SUCCESS);
            }
        }
        if (!ran_blas) {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        bool ran_a = false;
        if (use_blas) {
            ran_a = (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, CUDA_R_32F,
                                  lp->in_dim, xp, CUDA_R_32F, x_ld, &zero, tmp, CUDA_R_32F, lp->rank, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        }
        if (!ran_a) {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(
                xp, x_ld, lp->a, tmp, lp->in_dim, lp->rank);
        }
        if (gate) {
            scale_rows_flag_kernel<<<(unsigned) ((nt * lp->rank + 255) / 256), 256, 0, cs>>>(
                tmp, lp->rank, nt, flag + t0, cd);
        }
        bool ran_b = false;
        if (use_blas) {
            ran_b = (cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, CUDA_R_32F,
                                  lp->rank, tmp, CUDA_R_32F, lp->rank, &one, yp, CUDA_R_32F, y_ld, CUBLAS_COMPUTE_32F,
                                  CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        }
        if (!ran_b) {
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}

}  // namespace strata::kernels
