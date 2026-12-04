// src/prefill/dense_i8_parity.cu - the opt-in W8A8 dense path (dense_i8.cu, STRATA_DENSE_I8) on the dense prompt shapes of
// Qwen3.8-Flash-Next and q4_lite (GPU, synthetic, no model).  Exit 77 without a gfx103x card; with several, the one with the
// most memory runs it (a gfx1036 iGPU also reads as gfx103x).
//
//   dense_i8_parity            the checks
//   dense_i8_parity --bench    and the time of each product, quantizing X or reading the shared quantization
//
// Accuracy (each shape, T = 8192 and 1000, X with outlier channels): sampled rows of the last activation slice against an
// FP64 reference.  The bound comes from the rounding model, not from the output: with per-row scales s = max|v| / 127 the
// rounding errors are uniform on +-s / 2, so output (t, n) has variance s_w(n)^2 / 12 sum x^2 + s_x(t)^2 / 12 sum w^2 +
// K s_x^2 s_w^2 / 144 (the Hadamard rotation is orthonormal: sums of squares are kept), plus the FP16 output rounding.
// Pass: every output finite, relative RMS error <= 1.5x the predicted one, every |error| <= 8 predicted sigma.
// F32O: the FP32 outputs are the FP16 outputs widened, bit for bit.
// STRATA_DENSE_I8_XREUSE (x_share): a product that reads the shared quantization is bitwise the product that quantizes X
// itself, a new share generation after X changed quantizes again, and the reuse is counted.
// STRATA_DENSE_I8_UPMIX (the hc up projection, N = 4 n_embd, with gr_mix_r as its epilogue): every mixed output written and
// finite, the FP16 images bitwise hf_sat / hf of the mixed rows, and sampled rows against the mix in FP64 (exact sigmoid) of
// the FP16-out product of the same operands, within 1e-5 of sum |x_c| / 4 (__expf and the fmaf rounding are ~1e-7 of it).
#include "dense_i8.h"
#include "strata/prefill/gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <tuple>
#include <vector>

namespace {

__device__ __forceinline__ float hash_unit(uint32_t x) {   // [-1, 1)
    x ^= x >> 16; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    return (float) (x & 0xffffff) / 8388608.0f - 1.0f;
}
// X: rows of unit scale times a row factor, every 97th channel 16x (the outliers the rotation spreads)
__global__ void fill_x(__half* x, int64_t T, int64_t K, uint32_t seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * K) return;
    const int64_t t = i / K, k = i % K;
    float v = hash_unit((uint32_t) i * 2654435761u + seed) * (0.5f + (float) (t % 7) * 0.25f);
    if (k % 97 == 3) v *= 16.0f;
    x[i] = __float2half(v);
}
__global__ void fill_w(__half* w, int64_t n, uint32_t seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) w[i] = __float2half(hash_unit((uint32_t) i * 2246822519u + seed) * 0.05f);
}
__global__ void scale_x(__half* x, int64_t n, float f) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2half(__half2float(x[i]) * f);
}
__global__ void fill_f32(float* p, int64_t n, uint32_t seed, float scale, float offset) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = offset + scale * hash_unit((uint32_t) i * 2654435761u + seed);
}
// gr_mix_r_kernel's FP16 images of a mixed value: act16 on the FP16 prompt path (hf_sat) and hf
__global__ void mix_images(const float* m, int64_t n, uint16_t* e16, uint16_t* eh) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = m[i];
    e16[i] = __half_as_ushort(__float2half_rn(isnan(f) ? f : fminf(fmaxf(f, -65504.0f), 65504.0f)));
    eh[i] = __half_as_ushort(__float2half_rn(f));
}
__global__ void count_diff(const uint16_t* a, const uint16_t* b, int64_t n, unsigned long long* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && a[i] != b[i]) atomicAdd(out, 1ull);
}
__global__ void count_nonfinite(const float* m, int64_t n, unsigned long long* out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !isfinite(m[i])) atomicAdd(out, 1ull);
}
// one block per sampled row: ref[r, n] = sum_k x w (FP64), sx2[r] = sum_k x^2 (FP64); sw2[n] = sum_k w^2
__global__ void reference(const __half* x, const __half* w, const int64_t* rows, int64_t N, int64_t K, double* ref,
                          double* sx2) {
    const int64_t r = blockIdx.x, t = rows[r];
    const __half* xr = x + t * K;
    for (int64_t n = threadIdx.x; n < N; n += blockDim.x) {
        const __half* wr = w + n * K;
        double s = 0.0;
        for (int64_t k = 0; k < K; ++k) s += (double) __half2float(xr[k]) * (double) __half2float(wr[k]);
        ref[r * N + n] = s;
    }
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int64_t k = 0; k < K; ++k) s += (double) __half2float(xr[k]) * (double) __half2float(xr[k]);
        sx2[r] = s;
    }
}
__global__ void row_sumsq(const __half* w, int64_t N, int64_t K, double* sw2) {
    const int64_t n = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    double s = 0.0;
    for (int64_t k = 0; k < K; ++k) s += (double) __half2float(w[n * K + k]) * (double) __half2float(w[n * K + k]);
    sw2[n] = s;
}

bool ok(hipError_t e, const char* what) {
    if (e != hipSuccess) std::printf("FAIL: %s: %s\n", what, hipGetErrorString(e));
    return e == hipSuccess;
}
float half_to_float(uint16_t h) {
    __half v;
    std::memcpy(&v, &h, 2);
    return __half2float(v);
}

struct Shape { const char* what; int64_t N, K; };

struct Dev {
    __half *x = nullptr, *w = nullptr, *wq = nullptr;
    float *y16 = nullptr, *y32 = nullptr, *yr = nullptr;
    int64_t *rows = nullptr;
    double *ref = nullptr, *sx2 = nullptr, *sw2 = nullptr;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = false;
    for (int i = 1; i < argc; ++i) bench |= std::string(argv[i]) == "--bench";
    // the tested set of the int8 path (a variable already set by the caller wins)
    setenv("STRATA_DENSE_I8", "1", 0);
    setenv("STRATA_DENSE_I8_ROT", "1", 0);
    setenv("STRATA_DENSE_I8_QV2", "1", 0);
    setenv("STRATA_DENSE_I8_ROT64", "1", 0);
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { std::printf("dense_i8_parity: no HIP device (skip)\n"); return 77; }
    int dev = -1;
    hipDeviceProp_t p{};
    for (int i = 0; i < ndev; ++i) {
        hipDeviceProp_t q{};
        if (hipGetDeviceProperties(&q, i) != hipSuccess) { (void) hipGetLastError(); continue; }
        if (std::strncmp(q.gcnArchName, "gfx103", 6) != 0) continue;
        auto rank = [](const hipDeviceProp_t& x) {
            return std::tuple<int, int, size_t>(!x.integrated ? 1 : 0,
                                                std::strncmp(x.gcnArchName, "gfx1030", 7) == 0 ? 1 : 0,
                                                x.totalGlobalMem);
        };
        if (dev < 0 || rank(q) > rank(p)) { dev = i; p = q; }
    }
    if (dev < 0) { std::printf("dense_i8_parity: no gfx103x device (skip)\n"); return 77; }
    if (!ok(hipSetDevice(dev), "set device")) return 1;
    std::printf("dense_i8_parity: device %d %s (%s), STRATA_DENSE_I8_ROT=%s QV2=%s ROT64=%s\n", dev, p.name, p.gcnArchName,
                std::getenv("STRATA_DENSE_I8_ROT"), std::getenv("STRATA_DENSE_I8_QV2"), std::getenv("STRATA_DENSE_I8_ROT64"));
    hipStream_t st = nullptr;
    if (!ok(hipStreamCreate(&st), "stream")) return 1;

    // Flash-Next (n_embd 2560, hc_lr 320), then q4_lite (n_embd 2048, hc_lr 256, GDN 16 key / 32 value heads of 128, QSA 16 x 256
    // query heads with their gate + 2 KV heads, shared expert 512, 256 experts, indexer 4 x 128): every dense product its prompt
    // path sends through Gemm::native / Gemm::bf16 (alpha / beta, N = 32, are below the path's N >= 64)
    const Shape shapes[] = {{"gdn qkv", 10240, 2560}, {"gdn gate", 6144, 2560}, {"gdn out (ssm_out)", 2560, 6144},
                            {"qsa q", 12288, 2560}, {"qsa k", 512, 2560}, {"shexp gate", 640, 2560},
                            {"shexp down", 2560, 640}, {"hc down", 320, 10240}, {"hc up", 10240, 320},
                            {"q4 gdn qkv, qsa q", 8192, 2048}, {"q4 gdn gate", 4096, 2048},
                            {"q4 ssm_out, attn_out", 2048, 4096}, {"q4 k/v, idx q, sh g/u", 512, 2048},
                            {"q4 shexp down", 2048, 512}, {"q4 router", 256, 2048}, {"q4 indexer k", 128, 2048},
                            {"q4 hc down", 256, 8192}, {"q4 hc up", 8192, 256}};
    const int64_t TMAX = 8192, SR = 128;   // SR sampled rows
    int64_t NMAX = 0, KMAX = 0, NKMAX = 0;
    for (const Shape& s : shapes) {
        NMAX = std::max(NMAX, s.N);
        KMAX = std::max(KMAX, s.K);
        NKMAX = std::max(NKMAX, s.N * s.K);
    }
    Dev d;
    if (!ok(hipMalloc((void**) &d.x, (size_t) TMAX * KMAX * 2), "x") || !ok(hipMalloc((void**) &d.w, (size_t) NKMAX * 2), "w") ||
        !ok(hipMalloc((void**) &d.wq, (size_t) NKMAX * 2), "wq") || !ok(hipMalloc((void**) &d.y16, (size_t) TMAX * NMAX * 4), "y16") ||
        !ok(hipMalloc((void**) &d.y32, (size_t) TMAX * NMAX * 4), "y32") || !ok(hipMalloc((void**) &d.yr, (size_t) TMAX * NMAX * 4), "yr") ||
        !ok(hipMalloc((void**) &d.rows, SR * 8), "rows") || !ok(hipMalloc((void**) &d.ref, (size_t) SR * NMAX * 8), "ref") ||
        !ok(hipMalloc((void**) &d.sx2, SR * 8), "sx2") || !ok(hipMalloc((void**) &d.sw2, NMAX * 8), "sw2"))
        return 1;
    StrataDenseI8Buf buf;
    // --bench: the FP16 product the int8 path replaces (Gemm::f16 on the FP16 prompt path: rocBLAS's table, then the widening)
    strata::prefill::Gemm gemm;
    if (bench) {
        std::string err;
        if (!gemm.init(st, NKMAX, err)) { std::printf("FAIL: gemm init: %s\n", err.c_str()); return 1; }
        gemm.set_f16_io(true);
    }
    hipEvent_t e0, e1;
    (void) hipEventCreate(&e0);
    (void) hipEventCreate(&e1);
    int failures = 0;
    uint64_t gen = 0;
    for (const Shape& s : shapes) {
        const int64_t N = s.N, K = s.K;
        for (const int64_t T : {TMAX, (int64_t) 1000}) {
            const uint32_t seed = (uint32_t) (N * 31 + K * 7 + T);
            hipLaunchKernelGGL(fill_x, dim3((unsigned) ((T * K + 255) / 256)), dim3(256), 0, st, d.x, T, K, seed);
            hipLaunchKernelGGL(fill_w, dim3((unsigned) ((N * K + 255) / 256)), dim3(256), 0, st, d.w, N * K, seed * 3u + 1u);
            // the products: FP16 out, then F32O; the weight is quantized in place, so each call gets a fresh copy
            auto run = [&](float* y, bool f32o, uint64_t share) -> bool {
                (void) hipMemcpyAsync(d.wq, d.w, (size_t) N * K * 2, hipMemcpyDeviceToDevice, st);
                return strata_dense_i8_f16o((const uint16_t*) d.x, (uint16_t*) d.wq, y, T, N, K, N, buf, st, f32o, nullptr, share);
            };
            if (!run(d.y16, false, 0) || !run(d.y32, true, 0)) {
                std::printf("FAIL: %s T=%lld: the int8 path declined the product\n", s.what, (long long) T);
                ++failures;
                continue;
            }
            if (!ok(hipGetLastError(), "products launch")) return 1;
            if (!ok(hipStreamSynchronize(st), "products")) return 1;
            // the slice the last call quantized: R as dense_i8.cu chooses it
            int64_t R = std::max<int64_t>(128, ((16ll << 20) / K) / 128 * 128);
            if (R > T) R = T;
            const int64_t first = ((T - 1) / R) * R;
            std::vector<int64_t> rows(SR);
            for (int64_t i = 0; i < SR; ++i) rows[(size_t) i] = first + (i * (T - first - 1)) / (SR - 1);
            (void) hipMemcpy(d.rows, rows.data(), SR * 8, hipMemcpyHostToDevice);
            hipLaunchKernelGGL(reference, dim3((unsigned) SR), dim3(256), 0, st, d.x, d.w, d.rows, N, K, d.ref, d.sx2);
            hipLaunchKernelGGL(row_sumsq, dim3((unsigned) ((N + 255) / 256)), dim3(256), 0, st, d.w, N, K, d.sw2);
            if (!ok(hipGetLastError(), "reference launch")) return 1;
            if (!ok(hipStreamSynchronize(st), "reference")) return 1;
            std::vector<double> ref((size_t) (SR * N)), sx2(SR), sw2((size_t) N);
            std::vector<float> sx((size_t) (T - first)), sw((size_t) N);
            std::vector<uint16_t> y16((size_t) (2 * N));
            std::vector<float> y32((size_t) N);
            (void) hipMemcpy(ref.data(), d.ref, ref.size() * 8, hipMemcpyDeviceToHost);
            (void) hipMemcpy(sx2.data(), d.sx2, SR * 8, hipMemcpyDeviceToHost);
            (void) hipMemcpy(sw2.data(), d.sw2, (size_t) N * 8, hipMemcpyDeviceToHost);
            (void) hipMemcpy(sx.data(), buf.sx, sx.size() * 4, hipMemcpyDeviceToHost);
            (void) hipMemcpy(sw.data(), buf.sw, (size_t) N * 4, hipMemcpyDeviceToHost);
            double se = 0, sr = 0, sv = 0, max_z = 0, max_abs = 0;
            int64_t nonfinite = 0, f32o_diff = 0;
            for (int64_t i = 0; i < SR; ++i) {
                const int64_t t = rows[(size_t) i];
                (void) hipMemcpy(y16.data(), (const char*) d.y16 + (size_t) t * N * 4, (size_t) N * 2, hipMemcpyDeviceToHost);
                (void) hipMemcpy(y32.data(), (const char*) d.y32 + (size_t) t * N * 4, (size_t) N * 4, hipMemcpyDeviceToHost);
                const double sxt = sx[(size_t) (t - first)];
                for (int64_t n = 0; n < N; ++n) {
                    const float y = half_to_float(y16[(size_t) n]);
                    if (std::memcmp(&y, &y32[(size_t) n], 4) != 0) ++f32o_diff;
                    if (!std::isfinite(y)) { ++nonfinite; continue; }
                    const double r = ref[(size_t) (i * N + n)], swn = sw[(size_t) n];
                    const double var = swn * swn / 12.0 * sx2[(size_t) i] + sxt * sxt / 12.0 * sw2[(size_t) n] +
                                       (double) K * sxt * sxt * swn * swn / 144.0 + r * r * std::ldexp(1.0, -22) / 3.0;
                    const double e = (double) y - r;
                    se += e * e;
                    sr += r * r;
                    sv += var;
                    max_abs = std::max(max_abs, std::fabs(e));
                    if (var > 0) max_z = std::max(max_z, std::fabs(e) / std::sqrt(var));
                }
            }
            const double rel = sr > 0 ? std::sqrt(se / sr) : 1e9, pred = sr > 0 ? std::sqrt(sv / sr) : 0.0;
            const bool pass = sr > 0 && sv > 0 && nonfinite == 0 && f32o_diff == 0 && rel <= 1.5 * pred && max_z <= 8.0;
            std::printf("%-22s N=%5lld K=%5lld T=%5lld: rel_rms %.3e (predicted %.3e) max_abs %.3e max |err|/sigma %.2f "
                        "nonfinite %lld f32o_diff %lld %s\n", s.what, (long long) N, (long long) K, (long long) T, rel, pred,
                        max_abs, max_z, (long long) nonfinite, (long long) f32o_diff, pass ? "ok" : "FAIL");
            if (!pass) ++failures;

            // STRATA_DENSE_I8_XREUSE: product A quantizes X under a share generation, product B (another weight) reads it
            if (T * K <= (24ll << 20)) {
                const int64_t reuses0 = buf.x_reuses;
                const uint64_t g = ++gen;
                if (!run(d.yr, true, g) || !run(d.yr, true, g)) { std::printf("FAIL: %s: shared products declined\n", s.what); ++failures; continue; }
                (void) hipStreamSynchronize(st);
                std::vector<float> a((size_t) (T * N)), b((size_t) (T * N));
                (void) hipMemcpy(a.data(), d.yr, a.size() * 4, hipMemcpyDeviceToHost);
                // the fresh product of the same X (own quantization, slices as without sharing)
                if (!run(d.y32, true, 0)) { ++failures; continue; }
                (void) hipStreamSynchronize(st);
                (void) hipMemcpy(b.data(), d.y32, b.size() * 4, hipMemcpyDeviceToHost);
                const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
                const bool counted = buf.x_reuses == reuses0 + 1;
                // X changes: a new generation must quantize again (the shared bytes would give the old product)
                hipLaunchKernelGGL(scale_x, dim3((unsigned) ((T * K + 255) / 256)), dim3(256), 0, st, d.x, T * K, 0.5f);
                const uint64_t g2 = ++gen;
                if (!run(d.yr, true, g2) || !run(d.y32, true, 0)) { ++failures; continue; }
                (void) hipStreamSynchronize(st);
                (void) hipMemcpy(a.data(), d.yr, a.size() * 4, hipMemcpyDeviceToHost);
                (void) hipMemcpy(b.data(), d.y32, b.size() * 4, hipMemcpyDeviceToHost);
                const bool fresh = std::memcmp(a.data(), b.data(), a.size() * 4) == 0 && buf.x_reuses == reuses0 + 1;
                std::printf("%-22s N=%5lld K=%5lld T=%5lld: shared X bitwise %s, reuse counted %s, new generation requantized %s\n",
                            s.what, (long long) N, (long long) K, (long long) T, same ? "yes" : "NO", counted ? "yes" : "NO",
                            fresh ? "yes" : "NO");
                if (!same || !counted || !fresh) ++failures;
                if (bench && T == TMAX) {
                    float ms_own = 0, ms_shared = 0;
                    const uint64_t g3 = ++gen;
                    for (int rep = 0; rep < 2; ++rep) {
                        (void) hipEventRecord(e0, st);
                        for (int i = 0; i < 10; ++i) (void) run(d.y32, true, 0);
                        (void) hipEventRecord(e1, st);
                        (void) hipEventSynchronize(e1);
                        (void) hipEventElapsedTime(&ms_own, e0, e1);
                        (void) run(d.yr, true, g3);   // quantizes X under g3 (a product without a share forgets it)
                        (void) hipEventRecord(e0, st);
                        for (int i = 0; i < 10; ++i) (void) run(d.yr, true, g3);
                        (void) hipEventRecord(e1, st);
                        (void) hipEventSynchronize(e1);
                        (void) hipEventElapsedTime(&ms_shared, e0, e1);
                    }
                    float ms_f16 = 0;
                    for (int rep = 0; rep < 2; ++rep) {   // the same weight copy, then the FP16 product
                        (void) hipEventRecord(e0, st);
                        for (int i = 0; i < 10; ++i) {
                            (void) hipMemcpyAsync(d.wq, d.w, (size_t) N * K * 2, hipMemcpyDeviceToDevice, st);
                            gemm.f16((const uint16_t*) d.x, (const uint16_t*) d.wq, d.y32, T, N, K, N);
                        }
                        (void) hipEventRecord(e1, st);
                        (void) hipEventSynchronize(e1);
                        (void) hipEventElapsedTime(&ms_f16, e0, e1);
                    }
                    // all three include the weight copy; the int8 ones the weight quantization; own - shared is the X quantization
                    std::printf("%-22s bench T=%lld: FP16 %.3f ms, int8 %.3f ms quantizing X (%.2fx), %.3f ms reading the shared X "
                                "(%.2fx; %.3f ms saved)\n", s.what, (long long) T, ms_f16 / 10, ms_own / 10, ms_f16 / ms_own,
                                ms_shared / 10, ms_f16 / ms_shared, (ms_own - ms_shared) / 10);
                }
            }
        }
    }

    // STRATA_DENSE_I8_UPMIX: the hc up projection of q4_lite and of Flash-Next with gr_mix_r as its epilogue
    struct UpmixCase { const char* what; int64_t ne, K; };
    const UpmixCase ups[] = {{"upmix q4_lite", 2048, 256}, {"upmix Flash-Next", 2560, 320}};
    int64_t NE_MAX = 0;
    for (const UpmixCase& u : ups) NE_MAX = std::max(NE_MAX, u.ne);
    float *uR = nullptr, *urs = nullptr, *uw = nullptr, *um = nullptr;
    uint16_t *u16 = nullptr, *uh = nullptr, *e16 = nullptr, *eh = nullptr;
    unsigned long long* ucnt = nullptr;
    const size_t mix_n = (size_t) TMAX * NE_MAX;
    if (!ok(hipMalloc((void**) &uR, mix_n * 4 * 4), "upmix R") || !ok(hipMalloc((void**) &urs, (size_t) TMAX * 4 * 4), "upmix rs") ||
        !ok(hipMalloc((void**) &uw, (size_t) NE_MAX * 4 * 4), "upmix w") || !ok(hipMalloc((void**) &um, mix_n * 4), "upmix mixed") ||
        !ok(hipMalloc((void**) &u16, mix_n * 2), "upmix mixed16") || !ok(hipMalloc((void**) &uh, mix_n * 2), "upmix mixed_h") ||
        !ok(hipMalloc((void**) &e16, mix_n * 2), "upmix e16") || !ok(hipMalloc((void**) &eh, mix_n * 2), "upmix eh") ||
        !ok(hipMalloc((void**) &ucnt, 3 * 8), "upmix counts"))
        return 1;
    for (const UpmixCase& u : ups) {
        const int64_t ne = u.ne, N = 4 * ne, K = u.K;
        for (const int64_t T : {TMAX, (int64_t) 1000}) {
            const uint32_t seed = (uint32_t) (ne * 13 + K * 5 + T);
            const int64_t n = T * ne;
            const unsigned gn = (unsigned) ((n + 255) / 256);
            hipLaunchKernelGGL(fill_x, dim3((unsigned) ((T * K + 255) / 256)), dim3(256), 0, st, d.x, T, K, seed);
            hipLaunchKernelGGL(fill_w, dim3((unsigned) ((N * K + 255) / 256)), dim3(256), 0, st, d.w, N * K, seed * 3u + 1u);
            hipLaunchKernelGGL(fill_f32, dim3((unsigned) ((T * 4 * ne + 255) / 256)), dim3(256), 0, st, uR, T * 4 * ne, seed + 11u, 2.0f, 0.0f);
            hipLaunchKernelGGL(fill_f32, dim3((unsigned) ((T * 4 + 255) / 256)), dim3(256), 0, st, urs, T * 4, seed + 12u, 0.5f, 1.0f);
            hipLaunchKernelGGL(fill_f32, dim3((unsigned) ((4 * ne + 255) / 256)), dim3(256), 0, st, uw, 4 * ne, seed + 13u, 0.5f, 1.0f);
            // every output starts as NaN, so one the epilogue leaves unwritten is counted
            (void) hipMemsetAsync(um, 0xff, (size_t) n * 4, st);
            (void) hipMemsetAsync(u16, 0xff, (size_t) n * 2, st);
            (void) hipMemsetAsync(uh, 0xff, (size_t) n * 2, st);
            (void) hipMemcpyAsync(d.wq, d.w, (size_t) N * K * 2, hipMemcpyDeviceToDevice, st);
            const bool f16o = strata_dense_i8_f16o((const uint16_t*) d.x, (uint16_t*) d.wq, d.y16, T, N, K, N, buf, st);
            StrataUpmixArgs ua{uR, urs, uw, um, u16, uh, ne};
            (void) hipMemcpyAsync(d.wq, d.w, (size_t) N * K * 2, hipMemcpyDeviceToDevice, st);
            const bool upm = f16o && strata_dense_i8_f16o((const uint16_t*) d.x, (uint16_t*) d.wq, d.y32, T, N, K, N, buf, st,
                                                          false, &ua, 0);
            if (!upm) {
                std::printf("FAIL: %s T=%lld: the int8 path declined the product\n", u.what, (long long) T);
                ++failures;
                continue;
            }
            (void) hipMemsetAsync(ucnt, 0, 3 * 8, st);
            hipLaunchKernelGGL(mix_images, dim3(gn), dim3(256), 0, st, um, n, e16, eh);
            hipLaunchKernelGGL(count_diff, dim3(gn), dim3(256), 0, st, u16, e16, n, ucnt);
            hipLaunchKernelGGL(count_diff, dim3(gn), dim3(256), 0, st, uh, eh, n, ucnt + 1);
            hipLaunchKernelGGL(count_nonfinite, dim3(gn), dim3(256), 0, st, um, n, ucnt + 2);
            if (!ok(hipGetLastError(), "upmix launch")) return 1;
            if (!ok(hipStreamSynchronize(st), "upmix")) return 1;
            unsigned long long cnt[3] = {0, 0, 0};
            std::vector<float> wn((size_t) (4 * ne)), rrow((size_t) (4 * ne)), mrow((size_t) ne);
            std::vector<uint16_t> yrow((size_t) N);
            float rs[4];
            (void) hipMemcpy(cnt, ucnt, sizeof cnt, hipMemcpyDeviceToHost);
            (void) hipMemcpy(wn.data(), uw, wn.size() * 4, hipMemcpyDeviceToHost);
            double max_z = 0;
            int64_t fin_samples = 0;
            for (int64_t i = 0; i < SR; ++i) {
                const int64_t t = (i * (T - 1)) / (SR - 1);
                (void) hipMemcpy(yrow.data(), (const char*) d.y16 + (size_t) t * N * 4, (size_t) N * 2, hipMemcpyDeviceToHost);
                (void) hipMemcpy(rrow.data(), uR + (size_t) t * 4 * ne, rrow.size() * 4, hipMemcpyDeviceToHost);
                (void) hipMemcpy(rs, urs + (size_t) t * 4, sizeof rs, hipMemcpyDeviceToHost);
                (void) hipMemcpy(mrow.data(), um + (size_t) t * ne, mrow.size() * 4, hipMemcpyDeviceToHost);
                for (int64_t dd = 0; dd < ne; ++dd) {
                    double ref = 0, ax = 0;
                    for (int c = 0; c < 4; ++c) {
                        const float x = rrow[(size_t) (c * ne + dd)] * rs[c] * wn[(size_t) (c * ne + dd)];   // gr_mix_r_kernel's order
                        const double g = half_to_float(yrow[(size_t) (c * ne + dd)]);
                        ref += (double) x / (1.0 + std::exp(-g));
                        ax += std::fabs((double) x);
                    }
                    ref /= 4.0;
                    const double tol = 1e-5 * ax / 4.0 + 1e-30;
                    if (std::isfinite(mrow[(size_t) dd])) {
                        ++fin_samples;
                        max_z = std::max(max_z, std::fabs((double) mrow[(size_t) dd] - ref) / tol);
                    }
                }
            }
            const bool pass = cnt[0] == 0 && cnt[1] == 0 && cnt[2] == 0 && fin_samples == SR * ne && max_z <= 1.0;
            std::printf("%-22s n_embd=%5lld K=%5lld T=%5lld: mixed max |err|/tol %.3f, nonfinite %llu, mixed16 diff %llu, "
                        "mixed_h diff %llu %s\n", u.what, (long long) ne, (long long) K, (long long) T, max_z, cnt[2], cnt[0],
                        cnt[1], pass ? "ok" : "FAIL");
            if (!pass) ++failures;
        }
    }
    for (void* q : {(void*) uR, (void*) urs, (void*) uw, (void*) um, (void*) u16, (void*) uh, (void*) e16, (void*) eh, (void*) ucnt})
        (void) hipFree(q);
    strata_dense_i8_free(buf);
    std::printf(failures ? "dense_i8_parity: %d FAILED\n" : "dense_i8_parity: all ok\n", failures);
    return failures ? 1 : 0;
}
