#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "../ds4_ergo_hadamard.h"

namespace {

std::vector<float> build_dense_sylvester_128() {
    std::vector<float> H(128 * 128, 1.0f);
    for (int n = 1; n < 128; n <<= 1) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                const float v = H[i * 128 + j];
                H[i * 128 + (j + n)] = v;
                H[(i + n) * 128 + j] = v;
                H[(i + n) * 128 + (j + n)] = -v;
            }
        }
    }
    const float scale = 1.0f / std::sqrt(128.0f);
    for (float &v : H) {
        v *= scale;
    }
    return H;
}

void dense_matvec_128(const std::vector<float> &H, const float *in, float *out, int n_elems) {
    for (int off = 0; off < n_elems; off += 128) {
        for (int i = 0; i < 128; i++) {
            double acc = 0.0;
            for (int j = 0; j < 128; j++) {
                acc += static_cast<double>(H[i * 128 + j]) * static_cast<double>(in[off + j]);
            }
            out[off + i] = static_cast<float>(acc);
        }
    }
}

/* Exact CPU simulation of the CUDA 32-lane x 4-element warp-register kernel. */
void simulate_cuda_warp_fwht128(const float *in, float *out, int n_elems) {
    for (int off = 0; off < n_elems; off += 128) {
        float v0[32], v1[32], v2[32], v3[32];
        for (int lane = 0; lane < 32; lane++) {
            v0[lane] = in[off + lane + 0];
            v1[lane] = in[off + lane + 32];
            v2[lane] = in[off + lane + 64];
            v3[lane] = in[off + lane + 96];
        }
        /* Stages 1..5: __shfl_xor_sync across 32 lanes */
        for (int mask = 1; mask < 32; mask <<= 1) {
            float n0[32], n1[32], n2[32], n3[32];
            for (int lane = 0; lane < 32; lane++) {
                const int partner = lane ^ mask;
                const float p0 = v0[partner];
                const float p1 = v1[partner];
                const float p2 = v2[partner];
                const float p3 = v3[partner];
                const bool hi = (lane & mask) != 0;
                n0[lane] = hi ? (p0 - v0[lane]) : (v0[lane] + p0);
                n1[lane] = hi ? (p1 - v1[lane]) : (v1[lane] + p1);
                n2[lane] = hi ? (p2 - v2[lane]) : (v2[lane] + p2);
                n3[lane] = hi ? (p3 - v3[lane]) : (v3[lane] + p3);
            }
            for (int lane = 0; lane < 32; lane++) {
                v0[lane] = n0[lane];
                v1[lane] = n1[lane];
                v2[lane] = n2[lane];
                v3[lane] = n3[lane];
            }
        }
        /* Stage 6: stride 32 -> (v0,v1) and (v2,v3) */
        for (int lane = 0; lane < 32; lane++) {
            const float a0 = v0[lane], b0 = v1[lane];
            v0[lane] = a0 + b0;
            v1[lane] = a0 - b0;
            const float a2 = v2[lane], b2 = v3[lane];
            v2[lane] = a2 + b2;
            v3[lane] = a2 - b2;
        }
        /* Stage 7: stride 64 -> (v0,v2) and (v1,v3) */
        for (int lane = 0; lane < 32; lane++) {
            const float a0 = v0[lane], b0 = v2[lane];
            v0[lane] = a0 + b0;
            v2[lane] = a0 - b0;
            const float a1 = v1[lane], b1 = v3[lane];
            v1[lane] = a1 + b1;
            v3[lane] = a1 - b1;
        }
        const float scale = ERGO_FWHT128_INV_SQRT128;
        for (int lane = 0; lane < 32; lane++) {
            out[off + lane + 0] = v0[lane] * scale;
            out[off + lane + 32] = v1[lane] * scale;
            out[off + lane + 64] = v2[lane] * scale;
            out[off + lane + 96] = v3[lane] * scale;
        }
    }
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    assert(a.size() == b.size());
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

double dot_f64(const std::vector<float> &a, const std::vector<float> &b) {
    assert(a.size() == b.size());
    double s = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

}  // namespace

int main() {
    const std::vector<float> H = build_dense_sylvester_128();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    /* 1. Test CPU FWHT128 & 32-lane x 4-elem warp simulation vs dense H_128 / sqrt(128) */
    for (int dim : {128, 1024, 4096}) {
        std::vector<float> x(dim), y_ref(dim), y_cpu(dim), y_inplace(dim), y_warp(dim);
        for (int i = 0; i < dim; i++) x[i] = dist(rng);

        dense_matvec_128(H, x.data(), y_ref.data(), dim);
        assert(ergo_fwht128_f32_cpu(x.data(), y_cpu.data(), dim) == 0);
        y_inplace = x;
        assert(ergo_fwht128_f32_cpu(y_inplace.data(), y_inplace.data(), dim) == 0);
        simulate_cuda_warp_fwht128(x.data(), y_warp.data(), dim);

        const float err_cpu = max_abs_diff(y_ref, y_cpu);
        const float err_inp = max_abs_diff(y_ref, y_inplace);
        const float err_warp = max_abs_diff(y_ref, y_warp);
        const float err_cpu_warp = max_abs_diff(y_cpu, y_warp);

        std::printf("dim=%d: err_cpu=%.3e err_inplace=%.3e err_warp=%.3e err_cpu_vs_warp=%.3e\n",
                    dim, err_cpu, err_inp, err_warp, err_cpu_warp);
        assert(err_cpu < 1e-6f);
        assert(err_inp < 1e-6f);
        assert(err_warp < 1e-6f);
        assert(err_cpu_warp == 0.0f);
    }

    /* 2. Test involution FWHT_128(FWHT_128(x)) == x and dot-product invariance on 1024 and 4096 */
    for (int dim : {1024, 4096}) {
        std::vector<float> x(dim), w(dim), fx(dim), fw(dim), ffx(dim);
        for (int i = 0; i < dim; i++) {
            x[i] = dist(rng);
            w[i] = dist(rng);
        }
        assert(ergo_fwht128_f32_cpu(x.data(), fx.data(), dim) == 0);
        assert(ergo_fwht128_f32_cpu(w.data(), fw.data(), dim) == 0);
        assert(ergo_fwht128_f32_cpu(fx.data(), ffx.data(), dim) == 0);

        const float inv_err = max_abs_diff(x, ffx);
        const double dot_orig = dot_f64(x, w);
        const double dot_rot = dot_f64(fx, fw);
        const double dot_err = std::fabs(dot_orig - dot_rot);
        const double dot_rel_err = dot_err / std::max(1.0, std::fabs(dot_orig));

        std::printf("dim=%d: involution_err=%.3e dot_err=%.3e dot_rel_err=%.3e\n",
                    dim, inv_err, dot_err, dot_rel_err);
        assert(inv_err < 1e-6f);
        assert(dot_err < 1e-5);
        assert(dot_rel_err < 1e-6);
    }

    /* 3. Test BF16 variants */
    {
        const int dim = 4096;
        std::vector<float> x(dim), y_f32(dim), y_bf16_to_f32(dim);
        std::vector<uint16_t> x_bf16(dim), y_bf16(dim), y_f32_to_bf16(dim);
        for (int i = 0; i < dim; i++) {
            x[i] = dist(rng);
            x_bf16[i] = ergo_f32_to_bf16_cpu(x[i]);
            x[i] = ergo_bf16_to_f32_cpu(x_bf16[i]);
        }
        assert(ergo_fwht128_f32_cpu(x.data(), y_f32.data(), dim) == 0);
        assert(ergo_fwht128_bf16_to_f32_cpu(x_bf16.data(), y_bf16_to_f32.data(), dim) == 0);
        assert(ergo_fwht128_f32_to_bf16_cpu(x.data(), y_f32_to_bf16.data(), dim) == 0);
        assert(ergo_fwht128_bf16_cpu(x_bf16.data(), y_bf16.data(), dim) == 0);

        assert(max_abs_diff(y_f32, y_bf16_to_f32) == 0.0f);
        for (int i = 0; i < dim; i++) {
            assert(y_bf16[i] == y_f32_to_bf16[i]);
        }
        std::printf("bf16 parity: PASS\n");
    }

    /* 4. Test invalid inputs */
    {
        float buf[128] = {0};
        assert(ergo_fwht128_f32_cpu(buf, buf, 100) == -1);
        assert(ergo_fwht128_f32_cpu(nullptr, buf, 128) == -1);
        assert(ergo_fwht128_f32_cpu(buf, nullptr, 128) == -1);
        assert(ergo_fwht128_f32_cpu(buf, buf, 0) == 0);
    }

    std::printf("ALL ERGO HADAMARD TESTS PASSED\n");
    return 0;
}
