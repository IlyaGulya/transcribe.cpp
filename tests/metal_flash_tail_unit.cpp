// The packed and head-major views contain the same Q/K/V values. The latter
// requires the generic Metal pad. Compare every lane, including the last head
// of the last partial tile, with and without a key mask.
#include "ggml-alloc.h"
#include "ggml-metal.h"
#include "ggml.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {
bool compare(ggml_backend_t backend, int t, bool masked) {
    constexpr int d       = 32;
    constexpr int heads   = 12;
    auto *        ctx     = ggml_init({ 2 << 20, nullptr, true });
    auto *        q       = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, t, heads);
    auto *        k       = ggml_dup_tensor(ctx, q);
    auto *        v       = ggml_dup_tensor(ctx, q);
    auto *        kv      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 2 * heads, t);
    auto *        vv      = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, heads, t);
    auto *        ki      = ggml_view_3d(ctx, kv, d, t, heads, kv->nb[2], kv->nb[1], heads * kv->nb[1]);
    auto *        vi      = ggml_permute(ctx, vv, 0, 2, 1, 3);
    auto *        mask    = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, t, t) : nullptr;
    auto *        generic = ggml_flash_attn_ext(ctx, q, k, v, mask, 0.1767766953f, 0.f, 0.f);
    auto *        compact = ggml_flash_attn_ext(ctx, q, ki, vi, mask, 0.1767766953f, 0.f, 0.f);
    auto *        graph   = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, generic);
    ggml_build_forward_expand(graph, compact);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    std::vector<float> qh(d * t * heads), kh(qh.size()), vh(qh.size()), kvh(2 * qh.size(), -91.f), vvh(qh.size());
    for (int h = 0; h < heads; ++h) {
        for (int row = 0; row < t; ++row) {
            for (int c = 0; c < d; ++c) {
                int off = (h * t + row) * d + c;
                qh[off] = float((row * 23 + h * 43 + c * 13) % 211 - 105) / 64;
                kh[off] = kvh[(row * 2 * heads + heads + h) * d + c] =
                    float((row * 11 + h * 29 + c * 31) % 329 - 164) / 128;
                vh[off] = vvh[(row * heads + h) * d + c] = float((row * 71 + h * 53 + c * 47) % 499 - 249) / 64;
            }
        }
    }
    auto set = [](ggml_tensor * z, const std::vector<float> & x) {
        ggml_backend_tensor_set(z, x.data(), 0, x.size() * sizeof(float));
    };
    set(q, qh);
    set(k, kh);
    set(v, vh);
    set(kv, kvh);
    set(vv, vvh);
    if (mask) {
        std::vector<ggml_fp16_t> mh(t * t, ggml_fp32_to_fp16(0.f));
        for (int row = 0; row < t; row++) {
            mh[row * t + t - 1] = ggml_fp32_to_fp16(-65504.f);
        }
        ggml_backend_tensor_set(mask, mh.data(), 0, mh.size() * sizeof(ggml_fp16_t));
    }
    bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(generic, kh.data(), 0, ggml_nbytes(generic));
        ggml_backend_tensor_get(compact, vh.data(), 0, ggml_nbytes(compact));
        ok = !std::memcmp(kh.data(), vh.data(), ggml_nbytes(compact));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}
}  // namespace

int main() {
    auto backend = ggml_backend_metal_init();
    if (!backend) {
        return 77;
    }
    bool ok = true;
    for (int t : { 32, 63, 64, 65, 127, 128, 129 }) {
        for (bool mask : { false, true }) {
            if (!compare(backend, t, mask)) {
                std::fprintf(stderr, "flash tail mismatch: T=%d mask=%d\n", t, int(mask));
                ok = false;
            }
        }
    }
    ggml_backend_free(backend);
    return ok ? 0 : 1;
}
