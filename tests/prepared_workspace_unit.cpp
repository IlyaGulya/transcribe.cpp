// Split the next graph while the previous result is still live. Alternating
// shapes force both allocation reuse and growth; only one slot owns buffers.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cstdio>
#include <vector>

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        return 1;
    }

    struct Slot {
        ggml_backend_sched_t sched;
        ggml_context *       ctx    = nullptr;
        ggml_cgraph *        graph  = nullptr;
        ggml_tensor *        x      = nullptr;
        ggml_tensor *        result = nullptr;
    };

    Slot      slots[] = { { ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false) },
                          { ggml_backend_sched_new(&cpu, nullptr, 1, 128, false, false) } };
    const int sizes[] = { 16, 8192, 7, 7, 1025 };
    auto      plan    = [&](int i) {
        auto & s = slots[i % 2];
        ggml_backend_sched_reset(s.sched);
        ggml_free(s.ctx);
        s.ctx   = ggml_init({ 1 << 18, nullptr, true });
        s.graph = ggml_new_graph_custom(s.ctx, 128, false);
        s.x     = ggml_new_tensor_1d(s.ctx, GGML_TYPE_F32, sizes[i]);
        ggml_set_input(s.x);
        s.result = ggml_scale(s.ctx, s.x, 2.0f);
        if (i % 2) {
            s.result = ggml_scale(s.ctx, s.result, 4.0f);
        }
        ggml_set_output(s.result);
        ggml_build_forward_expand(s.graph, s.result);
        ggml_backend_sched_split_graph(s.sched, s.graph);
    };
    plan(0);
    for (int i = 0; i < 5; i++) {
        auto & s     = slots[i % 2];
        auto & other = slots[1 - i % 2];
        if (!ggml_backend_sched_alloc_prepared_graph(s.sched, i ? other.sched : nullptr)) {
            return 1;
        }
        if (ggml_backend_sched_get_buffer_size(other.sched, cpu) != 0) {
            return 1;
        }
        std::vector<float> x(sizes[i]), out(sizes[i]);
        for (int j = 0; j < sizes[i]; j++) {
            x[j] = float(j + i);
        }
        ggml_backend_tensor_set(s.x, x.data(), 0, x.size() * sizeof(float));
        if (ggml_backend_sched_graph_compute_async(s.sched, s.graph) != GGML_STATUS_SUCCESS) {
            return 1;
        }
        if (i < 4) {
            plan(i + 1);
        }
        ggml_backend_sched_synchronize(s.sched);
        ggml_backend_tensor_get(s.result, out.data(), 0, out.size() * sizeof(float));
        for (int j = 0; j < sizes[i]; j++) {
            if (out[j] != x[j] * (i % 2 ? 8 : 2)) {
                std::fprintf(stderr, "wrong result at step %d, element %d\n", i, j);
                return 1;
            }
        }
    }
    for (auto & s : slots) {
        ggml_backend_sched_free(s.sched);
        ggml_free(s.ctx);
    }
    ggml_backend_free(cpu);
    return 0;
}
