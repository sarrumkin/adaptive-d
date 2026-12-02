// CPU-only graph smoke for the exact shortlist d2t gather and final scatter.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>

int main() {
    ggml_init_params params = { 1 << 20, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    assert(ctx);
    ggml_tensor * d2t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
    ggml_tensor * local = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 3);
    const int32_t ids[] = {6, 1, 7, 3};
    const int32_t picks[] = {1, 3, 2};
    for (int i = 0; i < 4; ++i) ((int32_t *) d2t->data)[i] = ids[i];
    for (int i = 0; i < 3; ++i) ((int32_t *) local->data)[i] = picks[i];

    // This reshape is essential: flat [4] get_rows would select four-wide rows.
    ggml_tensor * lut = ggml_reshape_2d(ctx, d2t, 1, 4);
    ggml_tensor * global = ggml_reshape_1d(ctx, ggml_get_rows(ctx, lut, local), 3);
    assert(global->type == GGML_TYPE_I32 && global->ne[0] == 3);

    ggml_tensor * reduced = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, 2);
    const float scores[] = {0.1f, 0.5f, 0.4f, 0.3f, 0.8f, 0.2f, 0.7f, 0.6f};
    for (int i = 0; i < 8; ++i) ((float *) reduced->data)[i] = scores[i];
    ggml_tensor * greedy_local = ggml_argmax(ctx, ggml_reshape_2d(ctx, reduced, 4, 2));
    ggml_tensor * greedy_global = ggml_reshape_1d(ctx,
            ggml_get_rows(ctx, lut, greedy_local), 2);
    ggml_tensor * full = ggml_fill(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 8, 2), -INFINITY);
    ggml_tensor * scattered = ggml_set_rows(ctx, full, reduced,
            ggml_reshape_3d(ctx, d2t, 4, 1, 1));
    assert(scattered->ne[0] == 1 && scattered->ne[1] == 8 && scattered->ne[2] == 2);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, global);
    ggml_build_forward_expand(graph, greedy_global);
    ggml_build_forward_expand(graph, scattered);
    assert(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS);

    const int32_t expected[] = {1, 3, 7};
    for (int i = 0; i < 3; ++i) assert(((int32_t *) global->data)[i] == expected[i]);
    assert(((int32_t *) greedy_global->data)[0] == 1);
    assert(((int32_t *) greedy_global->data)[1] == 6);
    for (int column = 0; column < 2; ++column) {
        for (int row = 0; row < 8; ++row) {
            float got = ((float *) scattered->data)[column * 8 + row];
            int local_row = -1;
            for (int i = 0; i < 4; ++i) if (ids[i] == row) local_row = i;
            if (local_row < 0) assert(std::isinf(got) && got < 0);
            else assert(std::fabs(got - scores[column * 4 + local_row]) < 1e-6f);
        }
    }
    std::puts("ggml CPU shortlist d2t gather and full-vocab scatter passed");
    ggml_free(ctx);
    return 0;
}
