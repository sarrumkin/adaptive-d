#pragma once

// Private to qrouter.cpp. All five heads share the frozen Qwen embedding
// and DFlash2 selector tables. Only the LM projection changes width.
// Qwen3-1.7B full-vocabulary DFlash2, one text sequence, four masks, greedy.
struct FlashHead {
    static constexpr int T = 16, R = 256;
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph = nullptr;
    ggml_cgraph * projection = nullptr;
    ggml_cgraph * shortlist = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * first = nullptr;
    ggml_tensor * logits = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * scores = nullptr;

    void init(ggml_backend_t gpu, const llama_model * target, const llama_model * draft,
              int rows, const int32_t * order, bool profile) {
        const auto & h = draft->hparams;
        require(h.dflash_selector_top_k == T && h.dflash_selector_rank == R &&
                h.dflash_block_size == 8 && h.f_logit_scale == 0.f && h.f_final_logit_softcapping == 0.f &&
                !draft->output && !draft->d2t, "Unsupported DFlash2 checkpoint");
        auto output = target->output;
        auto prev = draft->dflash_selector_prev;
        auto next = draft->dflash_selector_next;
        auto hidden = draft->dflash_selector_hidden;
        require(output && output->ne[0] == D && output->ne[1] == V && output->type == GGML_TYPE_Q8_0 &&
                prev && next && hidden && prev->ne[0] == R && prev->ne[1] == V &&
                next->ne[0] == R && next->ne[1] == V && hidden->ne[0] == D && hidden->ne[1] == R,
                "Invalid DFlash2 output or selector dimensions");

        context.reset(ggml_init({2u << 20, nullptr, true}));
        auto ctx = context.get();
        graph = ggml_new_graph_custom(ctx, 128, false);
        ggml_tensor * map = nullptr;
        if (rows < V) {
            output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D, rows);
            map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, rows);
        }
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, K);
        first = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        ggml_set_input(x);
        ggml_set_input(first);

        logits = ggml_mul_mat(ctx, output, x);
        auto local = ggml_top_k(ctx, logits, T);
        auto columns = ggml_reshape_3d(ctx, logits, 1, rows, K);
        auto unary = ggml_reshape_3d(ctx, ggml_get_rows(ctx, columns, local), T, 1, K);
        auto flat = ggml_reshape_1d(ctx, local, T * K);
        // Keep local indices for unary scores. Every selector lookup and every
        // emitted proposal refers to a global token, including an out-of-list anchor.
        ids = map ? ggml_reshape_1d(ctx, ggml_get_rows(ctx, map, flat), T * K) : flat;
        auto predecessors = ggml_concat(ctx, first, ggml_view_1d(ctx, ids, T * (K - 1), 0), 0);
        auto a = ggml_reshape_3d(ctx, ggml_get_rows(ctx, prev, predecessors), R, T, K);
        auto b = ggml_reshape_3d(ctx, ggml_get_rows(ctx, next, ids), R, T, K);
        auto gate = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, hidden, x), R, 1, K);
        auto pairs = ggml_mul_mat(ctx, b, ggml_mul(ctx, a, ggml_repeat(ctx, gate, a)));
        scores = ggml_add(ctx, pairs, ggml_repeat(ctx, unary, pairs));
        ggml_set_output(ids);
        ggml_set_output(scores);
        ggml_build_forward_expand(graph, scores);
        if (profile) {
            // Extra synchronous runs on debug inputs only. These are cumulative
            // stage timings, not independent summands of the measured round.
            projection = ggml_new_graph_custom(ctx, 128, false);
            shortlist = ggml_new_graph_custom(ctx, 128, false);
            ggml_build_forward_expand(projection, logits);
            ggml_build_forward_expand(shortlist, local);
        }
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, gpu));
        GGML_ASSERT(buffer);
        if (map) {
            ggml_backend_tensor_set(map, order, 0, sizeof(int32_t) * rows);
            gather(target->output, output, order);
        }
    }

    void evaluate(ggml_backend_t gpu, const float * states, int anchor, int32_t * out,
                  FILE * audit, FILE * raw, FILE * profile) {
        int32_t anchors[T], candidates[K][T];
        float lattice[K][T][T];
        std::fill_n(anchors, T, anchor);
        ggml_backend_tensor_set(x, states, 0, sizeof(float) * D * K);
        ggml_backend_tensor_set(first, anchors, 0, sizeof(anchors));
        if (profile) {
            int64_t times[3];
            int i = 0;
            for (auto g : {projection, shortlist, graph}) {
                const auto started = ggml_time_us();
                GGML_ASSERT(ggml_backend_graph_compute(gpu, g) == GGML_STATUS_SUCCESS);
                times[i++] = ggml_time_us() - started;
            }
            GGML_ASSERT(std::fwrite(times, sizeof(times), 1, profile) == 1);
        } else {
            GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_tensor_get(ids, candidates, 0, sizeof(candidates));
        ggml_backend_tensor_get(scores, lattice, 0, sizeof(lattice));
        int pred = 0;
        for (int j = 0; j < K; ++j) {
            auto row = lattice[j][pred];
            pred = int(std::max_element(row, row + T) - row);
            out[j] = candidates[j][pred];
            GGML_ASSERT(out[j] >= 0 && out[j] < V && std::isfinite(row[pred]));
        }
        if (audit) {
            GGML_ASSERT(std::fwrite(candidates, sizeof(candidates), 1, audit) == 1);
            GGML_ASSERT(std::fwrite(lattice, sizeof(lattice), 1, audit) == 1);
        }
        if (raw) {
            floats data(ggml_nelements(logits));
            ggml_backend_tensor_get(logits, data.data(), 0, data.size() * sizeof(float));
            GGML_ASSERT(std::fwrite(data.data(), sizeof(float), data.size(), raw) == data.size());
        }
    }
};
