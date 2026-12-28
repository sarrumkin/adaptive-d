// Qwen3-1.7B Q8 and DSpark K4, single-stream Metal backend.
#include "qrouter.h"
#include "qrouter-policy.h"
#include "llama-model.h"
#include "llama-context.h"
#include "ggml-cpp.h"

#include <cstdio>
#include <cstdlib>
#include <memory>

using namespace qwen;

namespace {
// Gather pre-quantized rows once. The full head shares its matrices with
// the two models, and the compact heads reuse the full Markov input table.
void gather(ggml_tensor * src, ggml_tensor * dest, const int32_t * order) {
    const size_t stride = src->nb[1];
    GGML_ASSERT(stride == dest->nb[1] && ggml_is_contiguous(src));
    std::vector<char> packed(stride * dest->ne[1]);
    for (int i = 0; i < dest->ne[1]; ++i) {
        ggml_backend_tensor_get(src, packed.data() + i * stride, order[i] * stride, stride);
    }
    ggml_backend_tensor_set(dest, packed.data(), 0, packed.size());
}

struct Head {
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph * graph = nullptr;
    ggml_tensor * x = nullptr;
    ggml_tensor * first = nullptr;
    ggml_tensor * prediction[K] = {};

    void init(ggml_backend_t gpu, const llama_model * target, const llama_model * draft,
              int rows, const int32_t * order) {
        context.reset(ggml_init({2u << 20, nullptr, true}));
        auto ctx = context.get();
        graph = ggml_new_graph_custom(ctx, 256, false);
        auto output = target->output;
        auto w1 = draft->dspark_markov_w1;
        auto w2 = draft->dspark_markov_w2;
        GGML_ASSERT(output && w1 && w2 && !draft->dspark_markov_w2_b && !draft->d2t);
        GGML_ASSERT(!draft->output && output->ne[0] == D && output->ne[1] == V);
        GGML_ASSERT(w2->ne[0] == 256 && w1->ne[0] == 256 && w2->ne[1] == V && w1->ne[1] == V);
        GGML_ASSERT(w2->type == GGML_TYPE_Q8_0 && output->type == GGML_TYPE_Q8_0);
        const bool compact = rows < V;
        auto map = compact ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows) : nullptr;
        if (compact) {
            output = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D, rows);
            w2 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, rows);
        }
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, K);
        first = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(x);
        ggml_set_input(first);
        auto base = ggml_mul_mat(ctx, output, x);
        auto prev = first;
        for (int i = 0; i < K; ++i) {
            auto markov = ggml_mul_mat(ctx, w2, ggml_get_rows(ctx, w1, prev));
            auto column = ggml_view_2d(ctx, base, rows, 1, K * base->nb[1], i * base->nb[1]);
            prev = ggml_argmax(ctx, ggml_add(ctx, column, markov));
            if (compact) {
                // Both the next Markov step and the verifier expect a global Qwen ID.
                auto lookup = ggml_reshape_2d(ctx, map, 1, rows);
                prev = ggml_reshape_1d(ctx, ggml_get_rows(ctx, lookup, prev), 1);
            }
            prediction[i] = prev;
            ggml_set_output(prev);
        }
        ggml_build_forward_expand(graph, prev);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, gpu));
        GGML_ASSERT(buffer);
        if (compact) {
            ggml_backend_tensor_set(map, order, 0, sizeof(int32_t) * rows);
            gather(target->output, output, order);
            gather(draft->dspark_markov_w2, w2, order);
        }
    }

    void evaluate(ggml_backend_t gpu, const float * states, int anchor, int32_t * out) {
        ggml_backend_tensor_set(x, states, 0, sizeof(float) * D * K);
        ggml_backend_tensor_set(first, &anchor, 0, sizeof(anchor));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < K; ++i) {
            ggml_backend_tensor_get(prediction[i], out + i, 0, sizeof(int32_t));
            GGML_ASSERT(out[i] >= 0 && out[i] < V);
        }
    }
};

// One record per proposal block, including request 0 (warm-up).
struct Event {
    int32_t request, pos, anchor, chosen = 0;
    int32_t ids[H][K];
    float score[H] = {}, decision_us = 0;

    Event(int r, int p, int a) : request(r), pos(p), anchor(a) {
        for (auto & row : ids) {
            std::fill_n(row, K, -1);
        }
    }
};
static_assert(sizeof(Event) == 120, "Qwen event layout");
static_assert(N + D == 10363, "Qwen state layout");

FILE * open_output(const char * variable) {
    const char * path = std::getenv(variable);
    if (!path || !*path) {
        return nullptr;
    }
    auto file = std::fopen(path, "wb");
    GGML_ASSERT(file);
    return file;
}

// DSpark has consumed this target batch by the time its four states are
// available. Read only the deepest tapped layer at the last committed row.
void read_target(llama_context * target, int row, uint32_t layer, float * out) {
    GGML_ASSERT(row >= 0);
    if (const auto tensor = target->get_layer_inp_dev()) {
        // Device storage concatenates the extracted layers in ascending order.
        GGML_ASSERT(tensor->type == GGML_TYPE_F32 && tensor->ne[0] >= D && row < tensor->ne[1]);
        const size_t offset = row * tensor->nb[1] + (tensor->ne[0] - D) * sizeof(float);
        ggml_backend_tensor_get(tensor, out, offset, D * sizeof(float));
    } else {
        const auto inputs = llama_get_embeddings_layer_inp(target, layer);
        GGML_ASSERT(inputs);
        std::copy_n(inputs + size_t(row) * D, D, out);
    }
}
} // namespace

struct qrouter {
    ggml_backend_ptr gpu;
    Head heads[H];
    Lexicon lexicon;
    Policy policy;
    uint32_t layer = 0;
    int request = -1;
    int length = K;
    int fixed = 0;
    int first = 0, end = H;
    bool teacher = false, once = false, trace = false;
    int cached = -1;
    float cached_scores[H];
    FILE * events = nullptr;
    FILE * states = nullptr;

    bool need_features() const {
        return states || (fixed < 0 && cached < 0);
    }

    void record(const Event & e) const {
        if (events) {
            GGML_ASSERT(std::fwrite(&e, sizeof(e), 1, events) == 1);
        }
        if (trace) {
            std::fprintf(stderr, "adaptive pos=%d head=%s L=%d\n", e.pos, names[e.chosen], length);
        }
    }

    ~qrouter() {
        if (events) { GGML_ASSERT(std::fclose(events) == 0); }
        if (states) { GGML_ASSERT(std::fclose(states) == 0); }
    }
};

qrouter * qr_open(const llama_model * target, const llama_model * draft) {
    auto q = std::make_unique<qrouter>();
    q->events = open_output("QROUTER_EVENTS");
    const char * mode = std::getenv("QROUTER_MODE");
    if (!mode) {
        // Audit stock DSpark without replacing its projection or sampler.
        return q.release();
    }
    const char * trace = std::getenv("QROUTER_TRACE");
    q->trace = trace && std::strcmp(trace, "0") != 0;
    q->states = open_output("QROUTER_STATES");
    const char * verification = std::getenv("QROUTER_VERIFICATION");
    if (verification && !std::strcmp(verification, "l2")) {
        q->length = 2;
    } else {
        require(!verification || !std::strcmp(verification, "l4"), "QROUTER_VERIFICATION expects l2 or l4");
    }

    std::string action(mode);
    q->teacher = action == "teacher";
    q->once = action == "once";
    if (q->once || action == "round" || action == "general" || action == "specialists") {
        q->fixed = -1;
        q->first = action == "specialists" ? 2 : 0;
        q->end = action == "general" ? 2 : H;
        q->policy.load(std::getenv("QROUTER_WEIGHTS"));
    } else if (!q->teacher) {
        q->fixed = int(std::find(names, names + H, action) - names);
        require(q->fixed < H, "Unknown QROUTER_MODE");
    }

    const char * directory = std::getenv("QROUTER_LIST");
    require(directory && *directory, "QROUTER_LIST must point to a vocabulary directory");
    GGML_ASSERT(!draft->target_layer_ids.empty());
    q->layer = draft->target_layer_ids.back();
    q->lexicon.load(directory);
    q->gpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    GGML_ASSERT(q->gpu);
    for (int h = 0; h < H; ++h) {
        const auto order = h ? q->lexicon.load_ids(directory, h) : TokenIds{};
        q->heads[h].init(q->gpu.get(), target, draft, sizes[h], order.data());
    }
    std::fprintf(stderr, "QROUTER mode=%s backend=%s K=4 L=%d resident=151936,32768,8192,8192,8192 layer=%u\n",
                 mode, ggml_backend_name(q->gpu.get()), q->length, q->layer);
    return q.release();
}

void qr_begin(qrouter * q, const llama_token * prompt, int count) {
    ++q->request;
    q->cached = -1;
    if (q->need_features()) {
        q->lexicon.begin(prompt, count);
    }
}

void qr_record(qrouter * q, int pos, int anchor, const llama_token * proposal) {
    Event e(q->request, pos, anchor);
    std::copy_n(proposal, K, e.ids[0]);
    q->record(e);
}

int qr_predict(qrouter * q, llama_context * target, int target_row, int pos, int anchor,
               const llama_token * prefix, const float * states, llama_token * proposal) {
    GGML_ASSERT(states && prefix && q->request >= 0);
    Event e(q->request, pos, anchor);
    e.chosen = q->fixed;
    if (q->cached >= 0) {
        e.chosen = q->cached;
        std::copy_n(q->cached_scores, H, e.score);
    }
    if (q->need_features()) {
        const auto start = ggml_time_us();
        float input[N + D];
        q->lexicon.features(prefix, pos, anchor, input);
        read_target(target, target_row, q->layer, input + F);
        std::copy_n(states, (K - 1) * D, input + F + D);
        if (e.chosen < 0) {
            e.chosen = q->policy.choose(input, q->first, q->end, e.score);
            if (q->once) {
                q->cached = e.chosen;
                std::copy_n(e.score, H, q->cached_scores);
            }
            e.decision_us = float(ggml_time_us() - start);
        }
        if (q->states) {
            std::copy_n(states + (K - 1) * D, D, input + N);
            GGML_ASSERT(std::fwrite(input, sizeof(input), 1, q->states) == 1);
        }
    }

    // Only the teacher pays for the four counterfactual projections.
    for (int h = 0; h < H; ++h) {
        if (q->teacher || e.chosen == h) {
            q->heads[h].evaluate(q->gpu.get(), states, anchor, e.ids[h]);
        }
    }
    std::copy_n(e.ids[e.chosen], K, proposal);
    q->record(e);
    return q->length;
}

void qr_close(qrouter * q) { delete q; }
