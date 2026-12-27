// Qwen3-1.7B Q8 and DSpark K4. Single-stream verification on Apple Silicon.
// The target keeps its full vocabulary. Gather Q8 rows without requantization.
#include "qrouter.h"
#include "llama-model.h"
#include "ggml-cpp.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
constexpr int V = 151936, D = 2048, K = 4, F = D*K + 16;
constexpr int sizes[3] = {4096, 32768, V};
using Vec = std::vector<float>;

template<class T>
void read_n(std::ifstream & stream, T * data, size_t count) {
    stream.read(reinterpret_cast<char *>(data), sizeof(T) * count);
    GGML_ASSERT(stream.good());
}

FILE * open_output(const char * variable) {
    auto path = std::getenv(variable);
    GGML_ASSERT(path);
    auto file = std::fopen(path, "wb");
    GGML_ASSERT(file);
    return file;
}

void gather(ggml_tensor * src, ggml_tensor * dest, const int32_t * ids) {
    const size_t stride = src->nb[1];
    GGML_ASSERT(stride == dest->nb[1] && ggml_is_contiguous(src));
    std::vector<char> packed(stride * dest->ne[1]);
    for (int i = 0; i < dest->ne[1]; ++i) {
        ggml_backend_tensor_get(src, packed.data() + i*stride, ids[i]*stride, stride);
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
              int rows, const int32_t * ids) {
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
            auto column = ggml_view_2d(ctx, base, rows, 1, K*base->nb[1], i*base->nb[1]);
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
            ggml_backend_tensor_set(map, ids, 0, sizeof(int32_t)*rows);
            gather(target->output, output, ids);
            gather(draft->dspark_markov_w2, w2, ids);
        }
    }

    void evaluate(ggml_backend_t gpu, const float * states, int anchor, int32_t * out) {
        ggml_backend_tensor_set(x, states, 0, sizeof(float)*D*K);
        ggml_backend_tensor_set(first, &anchor, 0, sizeof(anchor));
        GGML_ASSERT(ggml_backend_graph_compute(gpu, graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < K; ++i) {
            ggml_backend_tensor_get(prediction[i], out+i, 0, sizeof(int32_t));
            GGML_ASSERT(out[i] >= 0 && out[i] < V);
        }
    }
};

// One record per proposal block. Only the teacher computes counterfactual heads.
struct Event {
    int32_t request, pos, anchor, chosen;
    int32_t ids[3][K];
    float score[3], decision_us;

    Event(int r, int p, int a) : request(r), pos(p), anchor(a), chosen(2), score{}, decision_us(0) {
        for (auto & row : ids) { std::fill(row, row+K, -1); }
    }
};
static_assert(sizeof(Event) == 80, "event layout");

struct Policy {
    int width = 0;
    Vec mean, invsd, w1, b1, w2, b2, costs, input, hidden;
    void load(const char * path) {
        GGML_ASSERT(path);
        std::ifstream f(path, std::ios::binary);
        int32_t header[4];
        read_n(f, header, 4);
        width = header[2];
        GGML_ASSERT(header[0] == 170401 && header[1] == F && width > 0 && width <= 512 && header[3] == 3);
        auto read = [&](Vec & a, size_t size) {
            a.resize(size);
            read_n(f, a.data(), size);
        };
        read(mean, F); read(invsd, F);
        read(w1, F*width); read(b1, width);
        read(w2, width*3); read(b2, 3); read(costs, 3);
        GGML_ASSERT(f.peek() == EOF);
        for (float cost : costs) { GGML_ASSERT(cost > 0 && std::isfinite(cost)); }
        input.resize(F);
        hidden.resize(width);
    }

    int choose(const float * states, const int32_t * prefix, int pos, int anchor,
               const std::vector<int> & bucket, float * score) {
        std::memcpy(input.data(), states, sizeof(float)*D*K);
        // Histogram of token frequency bands in four windows ending with the anchor.
        int offset = D*K;
        for (int window : {1, 8, 32, pos+1}) {
            const int n = std::min(window, pos+1);
            int counts[4] = {0, 0, 0, 0};
            ++counts[bucket[anchor]];
            for (int i = 1; i < n; ++i) { ++counts[bucket[prefix[pos-i]]]; }
            for (int c : counts) { input[offset++] = (float)c/n; }
        }
        for (int j = 0; j < F; ++j) {
            input[j] = std::clamp((input[j]-mean[j])*invsd[j], -6.0f, 6.0f);
        }
        cblas_sgemv(CblasRowMajor, CblasNoTrans, width, F, 1.f, w1.data(), F, input.data(), 1,
                    0.f, hidden.data(), 1);
        for (int j = 0; j < width; ++j) { hidden[j] = std::max(0.f, hidden[j]+b1[j]); }
        int best = 0;
        for (int h = 0; h < 3; ++h) {
            float estimate = b2[h] + cblas_sdot(width, w2.data()+width*h, 1, hidden.data(), 1);
            score[h] = (1.f + std::clamp(estimate, 0.f, 4.f)) / costs[h];
            GGML_ASSERT(std::isfinite(score[h]));
            if (score[h] > score[best]) { best = h; }
        }
        return best;
    }
};
} // namespace

struct qrouter {
    ggml_backend_ptr gpu;
    Head heads[3];
    Policy policy;
    std::vector<int> bucket;
    FILE * events = nullptr;
    FILE * states = nullptr;
    int request = -1;
    int fixed = 2;
    bool teacher = false;

    void record(const Event & e) {
        GGML_ASSERT(std::fwrite(&e, sizeof(e), 1, events) == 1);
    }
    ~qrouter() {
        if (events) { std::fclose(events); }
        if (states) { std::fclose(states); }
    }
};

qrouter * qr_open(const llama_model * target, const llama_model * draft) {
    auto q = new qrouter;
    q->events = open_output("QROUTER_EVENTS");
    const char * mode = std::getenv("QROUTER_MODE");
    if (!mode) { return q; } // The stock sampler is traced only during the equivalence check.
    std::string action(mode);
    q->teacher = action == "teacher";
    if (q->teacher || std::getenv("QROUTER_VALIDATE")) {
        q->states = open_output("QROUTER_STATES");
    }
    if (action == "adaptive") {
        q->policy.load(std::getenv("QROUTER_WEIGHTS"));
        q->fixed = -1;
    } else if (!q->teacher) {
        GGML_ASSERT(action == "4096" || action == "32768" || action == "151936");
        q->fixed = action == "4096" ? 0 : (action == "32768" ? 1 : 2);
    }
    std::ifstream f(std::getenv("QROUTER_LIST"), std::ios::binary);
    std::vector<int32_t> ids(sizes[1]);
    read_n(f, ids.data(), ids.size());
    GGML_ASSERT(f.peek() == EOF);
    q->bucket.assign(V, 3);
    for (int i = 0; i < sizes[1]; ++i) {
        int id = ids[i];
        GGML_ASSERT(id >= 0 && id < V && q->bucket[id] == 3);
        q->bucket[id] = i < 256 ? 0 : (i < sizes[0] ? 1 : 2);
    }
    q->gpu.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
    GGML_ASSERT(q->gpu);
    for (int h = 0; h < 3; ++h) {
        q->heads[h].init(q->gpu.get(), target, draft, sizes[h], ids.data());
    }
    std::fprintf(stderr, "QROUTER mode=%s backend=%s K=4 resident=4096,32768,151936 width=%d\n",
                 mode, ggml_backend_name(q->gpu.get()), q->policy.width);
    return q;
}

void qr_begin(qrouter * q) { ++q->request; }

void qr_record(qrouter * q, int pos, int anchor, const llama_token * proposal) {
    Event e(q->request, pos, anchor);
    std::copy(proposal, proposal+K, e.ids[2]);
    q->record(e);
}

void qr_predict(qrouter * q, int pos, int anchor, const llama_token * prefix,
                const float * states, llama_token * proposal) {
    GGML_ASSERT(states && prefix && q->request >= 0);
    Event e(q->request, pos, anchor);
    e.chosen = q->fixed;
    if (q->fixed < 0) {
        auto start = ggml_time_us();
        e.chosen = q->policy.choose(states, prefix, pos, anchor, q->bucket, e.score);
        e.decision_us = float(ggml_time_us() - start);
    }
    for (int h = 0; h < 3; ++h) {
        if (q->teacher || e.chosen == h) {
            q->heads[h].evaluate(q->gpu.get(), states, anchor, e.ids[h]);
        }
    }
    std::copy(e.ids[e.chosen], e.ids[e.chosen]+K, proposal);
    if (q->states) { GGML_ASSERT(std::fwrite(states, sizeof(float), D*K, q->states) == D*K); }
    q->record(e);
}

void qr_close(qrouter * q) { delete q; }
