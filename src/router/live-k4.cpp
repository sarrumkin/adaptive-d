// LFM2.5/DSpark b11201. Evaluate one Q8 graph per round after routing.
// All tensors are resident. No full-vocabulary scatter, host logits or Python callbacks.
#include "live-k4.h"
#include "verification.h"
#include "llama-model.h"
#include "ggml-cpp.h"
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {
constexpr int V = 128000, D = 2048, F = 123, N = F + 4 * D, M = 64, O = 36, E = 17;
constexpr int sizes[5] = {V, 32768, 8192, 8192, 8192};
using ids = std::vector<llama_token>;
using floats = std::vector<float>;
template <class T> void load(std::ifstream &stream, T *data, size_t count) {
    stream.read(reinterpret_cast<char *>(data), count * sizeof(T));
    GGML_ASSERT(stream.good());
}
void upload(std::ifstream &stream, ggml_tensor *t) {
    std::vector<char> buf(std::min<size_t>(ggml_nbytes(t), 1u << 20));
    for (size_t i = 0; i < ggml_nbytes(t); i += buf.size()) {
        size_t n = std::min(buf.size(), ggml_nbytes(t) - i);
        load(stream, buf.data(), n);
        ggml_backend_tensor_set(t, buf.data(), i, n);
    }
}
struct head_graph {
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_cgraph *graph = nullptr;
    ggml_tensor *hidden = nullptr, *anchor = nullptr, *predictions[4] = {};
    void init(ggml_backend_t backend, const llama_model *target, const llama_model *draft, int h,
              std::ifstream &stream) {
        context.reset(ggml_init({2u << 20, nullptr, true}));
        auto ctx = context.get();
        graph = ggml_new_graph_custom(ctx, 256, false);
        const int rows = sizes[h];
        auto w1 = draft->dspark_markov_w1;
        auto w2 = h ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 256, rows) : draft->dspark_markov_w2;
        auto out = h ? ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D, rows) : target->output;
        auto map = h ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, rows) : nullptr;
        GGML_ASSERT(w1 && w2 && out && !target->output_s && !draft->dspark_markov_w2_s);
        GGML_ASSERT(out->ne[0] == D && w2->ne[0] == 256 && out->ne[1] == rows && w2->ne[1] == rows);
        GGML_ASSERT(w1->ne[0] == 256 && w1->ne[1] == V && out->type == GGML_TYPE_Q8_0 &&
                    w2->type == GGML_TYPE_Q8_0);
        hidden = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, 4);
        anchor = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        ggml_set_input(hidden);
        ggml_set_input(anchor);
        auto base = ggml_mul_mat(ctx, out, hidden);
        auto prev = anchor;
        // Same bias recurrence, base strides and local->global conversion as build_dspark_markov_head.
        for (int j = 0; j < 4; j++) {
            auto w1prev = ggml_get_rows(ctx, w1, prev);
            auto bias = ggml_mul_mat(ctx, w2, w1prev);
            auto column = ggml_view_2d(ctx, base, rows, 1, base->nb[1] * 4, j * base->nb[1]);
            prev = ggml_argmax(ctx, ggml_add(ctx, column, bias));
            if (map) {
                auto lut = ggml_reshape_2d(ctx, map, 1, rows);
                prev = ggml_reshape_1d(ctx, ggml_get_rows(ctx, lut, prev), 1);
            }
            predictions[j] = prev;
            ggml_set_output(prev);
        }
        ggml_build_forward_expand(graph, prev);
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx, backend));
        GGML_ASSERT(buffer);
        if (h) {
            upload(stream, map);
            upload(stream, out);
            upload(stream, w2);
        }
    }
    void run(ggml_backend_t backend, llama_token last, const float *states, llama_token *result) {
        ggml_backend_tensor_set(hidden, states, 0, 4 * D * sizeof(float));
        ggml_backend_tensor_set(anchor, &last, 0, sizeof(last));
        GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        for (int i = 0; i < 4; i++) {
            ggml_backend_tensor_get(predictions[i], result + i, 0, sizeof(llama_token));
            GGML_ASSERT(result[i] >= 0 && result[i] < V);
        }
    }
};
} // namespace

struct live_k4 {
    ggml_backend_ptr backend;
    std::array<head_graph, 5> heads;
    int fixed_length = 4, previous = 0;
    bool trace = false;
    double price[6]; // Five head costs in ms, followed by the calibrated cost multiplier.
    floats mean, sd, scale, a, b, c, d, rows;
    std::vector<double> rank;
    std::vector<char> patterns;
    ids prompt, verified;
    std::array<uint8_t, V> seen = {};
    float pmean[E], recent[E], x[N], z[N];
    bool direct = false;
    live_k4(const llama_model *target, const llama_model *draft) {
        const char *mode = std::getenv("ADAPTIVE_VERIFICATION");
        if (mode && !std::strcmp(mode, "dynamic"))
            fixed_length = 0;
        else if (mode && !std::strcmp(mode, "l2"))
            fixed_length = 2;
        else
            GGML_ASSERT(!mode || !std::strcmp(mode, "l4"));
        trace = std::getenv("ADAPTIVE_TRACE") != nullptr;
        std::ifstream stream(std::getenv("ADAPTIVE_BUNDLE"), std::ios::binary);
        char magic[8];
        load(stream, magic, 8);
        GGML_ASSERT(!std::memcmp(magic, "LFMK4v01", 8));
        load(stream, price, 6);
        auto fill = [&](floats &v, int n) {
            v.resize(n);
            load(stream, v.data(), n);
        };
        fill(mean, N);
        fill(sd, N);
        fill(scale, N);
        fill(a, N * M);
        fill(b, M);
        fill(c, M * O);
        fill(d, O);
        rank.resize(V);
        load(stream, rank.data(), V);
        fill(rows, V * E);
        patterns.resize(V * 6);
        load(stream, patterns.data(), V * 6);
        backend.reset(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr));
        GGML_ASSERT(backend);
        for (int h = 0; h < 5; h++)
            heads[h].init(backend.get(), target, draft, h, stream);
        GGML_ASSERT(stream.peek() == std::ifstream::traits_type::eof());
        std::fprintf(stderr, "Adaptive DSpark K4 on %s, verification=%s\n", ggml_backend_name(backend.get()),
                     mode ? mode : "l4");
    }
    void average(const ids &values, int window, float *dest) {
        int n = std::min(int(values.size()), window);
        std::fill_n(dest, E, 0.f);
        for (auto it = values.end() - n; it != values.end(); ++it) {
            auto row = &rows[E * (*it)];
            for (int j = 0; j < E; ++j)
                dest[j] += row[j];
        }
        for (int j = 0; j < E; ++j)
            dest[j] /= float(n);
    }
    void begin(const llama_token *data, int n) {
        GGML_ASSERT(n >= 3);
        prompt.assign(data, data + n);
        previous = 0;
        seen.fill(0);
        for (auto id : prompt) {
            GGML_ASSERT(id >= 0 && id < V);
            seen[id] = 1;
        }
        direct = data[n - 3] == 124901 && data[n - 2] == 124902 && data[n - 1] == 8;
        average(prompt, n, pmean);
        average(prompt, 32, recent);
    }
    int phase() const {
        int start = int(verified.size());
        while (start && verified[start - 1] != 124902)
            --start;
        if (!start && !direct)
            return 0;
        int fences = 0, run = 0;
        for (int i = start; i < int(verified.size()); i++) {
            const char *q = &patterns[6 * verified[i]];
            for (; *q; q++) {
                if (*q != 96)
                    run = 0;
                else if (++run == 3) {
                    ++fences;
                    run = 0;
                }
            }
        }
        return !fences ? 1 : (fences % 2 ? 2 : 3);
    }
    bool repeated(int n) const {
        if (int(verified.size()) <= n)
            return false;
        return std::search(verified.begin(), verified.end() - 1, verified.end() - n, verified.end()) !=
               verified.end() - 1;
    }
    void features(const llama_token *history, int pos, llama_token anchor, const float *lfm,
                  const float *shared) {
        verified.assign(history + prompt.size(), history + pos);
        verified.push_back(anchor);
        const int count = int(verified.size()), local = std::min(16, count);
        const auto last = verified.back();
        int nfr = 0, nes = 0, in_prompt = 0, unique = 0;
        double max_rank = 0, sum = 0;
        for (auto it = verified.end() - local; it != verified.end(); ++it) {
            auto id = *it;
            GGML_ASSERT(id >= 0 && id < V);
            max_rank = std::max(max_rank, rank[id]);
            sum += rank[id];
            nfr += int(rows[id * E + 1]);
            nes += int(rows[id * E + 4]);
            in_prompt += seen[id];
            unique += std::find(verified.end() - local, it, id) == it;
        }
        int i = 0;
        x[i++] = rank[last];
        x[i++] = sum / local;
        x[i++] = count == 1;
        x[i++] = rows[last * E + 1];
        x[i++] = float(nfr) / local;
        x[i++] = rows[last * E + 4];
        x[i++] = float(nes) / local;
        for (int len : {1, 4, 16, 64}) {
            average(verified, len, x + i);
            i += E;
        }
        std::copy_n(pmean, E, x + i);
        i += E;
        std::copy_n(recent, E, x + i);
        i += E;
        x[i++] = std::log(double(count));
        x[i++] = std::log(double(prompt.size()));
        x[i++] = seen[last];
        x[i++] = std::find(verified.begin(), verified.end() - 1, last) != verified.end() - 1;
        x[i++] = float(in_prompt) / local;
        x[i++] = float(unique) / local;
        x[i++] = rank[last] > std::log(32768.0);
        x[i++] = max_rank;
        x[i++] = repeated(2);
        x[i++] = repeated(3);
        int part = phase();
        for (int j = 0; j < 4; j++)
            x[i++] = part == j;
        GGML_ASSERT(i == F);
        std::copy_n(lfm, D, x + i);
        std::copy_n(shared, 3 * D, x + i + D);
    }
    int choose(int limit) {
        for (int i = 0; i < N; i++) {
            float v = std::max(-5.f, std::min(5.f, (x[i] - mean[i]) / sd[i]));
            z[i] = float(static_cast<__fp16>(v * scale[i]));
        }
        float hidden[M], logits[O];
        cblas_sgemv(CblasRowMajor, CblasTrans, N, M, 1.f, a.data(), M, z, 1, 0.f, hidden, 1);
        for (int i = 0; i < M; i++)
            hidden[i] = std::max(hidden[i] + b[i], 0.f);
        cblas_sgemv(CblasRowMajor, CblasTrans, M, O, 1.f, c.data(), O, hidden, 1, 0.f, logits, 1);
        double p[O];
        for (int i = 0; i < O; i++)
            p[i] = 1. / (1. + std::exp(-std::clamp(double(logits[i] + d[i]), -80., 80.)));
        // Each group has four positions. Groups are full, four misses, four rescues.
        double raw[5][4] = {}, mu[5] = {};
        int best = 0;
        for (int h = 0; h < 5; h++) {
            mu[h] = 1.;
            for (int j = 0; j < 4; j++) {
                raw[h][j] = h ? p[j] * (1. - p[h * 4 + j]) + (1. - p[j]) * p[(h + 4) * 4 + j] : p[j];
                mu[h] += raw[h][j];
            }
            if (mu[h] - price[5] * price[h] > mu[best] - price[5] * price[best])
                best = h;
        }
        previous =
            fixed_length ? std::min(fixed_length, limit) : verification_length(raw[best], previous, limit);
        return best;
    }
    int predict(const llama_token *history, int pos, llama_token anchor, const float *lfm,
                const float *shared, llama_token *result, int limit) {
        GGML_ASSERT(!prompt.empty() && pos >= int(prompt.size()) && anchor >= 0 && anchor < V && limit > 0);
        features(history, pos, anchor, lfm, shared);
        int selected = choose(limit);
        heads[selected].run(backend.get(), anchor, shared, result);
        if (trace) {
            static const char *names[] = {"full", "fr32", "gazeta", "python", "spanish"};
            std::fprintf(stderr, "adaptive pos=%d head=%s L=%d\n", pos, names[selected], previous);
        }
        return previous;
    }
};
live_k4 *live_open(const llama_model *target, const llama_model *draft) { return new live_k4(target, draft); }
void live_close(live_k4 *l) { delete l; }
void live_begin(live_k4 *l, const llama_token *data, int n) { l->begin(data, n); }
int live_predict(live_k4 *l, const llama_token *history, int pos, llama_token anchor, const float *lfm,
                 const float *shared, llama_token *result, int limit) {
    return l->predict(history, pos, anchor, lfm, shared, result, limit);
}
