#pragma once

// Private to qrouter.cpp. The router consumes a committed prefix, one target
// state and three draft states. Only the audit stream includes draft state 4.

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen {
constexpr int V = 151936, D = 2048, K = 4, H = 5;
constexpr int E = 17, F = 123, N = F + 4 * D, M = 64, O = 36;
constexpr int sizes[H] = {V, 32768, 8192, 8192, 8192};
constexpr const char * names[H] = {"full", "fr32", "russian", "python", "spanish"};
using TokenIds = std::vector<int32_t>;
using floats = std::vector<float>;

inline void require(bool valid, const char * message) {
    if (!valid) {
        throw std::runtime_error(message);
    }
}

template <class T> void read_n(std::ifstream & stream, T * data, size_t count) {
    stream.read(reinterpret_cast<char *>(data), count * sizeof(T));
    require(stream.good(), "Missing or truncated Qwen router file");
}

struct Lexicon {
    static constexpr int32_t end_think = 151668;
    std::vector<double> rank;
    floats rows;
    std::vector<char> patterns;

    // Cache prompt statistics once per request. Rebuild verified from accepted IDs only.
    TokenIds prompt, verified;
    std::array<uint8_t, V> seen = {};
    float pmean[E], recent[E];
    bool direct = false;

    void load(const std::string & directory) {
        std::ifstream stream(directory + "/lexicon.bin", std::ios::binary);
        require(stream.is_open(), "Cannot open lexicon.bin in QROUTER_LIST");
        rank.resize(V);
        rows.resize(V * E);
        patterns.resize(V * 6);
        read_n(stream, rank.data(), rank.size());
        read_n(stream, rows.data(), rows.size());
        read_n(stream, patterns.data(), patterns.size());
        require(stream.peek() == EOF, "Unexpected bytes in lexicon.bin");
    }

    TokenIds load_ids(const std::string & directory, int h) const {
        std::ifstream stream(directory + "/" + names[h] + ".i32", std::ios::binary);
        require(stream.is_open(), "Cannot open a compact vocabulary in QROUTER_LIST");
        TokenIds order(sizes[h]);
        read_n(stream, order.data(), order.size());
        require(stream.peek() == EOF, "Unexpected number of vocabulary IDs");

        // A lexicon from another run could change routing without changing tensor shapes.
        std::vector<uint8_t> member(V, 0);
        for (auto id : order) {
            require(id >= 0 && id < V && !member[id], "Invalid or duplicate Qwen vocabulary ID");
            member[id] = 1;
        }
        for (int id = 0; id < V; ++id) {
            require(rows[id * E + h] == float(member[id]), "Inconsistent Qwen lexicon and vocabulary");
        }
        return order;
    }

    void average(const TokenIds & values, int window, float * dest) const {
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

    void begin(const int32_t * data, int n) {
        require(data && n > 0, "Empty Qwen prompt");
        prompt.assign(data, data + n);
        seen.fill(0);
        for (auto id : prompt) {
            require(id >= 0 && id < V, "Invalid Qwen prompt ID");
            seen[id] = 1;
        }
        // Qwen's direct-answer template ends with an empty thinking block.
        constexpr int32_t suffix[] = {151667, 271, end_think, 271};
        direct = n >= 4 && std::equal(suffix, suffix + 4, data + n - 4);
        average(prompt, n, pmean);
        average(prompt, 32, recent);
    }

    int phase() const {
        int start = int(verified.size());
        while (start && verified[start - 1] != end_think)
            --start;
        if (!start && !direct)
            return 0;
        int fences = 0, run = 0;
        for (int i = start; i < int(verified.size()); i++) {
            const char * q = &patterns[6 * verified[i]];
            for (const char * end = q + 6; q != end && *q; ++q) {
                if (*q != '`')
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

    void features(const int32_t * history, int pos, int32_t anchor, float * x) {
        require(history && !prompt.empty() && pos >= int(prompt.size()), "Invalid committed prefix");
        verified.assign(history + prompt.size(), history + pos);
        verified.push_back(anchor);
        for (auto id : verified) {
            require(id >= 0 && id < V, "Invalid Qwen generation ID");
        }
        const int count = int(verified.size()), local = std::min(16, count);
        const auto last = verified.back();
        int nfr = 0, nes = 0, in_prompt = 0, unique = 0;
        double max_rank = 0, sum = 0;
        for (auto it = verified.end() - local; it != verified.end(); ++it) {
            auto id = *it;
            max_rank = std::max(max_rank, rank[id]);
            sum += rank[id];
            nfr += int(rows[id * E + 1]);
            nes += int(rows[id * E + 4]);
            in_prompt += seen[id];
            unique += std::find(verified.end() - local, it, id) == it;
        }
        // Preserve the LFM input order, including FR32 and Spanish summaries.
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
        require(i == F, "Invalid lexical feature count");
    }
};

// The same 36 outputs drive every adaptive mode. Restricting the argmax is
// the only difference between Round, General and Specialists.
struct Policy {
    double price[H], lambda;
    floats mean, sd, scale, a, b, c, d;

    void load(const char * path) {
        require(path && *path, "Adaptive modes require QROUTER_WEIGHTS");
        std::ifstream stream(path, std::ios::binary);
        require(stream.is_open(), "Cannot open QROUTER_WEIGHTS");
        char magic[8];
        read_n(stream, magic, 8);
        require(std::memcmp(magic, "QWNK4v01", 8) == 0, "Incompatible Qwen router format");
        read_n(stream, price, H);
        read_n(stream, &lambda, 1);
        for (double cost : price) {
            require(cost > 0 && std::isfinite(cost), "Invalid Qwen head cost");
        }
        require(std::isfinite(lambda), "Invalid Qwen cost multiplier");
        auto fill = [&](floats & v, int n) {
            v.resize(n);
            read_n(stream, v.data(), v.size());
            for (float value : v) {
                require(std::isfinite(value), "Nonfinite Qwen router weight");
            }
        };
        fill(mean, N);
        fill(sd, N);
        fill(scale, N);
        fill(a, N * M);
        fill(b, M);
        fill(c, M * O);
        fill(d, O);
        require(stream.peek() == EOF, "Unexpected bytes in router.bin");
        for (float value : sd) {
            require(value > 0, "Invalid Qwen input standard deviation");
        }
    }

    int choose(const float * x, int first, int end, float * score) const {
        require(first >= 0 && first < end && end <= H, "Invalid Qwen head range");
        float z[N], hidden[M], logits[O];
        for (int i = 0; i < N; ++i) {
            float v = std::clamp((x[i] - mean[i]) / sd[i], -5.f, 5.f);
            // Match rounding in the training matrix before the float32 GEMV.
            z[i] = float(static_cast<__fp16>(v * scale[i]));
        }
        cblas_sgemv(CblasRowMajor, CblasTrans, N, M, 1.f, a.data(), M, z, 1, 0.f, hidden, 1);
        for (int i = 0; i < M; ++i) {
            hidden[i] = std::max(hidden[i] + b[i], 0.f);
        }
        cblas_sgemv(CblasRowMajor, CblasTrans, M, O, 1.f, c.data(), O, hidden, 1, 0.f, logits, 1);
        double p[O];
        for (int i = 0; i < O; ++i) {
            p[i] = 1. / (1. + std::exp(-std::clamp(double(logits[i] + d[i]), -80., 80.)));
        }

        // Four positions per group: Full, four conditional misses, four rescues.
        int best = first;
        double utility[H];
        for (int h = 0; h < H; ++h) {
            double mu = 1.;
            for (int j = 0; j < K; ++j) {
                mu += h ? p[j] * (1. - p[h * K + j]) + (1. - p[j]) * p[(h + H - 1) * K + j] : p[j];
            }
            utility[h] = mu - lambda * price[h];
            score[h] = float(utility[h]);
            require(std::isfinite(score[h]), "Nonfinite Qwen router score");
            if (h >= first && h < end && utility[h] > utility[best]) {
                best = h;
            }
        }
        return best;
    }
};
} // namespace qwen
