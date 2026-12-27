// Diagnostic only. Feed the archived token groups to the target, with no draft model loaded.
// stdin: number of replays, then group count, then pairs (width, retained) and input IDs.
// The final group's retained count selects the row that predicts the next ID.
// stdout goes to a private binary file containing one full float32 logit vector per replay.
#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

static int read_int(int lower, int upper) {
    int value;
    if (!(std::cin >> value) || value < lower || value > upper) {
        throw std::runtime_error("invalid token group");
    }
    return value;
}

static void evaluate(llama_context * ctx, llama_batch_ext * batch, int nv, std::ostream & file) {
    const int groups = read_int(2, 130);
    llama_memory_t memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    int position = 0;
    for (int group = 0; group < groups; ++group) {
        llama_batch_ext_clear(batch);
        const int n = read_int(1, group ? 5 : 2048);
        const int retained = read_int(1, n);
        if ((!group && n != retained) || position + n > 2048) {
            throw std::runtime_error("invalid group bounds");
        }
        for (int j = 0; j < n; ++j) {
            const llama_token token = read_int(0, nv - 1);
            const int idx = llama_batch_ext_add_token(batch, 0, token);
            const llama_pos pos = position + j;
            if (idx != j || !llama_batch_ext_set_pos(batch, idx, &pos)
                    || !llama_batch_ext_set_output_logits(batch, idx, group > 0 || j == n - 1)) {
                throw std::runtime_error("could not construct token group");
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            throw std::runtime_error("target decode failed");
        }
        if (group + 1 == groups) {
            const float * logits = llama_get_logits_ith(ctx, retained - 1);
            if (!logits || !file.write(reinterpret_cast<const char *>(logits), sizeof(float) * nv)) {
                throw std::runtime_error("cannot save target logits");
            }
        }
        position += retained;
        if (retained < n && !llama_memory_seq_rm(memory, 0, position, -1)) {
            throw std::runtime_error("KV removal failed");
        }
        if (llama_memory_seq_pos_max(memory, 0) != position - 1) {
            throw std::runtime_error("unexpected last KV position");
        }
    }
}

int main(int argc, char ** argv) try {
    if (argc != 3) {
        throw std::runtime_error("usage: replay TARGET.gguf LOGITS.f32");
    }
    std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open output file");
    }
    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        throw std::runtime_error("target could not be loaded");
    }
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (nv != 151936) {
        throw std::runtime_error("incorrect target vocabulary");
    }
    llama_context_params params = llama_context_default_params();
    params.n_ctx = params.n_batch = 2048;
    params.n_ubatch = 512;
    params.n_seq_max = 1;
    params.kv_unified = false;
    params.n_threads = params.n_threads_batch = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        throw std::runtime_error("could not create target context");
    }
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        throw std::runtime_error("could not allocate batch");
    }
    const int count = read_int(1, 100000);
    for (int i = 0; i < count; ++i) {
        evaluate(ctx, batch, nv, out);
        std::fprintf(stderr, "replay vector %d / %d\n", i + 1, count);
    }
    out.close();
    if (!out || !(std::cin >> std::ws).eof()) {
        throw std::runtime_error("trailing input or incomplete output");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return EXIT_SUCCESS;
} catch (const std::exception & error) {
    std::fprintf(stderr, "%s\n", error.what());
    return EXIT_FAILURE;
}
