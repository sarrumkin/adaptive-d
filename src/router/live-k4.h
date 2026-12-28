#pragma once
#include "llama.h"

struct live_k4;
LLAMA_API live_k4 *live_open(const llama_model *target, const llama_model *draft);
LLAMA_API void live_close(live_k4 *);
LLAMA_API void live_begin(live_k4 *, const llama_token *ids, int n);
LLAMA_API int live_predict(live_k4 *, const llama_token *history, int pos, llama_token anchor,
                           const float *lfm, const float *shared, llama_token *proposals, int limit);
