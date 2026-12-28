#pragma once

#include "llama.h"

// Internal bridge between llama.cpp's speculative driver and the DSpark heads.
struct qrouter;
LLAMA_API qrouter * qr_open(const llama_model * target, const llama_model * draft);
LLAMA_API void qr_close(qrouter * q);
LLAMA_API void qr_begin(qrouter * q, const llama_token * prompt, int count);
LLAMA_API void qr_record(qrouter * q, int pos, int anchor, const llama_token * proposal);
LLAMA_API int qr_predict(qrouter * q, llama_context * target, int target_row, int pos, int anchor,
                         const llama_token * prefix, const float * states, llama_token * proposal);
