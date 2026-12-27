#pragma once
#include "llama.h"

struct qrouter;
LLAMA_API qrouter * qr_open(const llama_model * target, const llama_model * draft);
LLAMA_API void qr_begin(qrouter * q);
LLAMA_API void qr_record(qrouter * q, int pos, int anchor, const llama_token * proposal);
LLAMA_API void qr_predict(qrouter * q, int pos, int anchor, const llama_token * prefix,
                          const float * states, llama_token * proposal);
LLAMA_API void qr_close(qrouter * q);
