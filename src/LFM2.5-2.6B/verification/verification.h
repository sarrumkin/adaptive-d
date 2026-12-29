#pragma once

#include <algorithm>
#include <cstring>
#include <stdexcept>

// DSpark always drafts four tokens. Only the remaining output budget can
// shorten the selected verification block during a request.
struct FixedVerification {
    int width = 4;

    explicit FixedVerification(const char *mode) {
        if (mode && !std::strcmp(mode, "l2")) {
            width = 2;
        } else if (mode && std::strcmp(mode, "l4")) {
            throw std::invalid_argument("ADAPTIVE_VERIFICATION must be l4 or l2");
        }
    }

    int length(int remaining) const { return std::min(width, remaining); }
};
