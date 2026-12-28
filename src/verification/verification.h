#pragma once
#include <algorithm>

// K is always four. Return the number of proposals to pass to the verifier.
// Input contains survival probabilities P(A >= j), not conditional probabilities.
inline int verification_length(const double *probabilities, int previous, int limit) {
    // Measured microseconds for L=1..4 and a change of graph shape on M1 Pro.
    constexpr double cost[] = {33547.19849246231, 34179.55996758509, 39998.93527204502, 43949.53353658537};
    constexpr double change_us = 3.0;
    double cumulative[5] = {};
    for (int j = 0; j < 4; ++j) {
        cumulative[j + 1] = cumulative[j] + probabilities[j];
    }

    int length = 1;
    double best = 0, progress = 1;
    for (int l = 1; l <= std::min(4, limit); ++l) {
        // Project onto non-increasing curves using interval means.
        double survival = 1;
        for (int a = 0; a < l; ++a) {
            double upper = 0;
            for (int b = l; b <= 4; ++b) {
                upper = std::max(upper, (cumulative[b] - cumulative[a]) / (b - a));
            }
            survival = std::min(survival, upper);
        }
        progress += survival;
        const double rate = progress / (cost[l - 1] + (previous && previous != l ? change_us : 0));
        if (rate > best) {
            best = rate;
            length = l;
        }
    }
    return length;
}
