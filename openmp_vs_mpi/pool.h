#pragma once

#include "../cpp/src/Pool.h"

inline constexpr int POOL_SIZE = 20;

// Pool initialization has its own seed and evaluation counter.
inline std::vector<TSol> make_pool(const TProblemData& data, unsigned seed,
                                   unsigned long long& init_evaluations) {
    std::vector<TSol> entries(POOL_SIZE);
    rng.seed(seed);
    init_evaluations = 0;
    initialize_pool(entries, data, [&](TSol& solution, const TProblemData& instance) {
        ++init_evaluations;
        return DecoderImpl(solution, instance);
    });
    return entries;
}
