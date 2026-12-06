#pragma once

#include <algorithm>
#include <vector>

// Called by the pool owner, or with the shared pool locked by its caller.
inline void sort_pool(std::vector<TSol>& entries) {
    // The original selection sort defines the order used to perturb clones.
    for (auto next = entries.begin(); next != entries.end(); ++next) {
        auto minimum = std::min_element(next, entries.end(), sortByFitness);
        if (next != minimum) std::iter_swap(next, minimum);
    }
}

template<class Evaluate>
void initialize_pool(std::vector<TSol>& entries, const TProblemData& data, Evaluate evaluate) {
    for (size_t i = 0; i < entries.size(); ++i) {
        TSol& solution = entries[i];
        CreateInitialSolutions(solution, data.n);
        if (i == 0) solution.rk.back() = 0.999;
        solution.ofv = evaluate(solution, data);
        solution.best_time = get_time_in_seconds();
    }
    sort_pool(entries);
    bool changed = false;
    for (int i = static_cast<int>(entries.size()) - 1; i > 0; --i) {
        if (entries[i].ofv != entries[i - 1].ofv) continue;
        for (int j = 0; j < 0.2 * data.n; ++j) {
            const int position = irandomico(0, data.n - 1);
            entries[i].rk[position] = randomico(0, 1);
        }
        entries[i].ofv = evaluate(entries[i], data);
        changed = true;
    }
    if (changed) sort_pool(entries);
}

inline void insert_pool(std::vector<TSol>& entries, const TSol& solution) {
    for (const auto& entry : entries) {
        if (entry.ofv == solution.ofv) return;
    }
    // As in RKO, any new objective value may replace the last entry.
    auto pos = entries.end() - 1;
    while (pos != entries.begin() && (pos - 1)->ofv > solution.ofv) {
        *pos = std::move(*(pos - 1));
        --pos;
    }
    *pos = solution;
}
