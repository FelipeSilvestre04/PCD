#pragma once

struct Validation {
    bool feasible = false;
    bool cost_matches = false;
    double reconstructed_cost = std::numeric_limits<double>::quiet_NaN();
};

// Rebuild the schedule once after timing. Sum its real edges independently
// of the incremental insertion deltas used during the BRKGA search.
inline Validation validate_solution(const TProblemData& data, const TSol& solution) {
    if (solution.rk.size() != static_cast<size_t>(data.n)) return {};
    for (double key : solution.rk) {
        if (!std::isfinite(key) || key < 0 || key >= 1) return {};
    }

    std::vector<std::vector<int>> schedule;
    DecoderImpl(solution, data, &schedule);
    std::vector<bool> seen(data.n, false);
    double cost = 0;
    bool feasible = true;
    for (int m = 0; m < data.num_machines; ++m) {
        int previous = data.initial_state[m];
        double load = 0;
        for (int product : schedule[m]) {
            if (product < 0 || product >= data.n || seen[product]) return {};
            seen[product] = true;
            const double rate = data.production_rates[product * data.num_machines + m];
            if (rate <= 1e-6) return {};
            const auto edge = (previous * data.n + product) * data.num_machines + m;
            cost += data.setup_costs[edge];
            load += data.setup_times[edge] + data.demands[product] / rate;
            previous = product;
        }
        if (load > data.machine_capacities[m] + 1e-6) feasible = false;
    }
    for (int product = 0; product < data.n; ++product) {
        if (!seen[product]) {
            feasible = false;
            cost += 100000.0 + 1000.0 * data.demands[product];
        }
    }
    return {feasible, std::abs(cost - solution.ofv) <= 1e-6 + 1e-12 * std::abs(cost), cost};
}
