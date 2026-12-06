#pragma once

#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct Options {
    std::string instance;
    int workers;
    double seconds;
    unsigned seed;
};

template<typename T>
inline T integer_arg(std::string_view arg) {
    T value{};
    auto result = std::from_chars(arg.data(), arg.data() + arg.size(), value);
    if (result.ec != std::errc{} || result.ptr != arg.data() + arg.size())
        throw std::invalid_argument("Argumento inteiro inválido");
    return value;
}

inline Options parse_options(int argc, char** argv) {
    if (argc != 5)
        throw std::invalid_argument("Uso: executável INSTÂNCIA TRABALHADORES SEGUNDOS SEMENTE");
    std::size_t used = 0;
    Options opt{argv[1], integer_arg<int>(argv[2]), std::stod(argv[3], &used),
                integer_arg<unsigned>(argv[4])};
    if (opt.workers < 1 || !std::isfinite(opt.seconds) || opt.seconds <= 0 ||
        used != std::string_view(argv[3]).size() ||
        opt.seconds > std::numeric_limits<int>::max())
        throw std::invalid_argument("Trabalhadores e segundos devem ser positivos");
    return opt;
}

struct Metrics {
    long long evaluations = 0, pool_queries = 0, pool_updates = 0;
    double pool_worker_s = 0;
    double best_cost = std::numeric_limits<double>::infinity();
    double time_to_best_s = 0;
};

inline bool better(const Metrics& candidate, const Metrics& best) {
    return candidate.best_cost < best.best_cost ||
           (candidate.best_cost == best.best_cost && candidate.time_to_best_s < best.time_to_best_s);
}

inline void combine(Metrics& total, const Metrics& worker) {
    total.evaluations += worker.evaluations;
    total.pool_queries += worker.pool_queries;
    total.pool_updates += worker.pool_updates;
    total.pool_worker_s += worker.pool_worker_s;
    if (better(worker, total)) {
        total.best_cost = worker.best_cost;
        total.time_to_best_s = worker.time_to_best_s;
    }
}

inline void print_result(const Metrics& m, double elapsed_s, bool feasible,
                         double reconstructed_cost, unsigned long long init_evaluations,
                         const std::vector<double>& winning_keys) {
    std::cout << std::setprecision(17)
              << "{\"evaluations\":" << m.evaluations
              << ",\"init_evaluations\":" << init_evaluations
              << ",\"total_evaluations\":" << init_evaluations + m.evaluations
              << ",\"elapsed_s\":" << elapsed_s
              << ",\"best_cost\":" << m.best_cost
              << ",\"time_to_best_s\":" << m.time_to_best_s
              << ",\"pool_queries\":" << m.pool_queries
              << ",\"pool_updates\":" << m.pool_updates
              << ",\"pool_worker_s\":" << m.pool_worker_s
              << ",\"feasible\":" << std::boolalpha << feasible
              << ",\"reconstructed_cost\":" << reconstructed_cost
              << ",\"winning_keys\":[";
    for (std::size_t i = 0; i < winning_keys.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << winning_keys[i];
    }
    std::cout << "]}\n";
}
