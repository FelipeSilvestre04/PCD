#pragma once

#include <atomic>
#include <ctime>
#include <filesystem>
#include <functional>
#include <random>
#include <utility>
#include "metrics.h"
#include "../cpp/src/Data.h"
#include "../cpp/src/Problem/Problem_BestFit.h"

// Every worker has its own RNG, deadline and counters, including in OpenMP.
inline thread_local std::mt19937 rng;
inline std::atomic<bool> stop_execution{false};  // flag used by the legacy operators

struct PoolAccess {
    std::function<void(const TSol&)> update;
    std::function<void(int, int, TSol&, TSol&)> get;
};

struct WorkerStats {
    Metrics metrics;
    TSol best;
};

struct WorkerContext {
    double start, deadline;
    const PoolAccess& pool;
    WorkerStats stats;
};
inline thread_local WorkerContext* worker = nullptr;
struct DeadlineReached {};

// Hooks called by the original BRKGA and by its Nelder–Mead search.
double Decoder(TSol&, const TProblemData&);
int PoolSize();
void GetPoolSolutions(int, int, TSol&, TSol&);
void UpdatePoolSolutions(const TSol&, const char*, int);

#define RKO_EXTERNAL_POOL
#include "../cpp/src/Method.h"
#undef RKO_EXTERNAL_POOL
#include "../cpp/src/QLearning.h"
#include "../cpp/src/MH/BRKGA.h"
#include "pool.h"

inline int PoolSize() { return POOL_SIZE; }

inline void GetPoolSolutions(int first, int second, TSol& one, TSol& two) {
    auto& m = worker->stats.metrics;
    double start = get_time_in_seconds();
    worker->pool.get(first, second, one, two);
    m.pool_worker_s += get_time_in_seconds() - start;
    ++m.pool_queries;
}

inline void UpdatePoolSolutions(const TSol& solution, const char*, int) {
    auto& m = worker->stats.metrics;
    double start = get_time_in_seconds();
    worker->pool.update(solution);
    m.pool_worker_s += get_time_in_seconds() - start;
    ++m.pool_updates;
}

inline double Decoder(TSol& solution, const TProblemData& data) {
    if (get_time_in_seconds() >= worker->deadline) throw DeadlineReached{};
    double cost = DecoderImpl(solution, data);
    auto& stats = worker->stats;
    ++stats.metrics.evaluations;
    if (cost < stats.metrics.best_cost) {
        stats.metrics.best_cost = cost;
        stats.metrics.time_to_best_s = get_time_in_seconds() - worker->start;
        stats.best.rk = solution.rk;
        stats.best.ofv = cost;
    }
    return cost;
}

inline WorkerStats run_worker(const TProblemData& data, int worker_id,
                              unsigned seed, double start, double seconds,
                              const PoolAccess& pool_access) {
    const auto parameters = std::filesystem::path(__FILE__).parent_path()
                            / "../cpp/config/ParametersOffline.txt";
    rng.seed(seed + 104729U * (static_cast<unsigned>(worker_id) + 1));
    TRunData run{};
    run.strategy = 2;
    run.control = 0;
    run.restart = 1;
    run.MAXRUNS = 1;
    run.MAXTIME = static_cast<int>(std::ceil(seconds));
    run.sizePool = POOL_SIZE;
    WorkerContext context{start, start + seconds, pool_access, {}};
    worker = &context;
    try {
        BRKGA(run, data, parameters.c_str());
    } catch (const DeadlineReached&) {
        // Includes initialization, crossover, mutants and local search.
    }
    worker = nullptr;
    return std::move(context.stats);
}
