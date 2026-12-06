#include <omp.h>

#include "worker.h"
#include "validation.h"

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        TProblemData data{};
        ReadData(argv[1], data);
        unsigned long long init_evaluations = 0;
        auto pool = make_pool(data, options.seed, init_evaluations);
        TSol best = pool.front();

        // A consulta copia as duas soluções sob o mesmo bloqueio da atualização.
        PoolAccess access;
        access.update = [&](const TSol& candidate) {
            #pragma omp critical(solution_pool)
            {
                insert_pool(pool, candidate);
            }
        };
        access.get = [&](int first, int second, TSol& a, TSol& b) {
            #pragma omp critical(solution_pool)
            {
                a = pool[first];
                b = pool[second];
            }
        };

        std::vector<WorkerStats> results(options.workers);
        int actual_workers = 0;
        double started = 0;
        omp_set_dynamic(0);
        #pragma omp parallel num_threads(options.workers)
        {
            #pragma omp single
            {
                actual_workers = omp_get_num_threads();
                started = get_time_in_seconds();
            }
            if (actual_workers == options.workers) {
                int id = omp_get_thread_num();
                results[id] = run_worker(data, id, options.seed, started, options.seconds, access);
            }
        }
        double elapsed = get_time_in_seconds() - started;
        if (actual_workers != options.workers) {
            throw std::runtime_error("OpenMP criou menos threads do que o solicitado.");
        }

        Metrics total{};
        total.best_cost = best.ofv;
        total.time_to_best_s = 0;
        for (const WorkerStats& worker : results) {
            if (better(worker.metrics, total)) {
                best = worker.best;
            }
            combine(total, worker.metrics);
        }
        auto validation = validate_solution(data, best);
        if (!validation.cost_matches) {
            throw std::runtime_error("O custo reconstruído diverge do custo registrado.");
        }
        print_result(total, elapsed, validation.feasible, validation.reconstructed_cost,
                     init_evaluations, best.rk);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
