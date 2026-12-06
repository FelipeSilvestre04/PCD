#include <mpi.h>
#include "worker.h"
#include "validation.h"

namespace {
enum Tag { UPDATE_POOL = 1, GET_SOLUTIONS, FINISHED, REPLY, WINNING_KEYS };

// Wire format for a solution: objective value followed by the n random keys.
void pack(const TSol& solution, double* out) {
    out[0] = solution.ofv;
    std::copy(solution.rk.begin(), solution.rk.end(), out + 1);
}

void unpack(const double* in, int n, TSol& solution) {
    solution.ofv = in[0];
    solution.rk.assign(in + 1, in + 1 + n);
}

PoolAccess remote_pool(int n) {
    PoolAccess access;
    access.update = [n](const TSol& solution) {
        std::vector<double> msg(n + 1);
        pack(solution, msg.data());
        MPI_Send(msg.data(), n + 1, MPI_DOUBLE, 0, UPDATE_POOL, MPI_COMM_WORLD);
        // The operation ends after the coordinator has processed the update.
        MPI_Recv(nullptr, 0, MPI_BYTE, 0, REPLY, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    };
    access.get = [n](int i, int j, TSol& first, TSol& second) {
        int indices[] = {i, j};
        MPI_Send(indices, 2, MPI_INT, 0, GET_SOLUTIONS, MPI_COMM_WORLD);
        std::vector<double> msg(2 * (n + 1));
        MPI_Recv(msg.data(), 2 * (n + 1), MPI_DOUBLE, 0, REPLY, MPI_COMM_WORLD,
                 MPI_STATUS_IGNORE);
        unpack(msg.data(), n, first);
        unpack(msg.data() + n + 1, n, second);
    };
    return access;
}

void serve_pool(std::vector<TSol>& pool, int n, int workers) {
    std::vector<double> msg(2 * (n + 1));
    int finished = 0;
    while (finished < workers) {
        MPI_Status status;
        MPI_Probe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &status);
        int src = status.MPI_SOURCE;
        switch (status.MPI_TAG) {
        case UPDATE_POOL: {
            MPI_Recv(msg.data(), n + 1, MPI_DOUBLE, src, UPDATE_POOL, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            TSol candidate{};
            unpack(msg.data(), n, candidate);
            insert_pool(pool, candidate);
            MPI_Send(nullptr, 0, MPI_BYTE, src, REPLY, MPI_COMM_WORLD);
            break;
        }
        case GET_SOLUTIONS: {
            int indices[2];
            MPI_Recv(indices, 2, MPI_INT, src, GET_SOLUTIONS, MPI_COMM_WORLD,
                     MPI_STATUS_IGNORE);
            pack(pool.at(indices[0]), msg.data());
            pack(pool.at(indices[1]), msg.data() + n + 1);
            MPI_Send(msg.data(), 2 * (n + 1), MPI_DOUBLE, src, REPLY, MPI_COMM_WORLD);
            break;
        }
        case FINISHED:
            MPI_Recv(nullptr, 0, MPI_BYTE, src, FINISHED, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            ++finished;
            break;
        default:
            throw std::runtime_error("Unexpected pool message tag");
        }
    }
}

int run(int argc, char** argv, int rank, int size) {
    const auto options = parse_options(argc, argv);
    if (options.workers != size - 1) {
        if (rank == 0) std::cerr << "MPI requires WORKERS + 1 processes\n";
        return 2;
    }
    TProblemData data{};
    ReadData(argv[1], data);

    std::vector<TSol> pool;
    unsigned long long init_evaluations = 0;
    WorkerStats local{};
    if (rank == 0) {
        pool = make_pool(data, options.seed, init_evaluations);
        local.best = pool.front();
        local.metrics.best_cost = local.best.ofv;
        local.metrics.time_to_best_s = 0;
    }
    // All inputs are ready. Start the coordinator clock before releasing workers,
    // even if the OS delays rank 0 while others are leaving the barrier.
    MPI_Barrier(MPI_COMM_WORLD);
    double seconds = options.seconds;
    double start = get_time_in_seconds();
    MPI_Bcast(&seconds, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        serve_pool(pool, data.n, options.workers);
    } else {
        start = get_time_in_seconds();
        local = run_worker(data, rank - 1, options.seed, start, seconds, remote_pool(data.n));
        MPI_Send(nullptr, 0, MPI_BYTE, 0, FINISHED, MPI_COMM_WORLD);
    }
    double elapsed = get_time_in_seconds() - start;

    // Search is over. Reductions and solution verification are outside the budget.
    Metrics total{};
    long long counts[] = {local.metrics.evaluations, local.metrics.pool_queries,
                          local.metrics.pool_updates};
    long long sums[3]{};
    MPI_Reduce(counts, sums, 3, MPI_LONG_LONG_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local.metrics.pool_worker_s, &total.pool_worker_s, 1, MPI_DOUBLE,
               MPI_SUM, 0, MPI_COMM_WORLD);

    // Include the coordinator's initial best (found at t=0); break cost ties by time.
    double candidate[] = {local.metrics.best_cost, local.metrics.time_to_best_s};
    std::vector<double> candidates(rank == 0 ? 2 * size : 0);
    MPI_Gather(candidate, 2, MPI_DOUBLE, candidates.data(), 2, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int winner = 0;
    if (rank == 0) {
        for (int r = 1; r < size; ++r) {
            if (std::tie(candidates[2*r], candidates[2*r+1]) <
                std::tie(candidates[2*winner], candidates[2*winner+1])) winner = r;
        }
    }
    MPI_Bcast(&winner, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        total.evaluations = sums[0];
        total.pool_queries = sums[1];
        total.pool_updates = sums[2];
        total.best_cost = candidates[2 * winner];
        total.time_to_best_s = candidates[2 * winner + 1];
        if (winner != 0) {
            MPI_Recv(local.best.rk.data(), data.n, MPI_DOUBLE, winner, WINNING_KEYS,
                     MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            local.best.ofv = total.best_cost;
        }
        auto valid = validate_solution(data, local.best);
        print_result(total, elapsed, valid.feasible, valid.reconstructed_cost, init_evaluations,
                     local.best.rk);
        if (!valid.cost_matches) return 1;
    } else if (rank == winner) {
        MPI_Send(local.best.rk.data(), data.n, MPI_DOUBLE, 0, WINNING_KEYS, MPI_COMM_WORLD);
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int result = 1;
    try {
        result = run(argc, argv, rank, size);
    } catch (const std::exception& e) {
        std::cerr << "Rank " << rank << ": " << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return result;
}
