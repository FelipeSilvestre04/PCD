#pragma once

#include "Pool.h"

// Legacy OpenMP entry points for the original RKO executables.
void CreatePoolSolutions(const TProblemData& data, int sizePool) {
    #pragma omp critical
    {
        if (pool.size() != static_cast<size_t>(sizePool)) pool.resize(sizePool);
        initialize_pool(pool, data, Decoder);
    }
}

void UpdatePoolSolutions(TSol s, const char* mh, int debug) {
    #pragma omp critical
    {
        if (debug && s.ofv < pool.front().ofv) {
            printf("\nBest solution: %.10lf (Thread: %d - MH: %s)", s.ofv, omp_get_thread_num(), mh);
        }
        s.best_time = get_time_in_seconds();
        strcpy(s.nameMH, mh);
        insert_pool(pool, s);
    }
}

int PoolSize() {
    return static_cast<int>(pool.size());
}

void GetPoolSolutions(int first, int second, TSol &one, TSol &two) {
    #pragma omp critical
    {
        one = pool[first];
        two = pool[second];
    }
}
