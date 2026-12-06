#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p bin
flags=(-std=c++20 -O3)
"${CXX:-g++}" "${flags[@]}" -fopenmp "$PWD/main_openmp.cpp" -o bin/openmp
"${MPICXX:-mpicxx}" "${flags[@]}" "$PWD/main_mpi.cpp" -o bin/mpi
