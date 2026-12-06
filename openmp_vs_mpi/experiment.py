"""Campanha sequencial de BRKGAs cooperativos. Requer Open MPI e Matplotlib."""
import argparse
import csv
import json
import math
import os
import platform
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
INSTANCES = HERE.parent / "instances"
METHODS = ("openmp", "mpi")
MEASURED = ("evaluations", "init_evaluations", "total_evaluations", "elapsed_s", "best_cost", "reconstructed_cost",
            "time_to_best_s", "pool_queries", "pool_updates", "pool_worker_s")
DERIVED = ("throughput", "speedup", "efficiency_workers", "efficiency_resources")
METRICS = MEASURED + DERIVED + ("command_wall_s",)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instances", nargs="+", default=["100_5_v2.txt", "300_5_v2.txt"])
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 6, 7, 8])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026, help="Semente da primeira repetição")
    parser.add_argument("--output", type=Path, help="Diretório vazio para os resultados")
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.repetitions < 1 or min(args.workers) < 1:
        parser.error("Tempo, repetições e trabalhadores devem ser positivos.")
    if args.seed < 0 or args.seed + args.repetitions - 1 > 2**32 - 1:
        parser.error("Sementes devem caber em um inteiro de 32 bits sem sinal.")
    args.workers = sorted(set(args.workers))
    # Um nome simples resolve para instances/. Também aceitamos caminhos explícitos.
    args.instances = [(Path(i) if Path(i).is_file() else INSTANCES / i).resolve() for i in args.instances]
    for path in args.instances:
        if not path.is_file():
            parser.error(f"Instância ausente: {path}")
    if len({p.name for p in args.instances}) != len(args.instances):
        parser.error("Escolha instâncias com nomes distintos.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    args.output = args.output or HERE / "results" / stamp
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error(f"O destino já contém arquivos: {args.output}")
    return args


def machine():
    cpus = sorted(os.sched_getaffinity(0))
    quota = None
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.exists():
        allowance, period = limit.read_text().split()
        if allowance != "max":
            quota = int(allowance) / int(period)
    model = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                  if line.startswith("model name")), platform.machine())
    return dict(host=platform.node(), system=platform.platform(), model=model,
                allowed_cpu_ids=cpus, cpu_quota=quota,
                cpu_budget=min(len(cpus), quota) if quota is not None else len(cpus))


def execute(method, instance, workers, seconds, seed):
    binary = HERE / "bin" / method
    cmd = [str(binary), str(instance), str(workers), str(seconds), str(seed)]
    if method == "mpi":
        # A opção permite testar nove ranks no i7 de oito núcleos.
        cmd = ["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(workers + 1)] + cmd
    start = time.monotonic()
    run = subprocess.run(cmd, cwd=HERE, env={**os.environ, "OMP_DYNAMIC": "FALSE", "OMP_PROC_BIND": "FALSE"},
                         text=True, stdout=subprocess.PIPE, check=True, timeout=seconds + 120)
    command_wall_s = time.monotonic() - start
    sample = json.loads(run.stdout)
    row = {metric: sample[metric] for metric in MEASURED}
    if not all(math.isfinite(value) for value in row.values()):
        raise ValueError(f"Métrica não finita em {cmd}: {row}")
    if row["elapsed_s"] <= 0 or row["evaluations"] <= 0:
        raise ValueError(f"Execução sem janela medida ou avaliações: {row}")
    if row["total_evaluations"] != row["init_evaluations"] + row["evaluations"]:
        raise ValueError(f"Total de avaliações inconsistente: {row}")
    if not math.isclose(row["best_cost"], row["reconstructed_cost"], rel_tol=1e-8, abs_tol=1e-6):
        raise ValueError(f"Custo reconstruído difere do reportado: {row}")
    row.update(winning_keys=json.dumps(sample["winning_keys"], separators=(",", ":")),
               command_wall_s=command_wall_s, feasible=sample["feasible"],
               throughput=row["evaluations"] / row["elapsed_s"])
    return row


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["instance"], row["implementation"], row["workers"]].append(row)
    aggregated = []
    for group in groups.values():
        first = group[0]
        result = {k: first[k] for k in ("instance", "implementation", "workers", "resources",
                                        "cpu_budget", "oversubscribed", "budget_s")}
        result.update(repetitions=len(group), feasible_runs=sum(row["feasible"] for row in group))
        for metric in METRICS:
            values = [row[metric] for row in group if row[metric] is not None]
            result[f"{metric}_mean"] = statistics.mean(values) if values else None
            result[f"{metric}_sd"] = statistics.stdev(values) if len(values) > 1 else None
        aggregated.append(result)
    return aggregated


def write_resource_comparison(stats, args):
    if 7 not in args.workers or 8 not in args.workers:
        return
    rates = {(row["instance"], row["implementation"], row["workers"]): row["throughput_mean"]
             for row in stats}
    with (args.output / "resource_comparison.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["instance", "openmp8_mean_evals_per_s", "mpi7_mean_evals_per_s",
                         "mpi8_mean_evals_per_s", "mpi7_over_openmp8", "mpi8_over_openmp8"])
        for path in args.instances:
            omp8 = rates[path.name, "openmp", 8]
            mpi7 = rates[path.name, "mpi", 7]
            mpi8 = rates[path.name, "mpi", 8]
            writer.writerow([path.name, omp8, mpi7, mpi8, mpi7 / omp8, mpi8 / omp8])


def plots(stats, args):
    charts = [
        ("throughput", "Vazão", "Avaliações por segundo"),
        ("speedup", "Speedup de vazão", "Vazão relativa a 1 BRKGA"),
        ("efficiency_workers", "Eficiência paralela", "Speedup / recursos"),
        ("best_cost", "Qualidade da solução", "Melhor custo (menor é melhor)"),
        ("pool_worker_s", "Tempo acumulado no pool", "Segundos somados entre trabalhadores"),
    ]
    for metric, title, ylabel in charts:
        fig, panels = plt.subplots(1, len(args.instances), figsize=(5.2 * len(args.instances), 4),
                                   squeeze=False, constrained_layout=True)
        for ax, instance in zip(panels[0], args.instances):
            for method in METHODS:
                subset = sorted((r for r in stats if r["implementation"] == method and
                                 r["instance"] == instance.name), key=lambda r: r["workers"])
                lines = [(metric, "OpenMP" if method == "openmp" else "MPI", "-")]
                if metric == "efficiency_workers" and method == "mpi":
                    lines = [(metric, "MPI · trabalhadores", "-"),
                             ("efficiency_resources", "MPI · todos os ranks", "--")]
                for field, label, style in lines:
                    data = [r for r in subset if r[field + "_mean"] is not None]
                    if not data:
                        continue
                    deviations = [r[field + "_sd"] for r in data] if args.repetitions > 1 else None
                    ax.errorbar([r["workers"] for r in data], [r[field + "_mean"] for r in data],
                                yerr=deviations, fmt="o" + style, capsize=3, label=label)
            ax.set(title=instance.name, xlabel="BRKGAs", ylabel=ylabel, xticks=args.workers)
            ax.grid(alpha=0.2)
            if ax.lines:
                ax.legend()
        caption = "média ± desvio padrão amostral" if args.repetitions > 1 else "uma repetição"
        fig.suptitle(f"{title} ({caption})")
        fig.savefig(args.output / f"{metric}.png", dpi=140)
        plt.close(fig)


def main():
    args = options()
    for method in METHODS:
        if not (HERE / "bin" / method).is_file():
            raise SystemExit("Compile as duas versões com build.sh antes da campanha.")
    hw = machine()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = dict(machine=hw, instances=[str(p) for p in args.instances], workers=args.workers,
                    seconds=args.seconds, repetitions=args.repetitions, first_seed=args.seed,
                    mpi_version=subprocess.check_output(["mpirun", "--version"], text=True).splitlines()[0])
    with (args.output / "machine.json").open("x") as file:
        file.write(json.dumps(metadata, indent=2) + "\n")
    rows = []
    # Repetições pareadas por semente. Alternar a ordem reduz o viés de executar sempre MPI por último.
    with (args.output / "individual.csv").open("w", newline="") as file:
        writer = None
        for instance in args.instances:
            for rep in range(args.repetitions):
                seed = args.seed + rep
                baselines = {}
                for index, workers in enumerate(args.workers):
                    for method in (METHODS if (index + rep) % 2 == 0 else reversed(METHODS)):
                        print(f"{instance.name} · {method} · {workers} BRKGAs · repetição {rep + 1}", flush=True)
                        sample = execute(method, instance, workers, args.seconds, seed)
                        resources = workers + int(method == "mpi")
                        if workers == 1:
                            baselines[method] = sample["throughput"]
                        speedup = sample["throughput"] / baselines[method] if method in baselines else None
                        row = dict(instance=instance.name, implementation=method, workers=workers,
                                   resources=resources, cpu_budget=hw["cpu_budget"],
                                   oversubscribed=resources > hw["cpu_budget"], repetition=rep + 1,
                                   seed=seed, budget_s=args.seconds, **sample, speedup=speedup,
                                   efficiency_workers=speedup / workers if speedup is not None else None,
                                   efficiency_resources=speedup / resources if speedup is not None else None)
                        rows.append(row)
                        if writer is None:
                            writer = csv.DictWriter(file, fieldnames=row.keys(), lineterminator="\n")
                            writer.writeheader()
                        writer.writerow(row)
                        file.flush()
    stats = aggregate(rows)
    with (args.output / "aggregate.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=stats[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats)
    write_resource_comparison(stats, args)
    plots(stats, args)
    print(f"{len(rows)} execuções salvas em {args.output}")


if __name__ == "__main__":
    main()
