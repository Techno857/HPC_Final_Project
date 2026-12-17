import csv
import math
import random
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

REPETITIONS = 5
SEED = 5019

THREADS = [1, 2, 4, 8, 16, 28]
BLOCKS = [128, 256, 512]
FNV_COUNTS = [10000, 100000, 1000000]
PBKDF2_ITERATIONS = [1000, 10000, 100000]

# Configuration:
# algorithm, backend, workers, records, iterations

configs = []

for count in FNV_COUNTS:
    configs.append(("fnv", "sequential", 1, count, 1))

    for threads in THREADS:
        configs.append(("fnv", "openmp", threads, count, 1))

    for block in BLOCKS:
        for backend in ("cuda_e2e", "cuda_kernel"):
            configs.append(("fnv", backend, block, count, 1))

for iterations in PBKDF2_ITERATIONS:
    configs.append(
        ("pbkdf2", "sequential", 1, 1000, iterations)
    )

    for threads in THREADS:
        configs.append(
            ("pbkdf2", "openmp", threads, 1000, iterations)
        )


def run(config):
    algorithm, backend, workers, count, iterations = config

    if backend == "sequential":
        command = [
            "./build/sequential",
            algorithm,
            str(count)
        ]

    elif backend == "openmp":
        command = [
            "./build/openmp",
            algorithm,
            str(count),
            str(workers)
        ]

    else:
        mode = "e2e" if backend == "cuda_e2e" else "kernel"

        command = [
            "./build/cuda",
            algorithm,
            str(count),
            str(workers),
            mode
        ]

    if algorithm == "pbkdf2":
        command.append(str(iterations))

    output = subprocess.check_output(
        command,
        cwd=ROOT,
        text=True
    )

    rows = list(csv.DictReader(output.splitlines()))

    if len(rows) != 1:
        raise RuntimeError("Unexpected benchmark output")

    row = rows[0]

    actual_config = (
        row["algorithm"],
        row["backend"],
        int(row["workers"]),
        int(row["records"]),
        int(row["iterations"])
    )

    if actual_config != config:
        raise RuntimeError(
            f"Configuration mismatch: {config}"
        )

    seconds = float(row["seconds"])

    if not math.isfinite(seconds) or seconds <= 0:
        raise RuntimeError("Invalid execution time")

    return row


# Establish reference checksums before measured trials.

print("Generating reference checksums...", flush=True)

references = {}

for config in configs:
    algorithm, backend, workers, count, iterations = config

    if backend == "sequential":
        row = run(config)
        references[(algorithm, count, iterations)] = row["checksum"]

print(f"Reference workloads: {len(references)}")
print(f"Configurations: {len(configs)}")
print(f"Repetitions: {REPETITIONS}")
print(f"Total trials: {len(configs) * REPETITIONS}")

raw_fields = [
    "trial",
    "execution_order",
    "algorithm",
    "backend",
    "workers",
    "records",
    "iterations",
    "seconds",
    "records_per_second",
    "checksum"
]

groups = defaultdict(list)
rng = random.Random(SEED)

total = len(configs) * REPETITIONS
completed = 0

# Run all configurations once per trial,
# randomizing their order independently.

with (RESULTS / "raw.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=raw_fields)
    writer.writeheader()

    for trial in range(1, REPETITIONS + 1):
        order = configs.copy()
        rng.shuffle(order)

        for config in order:
            row = run(config)

            algorithm, backend, workers, count, iterations = config
            reference = references[(algorithm, count, iterations)]

            if row["checksum"] != reference:
                raise RuntimeError(
                    f"Checksum mismatch: {config}"
                )

            completed += 1

            row["trial"] = trial
            row["execution_order"] = completed

            writer.writerow(row)
            file.flush()

            groups[config].append(float(row["seconds"]))

            if completed % 10 == 0 or completed == total:
                print(
                    f"[{completed:3d}/{total}] "
                    f"{algorithm} {backend} "
                    f"workers={workers} records={count} "
                    f"iterations={iterations}",
                    flush=True
                )

# Calculate median sequential baselines.

baselines = {}

for config, times in groups.items():
    algorithm, backend, workers, count, iterations = config

    if backend == "sequential":
        baselines[(algorithm, count, iterations)] = (
            statistics.median(times)
        )

summary_fields = [
    "algorithm",
    "backend",
    "workers",
    "records",
    "iterations",
    "repetitions",
    "median_seconds",
    "mean_seconds",
    "stddev_seconds",
    "min_seconds",
    "max_seconds",
    "cv_percent",
    "throughput",
    "speedup",
    "efficiency_percent",
    "checksum"
]

with (RESULTS / "summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=summary_fields)
    writer.writeheader()

    for config in configs:
        times = groups[config]

        algorithm, backend, workers, count, iterations = config

        median = statistics.median(times)
        mean = statistics.mean(times)
        stddev = statistics.stdev(times)

        baseline = baselines[(algorithm, count, iterations)]
        speedup = baseline / median

        efficiency = (
            speedup / workers * 100
            if backend in ("sequential", "openmp")
            else ""
        )

        writer.writerow({
            "algorithm": algorithm,
            "backend": backend,
            "workers": workers,
            "records": count,
            "iterations": iterations,
            "repetitions": len(times),
            "median_seconds": median,
            "mean_seconds": mean,
            "stddev_seconds": stddev,
            "min_seconds": min(times),
            "max_seconds": max(times),
            "cv_percent": stddev / mean * 100,
            "throughput": count / median,
            "speedup": speedup,
            "efficiency_percent": efficiency,
            "checksum": references[(algorithm, count, iterations)]
        })

print("\n===== EXPERIMENTS COMPLETE =====")
print(f"Measured trials: {completed}")
print(f"Unique configurations: {len(configs)}")
print(f"Successful checksum comparisons: {completed}")
print(f"Raw results: {RESULTS / 'raw.csv'}")
print(f"Summary: {RESULTS / 'summary.csv'}")
