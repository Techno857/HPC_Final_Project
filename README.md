# Parallel Password-Hash Benchmarking in a Controlled Environment

## Author

Angel Feliciano

University of Puerto Rico at Mayaguez

CIIC 5019 - High-Performance Computing

December 2026

## Overview

This project evaluates the performance and scalability of
sequential CPU, OpenMP CPU, and CUDA GPU implementations
using deterministic synthetic data.

Two computational workloads are studied:

- FNV-1a: a lightweight, non-cryptographic hash function.
- PBKDF2-HMAC-SHA256: a computationally intensive
  password-based key derivation function.

The project exclusively uses synthetic records. It does
not recover credentials or process real passwords.

## Experimental Environment

- CPU: Intel Core i7-14700K
- Logical processors: 28
- GPU: NVIDIA GeForce RTX 5070 Ti, 16 GB
- Environment: Ubuntu 26.04.1 LTS under WSL2
- GCC/G++: 15.2.0
- CUDA: 13.5
- OpenSSL: 3.5.5
- Python: 3.14.4

Additional environment information is available in
results/machine.txt.

## Dependencies

A CUDA-compatible NVIDIA GPU and CUDA Toolkit are required
for the GPU implementation.

Install the remaining Ubuntu dependencies:

```bash
sudo apt update
sudo apt install -y build-essential libssl-dev pkgconf \
    python3-pip python3-venv
```

Configure CUDA and the Python environment:

```bash
export PATH=/usr/local/cuda/bin:$PATH
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Dataset

Generate the deterministic synthetic dataset:

```bash
python3 scripts/generate_dataset.py
sha256sum data/synthetic.txt
```

The dataset contains 1,000,000 fixed-length records,
each containing 32 ASCII characters.

Expected SHA-256 checksum:

eff6de147714eb8529ae30a1a43af804035f7663dd57ff0aaa1db1ea0c148d94

## Build

```bash
make
```

The three executables are placed inside build/.

## Correctness Validation

```bash
python3 scripts/validate_sequential.py
python3 scripts/validate_openmp.py
python3 scripts/validate_cuda.py
```

The original experimental environment passed all 32
correctness tests.

The validation scripts use the thread and block
configurations of the original experimental machine.

## Reproduce Experiments

```bash
python3 scripts/run_experiments.py
```

The experimental design consists of 60 configurations
with five repetitions each, producing 300 measured trials.

The script generates:

- results/raw.csv
- results/summary.csv

Running the script replaces these files with measurements
from the current machine.

## Generate Figures

```bash
python3 scripts/plot_results.py
```

Six figures are generated inside plots/.

## Evaluation Metrics

- Execution time
- Throughput
- Speedup
- CPU parallel efficiency
- Scalability
- Coefficient of variation
- Output checksum agreement

## Repository Structure

- src/: sequential, OpenMP, and CUDA implementations.
- scripts/: dataset generation, validation, experiments,
  and plotting.
- results/: benchmark measurements and environment details.
- plots/: experimental visualizations.
- Makefile: compilation instructions.
- requirements.txt: Python dependency versions.

## Limitations

The experiments were conducted on a single workstation
under WSL2. CUDA acceleration was evaluated for FNV-1a,
while PBKDF2 was evaluated using sequential CPU and OpenMP.

GPU occupancy was not directly measured. Distributed
MPI execution was outside the implemented scope.

FNV-1a is not suitable for secure password storage.
Its purpose here is to provide a lightweight comparison
workload under controlled experimental conditions.
