import csv
import subprocess

THREADS = [1, 2, 4, 8, 16, 28]
COUNT = 257
ITERATIONS = 1000

def run(command):
    output = subprocess.check_output(command, text=True)
    return next(csv.DictReader(output.splitlines()))

for algorithm in ("fnv", "pbkdf2"):
    print(f"\n===== {algorithm.upper()} =====")

    extra = [] if algorithm == "fnv" else [str(ITERATIONS)]

    baseline = run([
        "./build/sequential",
        algorithm,
        str(COUNT),
        *extra
    ])

    for threads in THREADS:
        result = run([
            "./build/openmp",
            algorithm,
            str(COUNT),
            str(threads),
            *extra
        ])

        if result["checksum"] != baseline["checksum"]:
            raise SystemExit(
                f"FAIL {algorithm}: {threads} threads"
            )

        if int(result["workers"]) != threads:
            raise SystemExit(
                f"FAIL: Requested {threads} threads, "
                f"received {result['workers']}"
            )

        print(f"PASS {algorithm}: {threads:2d} threads")

print("\nAll OpenMP validation tests passed.")
