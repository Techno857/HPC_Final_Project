import csv
import subprocess

COUNTS = [257, 100003, 1000000]
BLOCK_SIZES = [128, 256, 512]

def run(command):
    output = subprocess.check_output(command, text=True)
    return next(csv.DictReader(output.splitlines()))

for count in COUNTS:
    baseline = run([
        "./build/sequential",
        "fnv",
        str(count)
    ])

    for block in BLOCK_SIZES:
        for mode in ("e2e", "kernel"):
            result = run([
                "./build/cuda",
                "fnv",
                str(count),
                str(block),
                mode
            ])

            if result["checksum"] != baseline["checksum"]:
                raise SystemExit(
                    f"FAIL: records={count}, "
                    f"block={block}, mode={mode}"
                )

            print(
                f"PASS: records={count:7d}, "
                f"block={block:3d}, mode={mode}"
            )

print("\nAll CUDA validation tests passed.")
