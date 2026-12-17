import csv
import hashlib
import subprocess

COUNT = 10
ITERATIONS = 1000

records = [
    f"synthetic-record-{i:015d}".encode("ascii")
    for i in range(COUNT)
]

def fnv1a(record):
    value = 14695981039346656037

    for byte in record:
        value = (
            (value ^ byte) * 1099511628211
        ) & 0xFFFFFFFFFFFFFFFF

    return value.to_bytes(8, "little")

for algorithm in ("fnv", "pbkdf2"):
    command = [
        "./build/sequential",
        algorithm,
        str(COUNT)
    ]

    if algorithm == "fnv":
        outputs = [fnv1a(record) for record in records]
    else:
        command.append(str(ITERATIONS))

        outputs = [
            hashlib.pbkdf2_hmac(
                "sha256",
                record,
                b"hpc-synthetic-salt",
                ITERATIONS,
                32
            )
            for record in records
        ]

    expected = hashlib.sha256(b"".join(outputs)).hexdigest()

    actual = next(csv.DictReader(
        subprocess.check_output(
            command, text=True
        ).splitlines()
    ))["checksum"]

    if expected != actual:
        raise SystemExit(
            f"FAIL {algorithm}: expected {expected}, got {actual}"
        )

    print(f"PASS {algorithm}: {actual}")
