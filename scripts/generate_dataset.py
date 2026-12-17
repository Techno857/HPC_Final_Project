from pathlib import Path

NUM_RECORDS = 1_000_000
RECORD_LENGTH = 32

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "synthetic.txt"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="ascii", newline="\n") as file:
    for i in range(NUM_RECORDS):
        record = f"synthetic-record-{i:015d}"
        assert len(record) == RECORD_LENGTH
        file.write(record + "\n")

print("Dataset generated successfully.")
print(f"Records: {NUM_RECORDS:,}")
print(f"Record length: {RECORD_LENGTH} bytes")
print(f"File size: {OUTPUT.stat().st_size:,} bytes")
print(f"Output: {OUTPUT}")
