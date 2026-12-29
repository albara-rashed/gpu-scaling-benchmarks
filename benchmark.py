"""Compare measured throughput at fixed work. No GPU required."""
import argparse
import csv
import math
import sys
from pathlib import Path


def compare(n, total, ref_n, ref_total):
    if not all(math.isfinite(x) and x > 0 for x in (n, total, ref_n, ref_total)):
        raise ValueError("Counts and rates must be finite and positive")
    retained = total / ref_total
    return retained, 1 / retained - 1, 1 - n / (ref_n * retained)


def analyze(path, per_gpu):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        label, *header = next(rows)
        counts = list(map(int, header))
        if label != "case" or len(counts) < 2 or sorted(set(counts)) != counts or counts[0] <= 0:
            raise ValueError("Expected case and increasing positive GPU counts")
        for name, *values in rows:
            if len(values) != len(counts) or not name:
                raise ValueError("Missing case or throughput")
            rates = [float(v) * (n if per_gpu else 1) for n, v in zip(counts, values)]
            for n, rate in zip(counts[:-1], rates[:-1]):
                ratios = compare(n, rate, counts[-1], rates[-1])
                yield [name, n, counts[-1], *(round(x * 100, 2) for x in ratios)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--rates", choices=["total", "per-gpu"], required=True)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["case", "gpus", "reference", "throughput_pct", "extra_time_pct", "gpu_time_saved_pct"])
    writer.writerows(analyze(args.csv, args.rates == "per-gpu"))
