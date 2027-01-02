"""Measure /predict latency of an already running server.

Example:
    python scripts/measure_latency.py --image /tmp/red.png --warmup 20 -n 200
"""

import argparse
import math
import statistics
import sys
import time

import httpx


def percentile(sorted_values: list[float], pct: float) -> float:
    """Return the nearest-rank percentile of an already sorted list."""
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def main() -> None:
    """Send sequential requests and print latency percentiles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--image", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("-n", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    with open(args.image, "rb") as handle:
        payload = handle.read()
    files = {"file": ("image.png", payload, "image/png")}
    form = {"top_k": str(args.top_k)}

    with httpx.Client(base_url=args.url, timeout=30) as client:

        def one_request() -> float:
            start = time.perf_counter()
            response = client.post("/predict", files=files, data=form)
            elapsed_ms = (time.perf_counter() - start) * 1000
            if response.status_code != 200:
                sys.exit(f"unexpected status {response.status_code}: {response.text[:200]}")
            return elapsed_ms

        for _ in range(args.warmup):
            one_request()
        samples = sorted(one_request() for _ in range(args.n))

    print(
        f"n={args.n} warmup={args.warmup} "
        f"p50={percentile(samples, 50):.1f} ms "
        f"p95={percentile(samples, 95):.1f} ms "
        f"mean={statistics.fmean(samples):.1f} ms "
        f"min={samples[0]:.1f} max={samples[-1]:.1f}"
    )


if __name__ == "__main__":
    main()
