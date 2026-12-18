import argparse
import math
import os
import resource
import sys
import time

import torch
from torchvision import models


def percentile(values, q):
    ordered = sorted(values)
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[max(rank - 1, 0)]


def peak_rss_mb():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return peak / 1024 / 1024
    return peak / 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50")
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    weights = models.get_model_weights(args.model).DEFAULT

    start = time.perf_counter()
    state = weights.get_state_dict(progress=True)
    fetch_s = time.perf_counter() - start

    start = time.perf_counter()
    model = models.get_model(args.model, weights=None)
    model.load_state_dict(state)
    model.eval()
    load_s = time.perf_counter() - start
    del state

    x = torch.randn(1, 3, 224, 224)
    latencies_ms = []
    with torch.inference_mode():
        for _ in range(args.runs):
            start = time.perf_counter()
            model(x)
            latencies_ms.append((time.perf_counter() - start) * 1000)

    first_ms = latencies_ms[0]
    rest = latencies_ms[1:]

    print(f"model            : {args.model}")
    print(f"cpu count        : {os.cpu_count()}")
    print(f"torch threads    : {torch.get_num_threads()}")
    print(f"weights fetch    : {fetch_s:.2f} s")
    print(f"model load       : {load_s:.2f} s")
    print(f"first inference  : {first_ms:.1f} ms")
    print(f"after first p50  : {percentile(rest, 50):.1f} ms")
    print(f"after first p95  : {percentile(rest, 95):.1f} ms")
    print(f"max / min        : {max(rest):.1f} / {min(rest):.1f} ms")
    print(f"peak memory      : {peak_rss_mb():.0f} MB")


if __name__ == "__main__":
    main()
