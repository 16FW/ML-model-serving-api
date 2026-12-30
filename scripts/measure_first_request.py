"""Measure first-request latency after a server start and compare it with steady state.

Each run starts a fresh server, sends one request as soon as /health is healthy,
then sends more requests of the same image. Results are printed as a table.
"""

import io
import statistics
import subprocess
import sys
import time

import httpx
from PIL import Image

PORT = 8765
URL = f"http://127.0.0.1:{PORT}"
RUNS = 5
STEADY_REQUESTS = 100
EARLY_REQUESTS = 5


def image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def wait_until_healthy(client: httpx.Client, proc: subprocess.Popen, started: float) -> float:
    while time.perf_counter() - started < 60:
        if proc.poll() is not None:
            raise SystemExit("server exited before it became healthy")
        try:
            if client.get(f"{URL}/health").status_code == 200:
                return time.perf_counter() - started
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    raise SystemExit("server did not become healthy within 60 s")


def timed_predict(client: httpx.Client, data: bytes) -> float:
    begin = time.perf_counter()
    response = client.post(
        f"{URL}/predict", files={"file": ("red.png", data, "image/png")}, data={"top_k": "5"}
    )
    elapsed = (time.perf_counter() - begin) * 1000
    if response.status_code != 200:
        raise SystemExit(f"unexpected status {response.status_code}: {response.text[:200]}")
    return elapsed


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def one_run(data: bytes) -> dict:
    command = [
        sys.executable, "-m", "uvicorn", "src.main:app",
        "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning",
    ]  # fmt: skip
    started = time.perf_counter()
    proc = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with httpx.Client(timeout=30) as client:
            startup = wait_until_healthy(client, proc, started)
            early = [timed_predict(client, data) for _ in range(EARLY_REQUESTS)]
            steady = [timed_predict(client, data) for _ in range(STEADY_REQUESTS)]
    finally:
        proc.terminate()
        proc.wait(timeout=15)
    return {"startup": startup, "early": early, "steady": steady}


def main() -> None:
    data = image_bytes()
    results = []
    print(f"{'run':>3} {'startup_s':>9} {'req1_ms':>8} {'req2':>7} {'req3':>7} "
          f"{'req4':>7} {'req5':>7} {'p50':>7} {'p95':>7} {'req1/p50':>9}")  # fmt: skip
    for number in range(1, RUNS + 1):
        result = one_run(data)
        results.append(result)
        p50 = statistics.median(result["steady"])
        p95 = percentile(result["steady"], 0.95)
        early = result["early"]
        print(f"{number:>3} {result['startup']:>9.2f} {early[0]:>8.1f} {early[1]:>7.1f} "
              f"{early[2]:>7.1f} {early[3]:>7.1f} {early[4]:>7.1f} {p50:>7.1f} {p95:>7.1f} "
              f"{early[0] / p50:>9.1f}")  # fmt: skip
    firsts = [r["early"][0] for r in results]
    steady_all = [value for r in results for value in r["steady"]]
    print()
    print(f"first request : median {statistics.median(firsts):.1f} ms, max {max(firsts):.1f} ms")
    print(f"steady (n={len(steady_all)}): p50 {statistics.median(steady_all):.1f} ms, "
          f"p95 {percentile(steady_all, 0.95):.1f} ms")  # fmt: skip


if __name__ == "__main__":
    main()
