"""Measure the live loopback API with one warmup and three or more timed calls."""
import argparse
import http.client
import json
import os
from statistics import median
from time import perf_counter

from kimodo_api.auth import read_token
from tests.check_generation import cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=int(os.getenv("KIMODO_PORT", "18682")))
    parser.add_argument("--seconds", type=int, default=3, choices=range(1, 11))
    parser.add_argument("--steps", type=int, default=30, choices=range(2, 101))
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if not 3 <= args.repeat <= 100:
        parser.error("Choose 3 to 100 measured calls per case")
    token = read_token()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    def request(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=900)
        try:
            start = perf_counter()
            conn.request("POST" if body else "GET", path, body, headers)
            response = conn.getresponse()
            data = response.read()
            if response.status != 200:
                raise RuntimeError(f"HTTP {response.status}")
            return data, round((perf_counter() - start) * 1000, 2)
        finally:
            conn.close()

    info = json.loads(request("/health")[0])
    if info["queue"]["running"] or info["queue"]["queued"]:
        parser.error("Use an idle service for this benchmark")
    print(json.dumps({"before": info, "steps": args.steps, "seconds": args.seconds, "seed": 42}), flush=True)
    for title, payload in cases(args.seconds, args.steps).items():
        times = []
        for _ in range(args.repeat + 1):
            motion, elapsed = request("/generate?format=bvh", json.dumps(payload).encode())
            if not motion.startswith(b"HIERARCHY") or b"MOTION" not in motion:
                raise ValueError("Unexpected BVH response")
            times.append(elapsed)
        print(json.dumps({
            "case": title, "warmup_ms": times[0], "samples_ms": times[1:],
            "median_ms": median(times[1:]), "bytes": len(motion),
        }), flush=True)


if __name__ == "__main__":
    main()
