"""Measure the first HTTP request after docker run -d. Wait for TCP forwarding only. Never retry HTTP."""
import os
import subprocess
import sys
import time
from http.client import HTTPConnection

from check import BASE, call, verify

port = int(os.getenv("TEST_PORT", "8080"))
paths = ["/v2/health/ready", BASE, BASE + "/infer"]
body = {"inputs": [{"name": "input", "datatype": "FP32", "shape": [1, 4],
                    "data": [-1, 1, -1.3, -1.3]}]}

for path in paths:
    start = time.monotonic()
    cid = subprocess.check_output([
        "docker", "run", "--rm", "-d", "--memory=1g", "-p",
        f"127.0.0.1:{port}:8080", sys.argv[1]], text=True).strip()
    launched = time.monotonic()
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        refusals = 0
        while True:
            try:
                conn.connect()
                break
            except ConnectionRefusedError:
                refusals += 1
                if time.monotonic() - launched > 1:
                    raise
                time.sleep(0.01)
        connected = time.monotonic()
        result = call(conn, path, body if path.endswith("infer") else None)
        done = time.monotonic()
        print(path, f"TCP refusals: {refusals}, TCP {connected-launched:.3f}s, HTTP {done-launched:.3f}s, "
              f"including Docker {done-start:.3f}s", flush=True)
        if path.endswith("infer"):
            verify(result, call(conn, BASE))
        elif path == BASE:
            assert result["inputs"][0]["shape"] == [1, 4]
        else:
            assert result["ready"]
    except Exception:
        subprocess.run(["docker", "logs", cid])
        raise
    finally:
        conn.close()
        subprocess.run(["docker", "stop", cid], check=True)
