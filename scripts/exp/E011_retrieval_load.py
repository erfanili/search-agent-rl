#!/usr/bin/env python
"""E011 Part C attempt 2: GPU-7 memory of the retrieval servers at idle and under load.

  python3 scripts/exp/E011_retrieval_load.py --ports 8000 8001 --out $DATA_ROOT/logs/E011/partC2/retrieval_mem.json

Idle: nvidia-smi per-process memory of each server (process whose command line has "retrieval_server.py ... --port <p>")
  after it answers /health. Load: for each port, 16 threads x 8 requests x 64 queries plus 2 requests x 512 queries
  (split by the server into forwards of at most --max-encode-batch), both ports at once; per-process memory sampled
  every 0.5 s; reported as the max. Queries are synthetic strings of 6-20 words (question-like length).
"""
import argparse, json, random, subprocess, threading, time, urllib.request


def pid_of(port):
    out = subprocess.run(["pgrep", "-u", subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip(), "-f",
                          f"retrieval_server.py .*--port {port}$"], capture_output=True, text=True).stdout.split()
    return [int(x) for x in out]


def gpu_mem():  # pid -> (gpu index, MiB)
    uu = dict(l.split(", ") for l in subprocess.run(["nvidia-smi", "--query-gpu=uuid,index", "--format=csv,noheader"],
                                                     capture_output=True, text=True).stdout.strip().splitlines())
    out = {}
    for l in subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True).stdout.strip().splitlines():
        u, pid, m = [x.strip() for x in l.split(",")]
        out[int(pid)] = (int(uu[u]), int(m))
    return out


def post(port, queries):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/retrieve", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"queries": queries, "topk": 3, "return_scores": False}).encode())
    with urllib.request.urlopen(req, timeout=600) as r:
        assert r.status == 200


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ports", nargs="+", type=int, default=[8000, 8001])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rng = random.Random(0)
    words = "who what when where which city river film album country born founded capital president band novel war team".split()
    q = lambda: " ".join(rng.choice(words) for _ in range(rng.randint(6, 20)))
    pids = {port: pid_of(port) for port in a.ports}
    m0 = gpu_mem()
    idle = {port: [m0.get(x) for x in pids[port]] for port in a.ports}
    peak = {port: 0 for port in a.ports}
    stop = [False]

    def sampler():
        while not stop[0]:
            m = gpu_mem()
            for port in a.ports:
                peak[port] = max([peak[port]] + [m[x][1] for x in pids[port] if x in m])
            time.sleep(0.5)

    th = threading.Thread(target=sampler); th.start()
    t0 = time.time()
    jobs = []
    for port in a.ports:
        jobs += [threading.Thread(target=lambda port=port: [post(port, [q() for _ in range(64)]) for _ in range(8)]) for _ in range(16)]
        jobs += [threading.Thread(target=lambda port=port: post(port, [q() for _ in range(512)])) for _ in range(2)]
    for j in jobs:
        j.start()
    for j in jobs:
        j.join()
    time.sleep(1.5)
    stop[0] = True; th.join()
    res = {"pids": pids, "idle_gpu_mib": {p_: [x[1] if x else None for x in v] for p_, v in idle.items()},
           "idle_gpu_index": {p_: [x[0] if x else None for x in v] for p_, v in idle.items()},
           "load_peak_gpu_mib": peak, "load_wall_s": round(time.time() - t0, 1),
           "load": "per port: 16 threads x 8 requests x 64 queries + 2 requests x 512 queries, ports concurrently"}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
