#!/usr/bin/env python
"""E011 Part C attempt 2: memory by phase, step-time split and retrieval timing for one pilot run directory.

  .venv-verl/bin/python scripts/exp/E011_partC2_summary.py $DATA_ROOT/logs/E011/partC2/<run>

Inputs (written by E011_partC2.sh): mem.csv (nvidia-smi every 1 s, GPUs 4-7), procs.csv (compute apps every 5 s),
steps.csv (arrival time of each verl "step:" line), train.log (verl per-step metrics), launch.log (errors),
../retrieval_timing_<port>.jsonl (per-request encode / search seconds).
Phase windows per step, reconstructed backwards from the step line's arrival time T with verl's timings (order in
verl 0.5.0 ray_trainer.fit: gen, reward, old_log_prob, ref, adv, update_actor): step start S = T - timing_s/step;
weight sync (+ vLLM sleep + scheduling) = [S, S + sync_est] with sync_est = gen - (slowest sample's generate time +
tool-call time); generation = [S + sync_est, S + gen]; log-prob = old_log_prob + ref; update = update_actor. Windows
are approximate (1 s sampling; the sync estimate includes vLLM sleep). Before the first step line (or on failure), the
peak per GPU up to the failure is reported, plus the phase of the first error line from its traceback.
"""
import csv, glob, json, os, re, sys
from datetime import datetime

run = sys.argv[1]
E = os.path.dirname(run.rstrip("/"))


def ts(s):
    return datetime.strptime(s.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()


M = []  # (t, gpu, mib, util)
if os.path.exists(f"{run}/mem.csv"):
    for r in csv.reader(open(f"{run}/mem.csv")):
        try:
            M.append((ts(r[0]), int(r[1]), int(r[2]), int(r[3])))
        except (ValueError, IndexError):
            pass
GPUS = sorted({g for _, g, _, _ in M})


def peaks(t0, t1):
    return {g: max([m for t, gg, m, _ in M if gg == g and t0 <= t <= t1] or [0]) for g in GPUS}


def fmt(p):
    return " / ".join(f"{p[g]:,}" for g in GPUS)


print(f"# {os.path.basename(run.rstrip('/'))}\n")
if os.path.exists(f"{run}/base_commit.txt"):
    print("```\n" + open(f"{run}/base_commit.txt").read().strip() + "\n```\n")
lines = open(f"{run}/train.log", errors="replace").read().splitlines() if os.path.exists(f"{run}/train.log") else []
launch = open(f"{run}/launch.log", errors="replace").read().splitlines() if os.path.exists(f"{run}/launch.log") else []
S = []
for l in lines:
    if "step:" in l and "timing_s/step:" in l:
        d = dict(re.findall(r"([\w/]+):([0-9.eE+-]+)", l[l.index("step:"):]))
        S.append({k: float(v) for k, v in d.items() if re.match(r"^[0-9.eE+-]+$", v)})
T = [(float(r[0]), int(r[1])) for r in csv.reader(open(f"{run}/steps.csv"))] if os.path.exists(f"{run}/steps.csv") else []
print(f"steps completed: {len(S)}; GPUs {', '.join(map(str, GPUS))} (MiB, in that order)\n")
if M:
    print(f"run peak per GPU: {fmt(peaks(0, 1e12))}\n")

if S:
    print("| step | step s | gen s | sync+sleep est. s | generation s | old_log_prob s | ref s | update_actor s |")
    print("|---|---|---|---|---|---|---|---|")
    W = []
    for i, d in enumerate(S):
        gen = d.get("timing_s/gen", 0)
        roll = d.get("timing_s/agent_loop/slowest/generate_sequences", 0) + d.get("timing_s/agent_loop/slowest/tool_calls", 0)
        sync = max(gen - roll, 0)
        print(f"| {int(d.get('step', i + 1))} | {d.get('timing_s/step', 0):.1f} | {gen:.1f} | {sync:.1f} | {gen - sync:.1f} | "
              f"{d.get('timing_s/old_log_prob', 0):.1f} | {d.get('timing_s/ref', 0):.1f} | {d.get('timing_s/update_actor', 0):.1f} |")
        if i < len(T):
            t_end = T[i][0]
            s0 = t_end - d["timing_s/step"]
            a = s0 + gen + d.get("timing_s/reward", 0)
            b = a + d.get("timing_s/old_log_prob", 0) + d.get("timing_s/ref", 0)
            c = b + d.get("timing_s/adv", 0)
            W.append((int(d.get("step", i + 1)), {"weight sync": (s0, s0 + sync), "generation": (s0 + sync, s0 + gen),
                                                  "log-prob": (a, b), "update": (c, c + d.get("timing_s/update_actor", 0))}))
    print("\nPeak MiB per GPU by phase (windows reconstructed from verl timings; approximate):\n")
    print("| step | weight sync | generation | log-prob (old + ref) | update |")
    print("|---|---|---|---|---|")
    for st, w in W:
        print(f"| {st} | " + " | ".join(fmt(peaks(*w[k])) for k in ("weight sync", "generation", "log-prob", "update")) + " |")
    mx = {k: max((max(peaks(*w[k]).values()) for _, w in W), default=0) for k in ("weight sync", "generation", "log-prob", "update")}
    print("\nmax over steps and GPUs: " + "; ".join(f"{k} {v:,}" for k, v in mx.items()))
    print("verl perf (per step, worker 0): " + "; ".join(f"step {int(d.get('step', 0))}: max_memory_allocated {d.get('perf/max_memory_allocated_gb', 0):.1f} GB, "
                                                       f"reserved {d.get('perf/max_memory_reserved_gb', 0):.1f} GB, cpu {d.get('perf/cpu_memory_used_gb', 0):.0f} GB" for d in S))

err = [i for i, l in enumerate(launch) if re.search(r"CUDA out of memory|OutOfMemoryError|CUDA Error: out of memory|Traceback \(most recent call last\)|Error:", l)]
if err:
    i = err[0]
    print("\n## First error\n")
    print("```\n" + "\n".join(re.sub(r"\x1b\[[0-9;]*m", "", l)[:300] for l in launch[max(0, i - 2): i + 40]
                                if re.search(r"File |Error|error|Traceback", l))[:6000] + "\n```")
    if M:
        t_fail = None
        p = f"{run}/launch.log"
        print(f"\npeak per GPU before the kill (whole run): {fmt(peaks(0, 1e12))}")
        # memory timeline (every 5 s, GPU 4 and GPU 7) for the last 120 s before the peak
        tp = max(M, key=lambda x: x[2])[0]
        print("\nmemory timeline (MiB; seconds from the first sample), around the peak:\n")
        t0 = M[0][0]
        print("| t (s) | " + " | ".join(f"GPU {g}" for g in GPUS) + " |")
        print("|---|" + "---|" * len(GPUS))
        for tt in range(int(tp - t0) - 60, int(tp - t0) + 6, 3):
            row = {g: [m for t, gg, m, _ in M if gg == g and abs(t - t0 - tt) < 0.6] for g in GPUS}
            if all(row.values()):
                print(f"| {tt} | " + " | ".join(f"{row[g][0]:,}" for g in GPUS) + " |")

R = []
for f in sorted(set(glob.glob(f"{E}/retrieval_timing_*.jsonl")) | set(glob.glob(os.environ.get("E011_TIMING_GLOB", "/nonexistent")))):
    port = re.search(r"_(\d{4})(?:_[a-zA-Z0-9]+)?\.jsonl", f).group(1)
    for l in open(f):
        x = json.loads(l); x["port"] = port; R.append(x)
if R and M:
    a, b = M[0][0], M[-1][0]
    Rr = [x for x in R if a <= x["t"] <= b]
    W = W if S else []
    print("\n## Retrieval during the run\n")
    for port in sorted({x["port"] for x in Rr}):
        X = [x for x in Rr if x["port"] == port]
        n = sum(x["n"] for x in X)
        print(f"port {port}: {len(X)} requests, {n} queries; mean encode {1000 * sum(x['encode_s'] for x in X) / len(X):.1f} ms, "
              f"mean search {1000 * sum(x['search_s'] for x in X) / len(X):.1f} ms per request")
    if S and W:
        print("\nRetrieval per step (requests whose end time falls in the step's generation window):\n")
        print("| step | port | requests | queries | sum encode s | sum search s | mean ms per request |")
        print("|---|---|---|---|---|---|---|")
        for st, w in W:
            a2, b2 = w["generation"]
            for port in sorted({x["port"] for x in Rr}):
                X = [x for x in Rr if x["port"] == port and a2 <= x["t"] <= b2]
                if X:
                    se, ss = sum(x["encode_s"] for x in X), sum(x["search_s"] for x in X)
                    print(f"| {st} | {port} | {len(X)} | {sum(x['n'] for x in X)} | {se:.1f} | {ss:.1f} | {1000 * (se + ss) / len(X):.1f} |")
pg = []
if os.path.exists(f"{run}/procs.csv") and os.path.exists(f"{run}/gpu_uuid.csv"):
    uu = dict(l.strip().split(", ") for l in open(f"{run}/gpu_uuid.csv"))
    rp = set(os.popen("pgrep -f 'retrieval_server.py'").read().split())
    rows = [r for r in csv.reader(open(f"{run}/procs.csv")) if len(r) >= 4 and r[2].strip() in rp]
    if rows:
        print("retrieval processes on GPU 7 during the run: peak " + ", ".join(
            f"pid {p} {max(int(r[3]) for r in rows if r[2].strip() == p):,} MiB" for p in sorted({r[2].strip() for r in rows})))
