#!/usr/bin/env python
"""E009 question sets from the E008 MuSiQue primary subset (fully_retrievable_alias, 628 questions;
$DATA_ROOT/logs/E008/retrievability/flags.jsonl).
  ids_partB.txt  all 628 (Part B)
  ids_partA.txt  300 = 100 per hop count (2 / 3 / 4), random.Random(0).sample of each hop count's sorted ids (Part A)
  pilot_ids.txt  20 of the Part A ids: 7 / 7 / 6 of 2 / 3 / 4 hops, random.Random(1).sample of each hop count's Part A ids
Output: $DATA_ROOT/logs/E009/
  .venv-verl/bin/python scripts/exp/E009_data.py
"""
import json, os, random

from E009_common import E, E8

flags = [json.loads(l) for l in open(os.path.join(E8, "retrievability", "flags.jsonl"))]
prim = [f for f in flags if f["source"] == "musique" and f["fully_retrievable_alias"]]
assert len(prim) == 628, len(prim)
os.makedirs(E, exist_ok=True)
by = {h: sorted(f["id"] for f in prim if f["n_hops"] == h) for h in (2, 3, 4)}
A = {h: random.Random(0).sample(by[h], 100) for h in (2, 3, 4)}
P = {h: random.Random(1).sample(sorted(A[h]), n) for h, n in ((2, 7), (3, 7), (4, 6))}
open(os.path.join(E, "ids_partB.txt"), "w").write("\n".join(sorted(f["id"] for f in prim)) + "\n")
open(os.path.join(E, "ids_partA.txt"), "w").write("\n".join(i for h in (2, 3, 4) for i in A[h]) + "\n")
open(os.path.join(E, "pilot_ids.txt"), "w").write("\n".join(i for h in (2, 3, 4) for i in P[h]) + "\n")
print({h: len(by[h]) for h in by}, {h: len(A[h]) for h in A}, {h: len(P[h]) for h in P})
