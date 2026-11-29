"""Compare layered_sync_test.py outputs: old vs layered sync, per TP setting and rank.

  python -m agent.layered_sync_compare DIR

Checks: (1) every vLLM parameter checksum (sha256 of the bf16 bytes) equal between old and layered, per rank;
(2) greedy token ids equal on all 10 prompts, and max |log-prob difference| per prompt; (3) TP=1: trainer full weights
vs vLLM weights (exact, both modes). Memory: device used MiB before / peak / after the sync and torch max allocated,
per rank; sync seconds. Writes DIR/compare.md and prints it.
"""
import glob, json, os, sys


def main():
    d = sys.argv[1]
    R = {}
    for f in glob.glob(f"{d}/*_tp*_rank*.json"):
        x = json.load(open(f))
        R[(x["mode"], x["tp"], x["rank"])] = x
    L = [f"# Layered sync test ({d})", ""]
    for tp in sorted({k[1] for k in R}):
        ranks = sorted({k[2] for k in R if k[1] == tp})
        L += [f"## TP={tp} (FSDP world {len(ranks)})", ""]
        both = [r for r in ranks if ("old", tp, r) in R and ("layered", tp, r) in R]
        for r in both:
            o, l = R[("old", tp, r)], R[("layered", tp, r)]
            co, cl = o["checksums"], l["checksums"]
            same = [n for n in co if n in cl and co[n][0] == cl[n][0]]
            diff = [n for n in co if n in cl and co[n][0] != cl[n][0]]
            miss = sorted(set(co) ^ set(cl))
            L.append(f"- rank {r}: vLLM params {len(co)}; checksums equal {len(same)}, different {len(diff)}"
                     + (f" ({', '.join(diff[:5])})" if diff else "") + (f"; only in one mode: {miss[:5]}" if miss else ""))
        if both:
            o, l = R[("old", tp, both[0])], R[("layered", tp, both[0])]
            tok_eq = sum(a["token_ids"] == b["token_ids"] for a, b in zip(o["gen"], l["gen"]))
            dlp = []
            for a, b in zip(o["gen"], l["gen"]):
                n = min(len(a["logprobs"]), len(b["logprobs"]))
                same_prefix = next((i for i in range(n) if a["token_ids"][i] != b["token_ids"][i]), n)
                dlp.append(max((abs(x - y) for x, y in zip(a["logprobs"][:same_prefix], b["logprobs"][:same_prefix])), default=0.0))
            L.append(f"- greedy generation (rank {both[0]}, 10 prompts x 64 tokens): token ids equal on {tok_eq}/10; "
                     f"max |log-prob old - layered| over the common prefix: {max(dlp):.3e} (per prompt: {', '.join(f'{x:.1e}' for x in dlp)})")
        for m in ("old", "layered"):
            t = R.get((m, tp, 0), {}).get("trainer_vs_vllm")
            if t:
                L.append(f"- trainer full weights vs vLLM ({m}, rank 0): {t['n_equal']}/{t['n_vllm_params']} vLLM params equal; "
                         f"mismatches {len(t['mismatches'])} {t['mismatches'][:3]}; trainer weights not in vLLM: {t['trainer_weights_not_in_vllm']}")
        L += ["", "| mode | rank | sync s | used before MiB | peak during sync MiB | after MiB | torch max allocated MiB |", "|---|---|---|---|---|---|---|"]
        for m in ("old", "layered"):
            for r in ranks:
                x = R.get((m, tp, r))
                if x:
                    mm = x["mem_mib"]
                    L.append(f"| {m} | {r} | {x['sync_s']:.2f} | {mm['before']:,} | {mm['peak']:,} | {mm['after']:,} | {mm['torch_max_allocated']:,} |")
        L.append("")
    open(f"{d}/compare.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
