"""
summarize_megakernel.py: one table per node comparing Llama-1B decode approaches on the same GPU,
from runs/megakernel/ (written by mk_node.sh). Writes runs/megakernel/SUMMARY.md and summary.json;
summarize_extra_runs.py includes the markdown.

  Hazy Megakernels, mode=mk      generate.py "Average time" over ntok-1 = 255 decode steps, 3 runs
  Hazy Megakernels, mode=torch   the repo's own PyTorch path (eager, no CUDA graphs), 3 runs
  decode_floor_bench E4          graph / torch.compile step, batch 1, KV 1k (fused and unfused), 3 runs
  decode_floor_bench E5          per-kernel cost of the minimal Triton kernel with and without PDL
  MPK (Mirage, mpk branch)       Qwen3-0.6B (MPK has no working Llama-1B path); per-token latency or the error
"""
import glob, json, os, re, statistics as st

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "megakernel")
NTOK = 256
# bytes read per decode step (MiB). decode_floor_bench's Llama1BDecode has the 16 layers but no LM head
# (weight_mb 1856 + KV 32 at batch 1, 1k). Hazy's megakernel also reads the 128256 x 2048 BF16 LM head
# (501 MiB) and a KV cache of ~40-300 tokens (~6 MiB), so it moves ~25% more bytes per step.
MIB = {"hazy": 1856 + 501 + 6, "e4": 1856 + 32}


def f(x, p=0):
    return "–" if x is None else f"{x:.{p}f}"


def hazy(tag, mode):
    v = []
    for p in sorted(glob.glob(os.path.join(D, f"{tag}_hazy_{mode}_*.log"))):
        m = re.search(r"Average time: ([\d.]+)ms", open(p, errors="replace").read())
        if m:
            v.append(float(m.group(1)) * 1000 / (NTOK - 1))          # us per decode step
    return v


# Before 2026-12-14, every decode_floor_bench E4 config after the first (b1 KV-1k unfused) and every E5 that ran
# after E4 in a full session was timed with CUPTI left attached by the torch profiler, which slows CUDA-graph
# replays (runs/followup2/SUMMARY.md). The round-2 reruns with it detached are on a RunPod node of the same SKU
# and torch (2.15.0+cu132); prefer them, and flag the older numbers that were affected.
ROUND2 = {"b200": "b200rp2", "h100sxm": "h100v2"}
F2 = os.path.join(os.path.dirname(D), "followup2")


def e4(tag):
    """E4 batch 1, KV 1k: round-2 reruns (CUPTI detached) if present, else same-node reruns, else the first-round
    full sessions of the same tag (runs/<tag>_full_*.json)."""
    out = {}
    files = sorted(glob.glob(os.path.join(F2, f"{ROUND2.get(tag, '-')}_E4_fixed_*.json")))
    src = "round 2"
    if not files:
        files = sorted(glob.glob(os.path.join(D, f"{tag}_e4_samenode_*.json"))); src = "same node"
    if not files:
        files = sorted(glob.glob(os.path.join(os.path.dirname(D), f"{tag}_full_*.json"))); src = "first-round node"
    out["_src"] = src
    for p in files:
        for r in json.load(open(p)).get("llama", []):
            if not isinstance(r, dict) or r.get("batch") != 1 or r.get("kv_len") != 1024:
                continue
            k = "fused" if r["fused"] else "unfused"
            out.setdefault(f"graph_{k}", []).append(r["graph_us"]["median"])
            if isinstance(r.get("compiled_graph_us"), dict):
                out.setdefault(f"compiled_{k}", []).append(r["compiled_graph_us"]["median"])
    return out


def e5(tag):
    """same-node --only pdl processes (no profiler, clean), else round-2 fresh processes, else first-round full
    sessions (E5 after E4 there: inflated)"""
    a, b = [], []
    for src, pat in (("this node", os.path.join(D, f"{tag}_e5_samenode_*.json")),
                     ("round-2 RunPod node of the same SKU and torch, fresh processes", os.path.join(F2, f"{ROUND2.get(tag, '-')}_E5_fresh_*.json")),
                     ("first-round node, full sessions where it ran after E4 with CUPTI still attached: inflated",
                      os.path.join(os.path.dirname(D), f"{tag}_full_*.json"))):
        files = sorted(glob.glob(pat))
        if files:
            break
    for p in files:
        d = json.load(open(p)).get("pdl", {})
        if "no_pdl" in d:
            a.append(d["no_pdl"]["per_kernel_us"]); b.append(d["pdl"]["per_kernel_us"])
    return a, b, src


def mpk(tag):
    rows = {}
    for kind in ("demo_mk", "hopper_mk", "demo_torch", "batchperf"):
        lat, err = [], None
        for p in sorted(glob.glob(os.path.join(D, f"{tag}_mpk_{kind}*.log"))):
            t = open(p, errors="replace").read()
            m = re.findall(r"per-token latency:?\s*([\d.]+)\s*ms", t)
            if m:
                lat.append(float(m[-1]))
            elif err is None:
                e = [l for l in t.splitlines() if re.search(r"Error|error:|Traceback|Aborted", l)]
                err = (e[-1] if e else "no latency line")[:160]
        if lat or err:
            rows[kind] = {"per_token_ms": lat, "error": None if lat else err}
    return rows


def main():
    tags = sorted({os.path.basename(p).split("_hazy_")[0] for p in glob.glob(os.path.join(D, "*_hazy_*.log"))})
    md, js = [], {}
    for tag in tags:
        ver = open(os.path.join(D, f"{tag}_versions.txt")).read().strip() if os.path.exists(os.path.join(D, f"{tag}_versions.txt")) else ""
        hm, ht, e, (pa, pb, e5src), mp = hazy(tag, "mk"), hazy(tag, "torch"), e4(tag), e5(tag), mpk(tag)
        js[tag] = {"hazy_mk_us": hm, "hazy_torch_us": ht, "e4": e, "e5_no_pdl_us": pa, "e5_pdl_us": pb, "mpk": mp, "versions": ver}
        md += [f"### {tag}", "", f"Versions: {ver}", "",
               "Llama-3.2-1B, batch 1, BF16. Hazy steps average over a context that grows from the ~40-token prompt "
               "to ~300 tokens; E4 uses a fixed 1k-token KV cache. Hazy also computes the LM head (+501 MiB per step) "
               "and E4 does not, so compare effective TB/s, not step time.", "",
               "| approach | step µs (mean of runs) | tokens/s | MiB read per step | effective TB/s | runs |",
               "|---|---|---|---|---|---|"]
        def row(name, v, mib):
            if v:
                m = st.mean(v)
                md.append(f"| {name} | {f(m)} | {f(1e6 / m)} | {mib} | {mib * 2**20 / (m * 1e-6) / 1e12:.2f} | {len(v)} |")
        row("Hazy megakernel (mode=mk), with LM head", hm, MIB["hazy"])
        w = {"round 2": " [round-2 RunPod node, CUPTI detached]", "same node": "", "first-round node": " [first-round node]"}[e["_src"]]
        bad = "" if e["_src"] == "round 2" else " (timed with CUPTI attached: inflated)"
        row(f"decode_floor_bench E4, torch.compile + CUDA graph, fused QKV, no LM head{w}{bad}", e.get("compiled_fused"), MIB["e4"])
        row(f"decode_floor_bench E4, CUDA graph, fused QKV, no LM head{w}{bad}", e.get("graph_fused"), MIB["e4"])
        row(f"decode_floor_bench E4, CUDA graph, unfused, no LM head{w}", e.get("graph_unfused"), MIB["e4"])
        row("Hazy repo's PyTorch path (mode=torch, eager), with LM head", ht, MIB["hazy"])
        if pa:
            md += ["", f"E5 PDL ({e5src}): {st.mean(pa):.3f} µs per kernel without PDL, {st.mean(pb):.3f} µs with "
                       f"({100 * (1 - st.mean(pb) / st.mean(pa)):.0f}% hidden), {len(pa)} processes."]
        if mp:
            md += ["", "MPK (Mirage persistent kernel), Qwen3-0.6B:", ""]
            for k, r in mp.items():
                if r["per_token_ms"]:
                    md.append(f"- {k}: per-token latency {st.mean(r['per_token_ms']):.3f} ms over {len(r['per_token_ms'])} runs "
                              "(the demo divides by prompt + generated tokens; see README)")
                else:
                    md.append(f"- {k}: failed: `{r['error']}`")
        md.append("")
    open(os.path.join(D, "SUMMARY.md"), "w").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(D, "summary.json"), "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
